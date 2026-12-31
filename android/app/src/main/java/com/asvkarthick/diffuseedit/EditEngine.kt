package com.asvkarthick.diffuseedit

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import com.asvkarthick.diffuseedit.core.EditPipeline
import com.asvkarthick.diffuseedit.core.EditRequest
import com.asvkarthick.diffuseedit.core.ImageMath
import com.asvkarthick.diffuseedit.core.ModelBundle
import com.asvkarthick.diffuseedit.core.Stage
import java.io.File
import java.io.IOException
import java.util.concurrent.CancellationException
import java.util.concurrent.Executors

/**
 * Owns the model and all long-running work. It lives as long as the process,
 * so rotating the phone or leaving the screen does not restart an edit.
 * Fields are written on the main thread only; [listener] is called there too.
 */
object EditEngine {
    private const val TAG = "DiffuseEdit"

    private val worker = Executors.newSingleThreadExecutor { Thread(it, "edit-worker") }
    private val main = Handler(Looper.getMainLooper())

    // Used by the worker thread only
    private var pipeline: EditPipeline? = null

    // Handle for cancel(), readable from every thread
    @Volatile private var active: EditPipeline? = null
    @Volatile private var cancelRequested = false

    var listener: (() -> Unit)? = null
    var bundle: ModelBundle? = null; private set
    var modelChecked = false; private set
    var busy = false; private set
    var status = ""; private set
    var percent = -1; private set // -1 = no measurable progress
    var error: String? = null; private set
    var source: Bitmap? = null; private set // the chosen photo
    var before: Bitmap? = null; private set // same crop as the result
    var after: Bitmap? = null; private set
    var savedUri: Uri? = null

    private fun notifyUi() = listener?.invoke()

    private fun post(block: () -> Unit) {
        main.post { block(); notifyUi() }
    }

    private fun work(startText: String, failText: String, block: () -> Unit) {
        if (busy) return
        busy = true; cancelRequested = false; error = null; percent = -1; status = startText
        notifyUi()
        worker.execute {
            var message: String? = null
            var endText = ""
            try {
                block()
            } catch (e: CancellationException) {
                endText = "Cancelled"
            } catch (e: OutOfMemoryError) {
                message = "Not enough memory. Close other apps or choose a smaller size."
            } catch (e: Exception) {
                Log.e(TAG, failText, e)
                message = "$failText: ${e.message}"
            }
            post {
                busy = false; percent = -1; error = message
                if (endText.isNotEmpty() || message != null) status = endText
            }
        }
    }

    private fun internalDir(c: Context) = File(c.filesDir, "model")
    private fun adbDir(c: Context) = c.getExternalFilesDir("model")

    /** Looks for an imported model first, then for one pushed with adb. */
    fun findModel(context: Context) {
        val c = context.applicationContext
        work("Looking for the model…", "Model problem") {
            val found = try {
                ModelBundle.open(internalDir(c)) ?: adbDir(c)?.let { ModelBundle.open(it) }
            } finally {
                post { modelChecked = true }
            }
            post { bundle = found; status = "" }
        }
    }

    fun importModel(context: Context, zip: Uri) {
        val c = context.applicationContext
        work("Importing model…", "Import failed") {
            val size = c.contentResolver.openAssetFileDescriptor(zip, "r")?.use { it.length } ?: -1L
            val target = internalDir(c)
            if (size > 0 && c.filesDir.usableSpace < size + 200_000_000L)
                throw IOException("not enough free storage (${size / 1_000_000} MB needed)")
            pipeline?.close(); pipeline = null
            post { bundle = null }
            var shown = -1
            val input = c.contentResolver.openInputStream(zip) ?: throw IOException("cannot open the file")
            try {
                ModelBundle.install(input, target, { cancelRequested }) { done ->
                    val p = if (size > 0) (done * 100 / size).toInt().coerceAtMost(100) else -1
                    if (p != shown) {
                        shown = p
                        post { percent = p; status = "Importing model… ${done / 1_000_000} MB" }
                    }
                }
                post { status = "Model ready" }
            } finally {
                // After a failed import this finds the previous model again, if any
                val found = ModelBundle.open(target)
                post { bundle = found }
            }
        }
    }

    fun loadPhoto(context: Context, uri: Uri) {
        val c = context.applicationContext
        work("Opening photo…", "Cannot open this photo") {
            val b = ImageIo.load(c, uri)
            post { source = b; before = null; after = null; savedUri = null; status = "" }
        }
    }

    fun useResultAsInput() {
        if (busy) return
        source = after ?: return
        before = null; after = null; savedUri = null; status = ""
        notifyUi()
    }

    fun edit(prompt: String, base: Int, steps: Int, textGuidance: Float, imageGuidance: Float, seed: Long) {
        val photo = source ?: return
        val model = bundle ?: return
        work("Starting…", "Edit failed") {
            val begin = SystemClock.elapsedRealtime()
            val (w, h) = ImageMath.fitSize(photo.width, photo.height, base)
            val crop = ImageIo.crop(photo, w, h)
            val pixels = IntArray(w * h)
            ImageIo.shrink(crop, w, h).getPixels(pixels, 0, w, 0, 0, w, h)
            val p = pipeline ?: EditPipeline(model, Cpu.fastCores()).also { pipeline = it }
            active = p
            try {
                if (cancelRequested) throw CancellationException()
                val request = EditRequest(ImageMath.toPlanar(pixels), w, h, prompt,
                    steps, textGuidance, imageGuidance, seed)
                val rgb = p.edit(request) { stage, done, total ->
                    if (cancelRequested) p.cancel()
                    val text = when (stage) {
                        Stage.PROMPT -> "Reading the prompt…"
                        Stage.PHOTO -> "Encoding the photo…"
                        Stage.LOADING -> "Loading the diffusion model…"
                        Stage.DENOISING -> "Generating… $done of $total"
                        Stage.DECODING -> "Decoding the picture…"
                    }
                    Log.i(TAG, "${SystemClock.elapsedRealtime() - begin} ms: $text")
                    post {
                        status = text
                        percent = if (stage == Stage.DENOISING) done * 100 / total else -1
                    }
                }
                val result = Bitmap.createBitmap(ImageMath.toPixels(rgb), w, h, Bitmap.Config.ARGB_8888)
                val seconds = (SystemClock.elapsedRealtime() - begin) / 1000.0
                Log.i(TAG, "finished ${w}x$h in $seconds s")
                post {
                    before = crop; after = result; savedUri = null
                    status = "%d × %d in %.1f s on this phone".format(w, h, seconds)
                }
            } finally {
                active = null
            }
        }
    }

    fun cancel() {
        cancelRequested = true
        active?.cancel()
        status = "Cancelling…"
        notifyUi()
    }

    /** Called when Android wants memory back; keeps running work alive. */
    fun trimMemory() {
        if (busy) return
        worker.execute { pipeline?.close() }
    }
}
