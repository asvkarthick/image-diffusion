package com.asvkarthick.diffuseedit.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Random
import java.util.concurrent.CancellationException

class EditRequest(
    val rgb: FloatArray, // planar RGB, -1..1
    val width: Int,
    val height: Int,
    val prompt: String,
    val steps: Int,
    val textGuidance: Float,
    val imageGuidance: Float,
    val seed: Long,
)

enum class Stage { PROMPT, PHOTO, LOADING, DENOISING, DECODING }

/**
 * Runs the complete edit with ONNX Runtime. No Android classes in this package,
 * so the same code can be tested on a desktop JVM.
 *
 * Memory plan: networks are opened one after another and closed right after
 * use. Only the U-Net stays open, because reopening it costs several seconds.
 */
class EditPipeline(private val bundle: ModelBundle, private val threads: Int) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val tokenizer = ClipTokenizer.load(bundle.dir)
    private var unet: OrtSession? = null
    private var emptyText: FloatArray? = null // encoding of "", never changes

    @Volatile private var cancelled = false
    @Volatile private var running: OrtSession.RunOptions? = null

    /** Safe from any thread; stops inside the current network run. */
    fun cancel() {
        cancelled = true
        synchronized(this) { running?.setTerminate(true) }
    }

    /** Returns planar RGB in about -1..1, same size as the request. */
    fun edit(
        r: EditRequest,
        noise: (FloatArray) -> Unit = gaussian(r.seed),
        progress: (Stage, Int, Int) -> Unit = { _, _, _ -> },
    ): FloatArray {
        require(r.width % 64 == 0 && r.height % 64 == 0) { "Size must be a multiple of 64" }
        cancelled = false
        val h = r.height / 8L
        val w = r.width / 8L
        val latentShape = longArrayOf(1, 4, h, w)
        val latentSize = (4 * h * w).toInt()
        val terms = Guidance.terms(r.textGuidance, r.imageGuidance)

        // 1. Text -> 77 x 768 numbers
        progress(Stage.PROMPT, 0, 1)
        val needEmpty = terms.any { !it.useText } && emptyText == null
        var text = FloatArray(0)
        open("text_encoder").use { s ->
            text = encodeText(s, r.prompt)
            if (needEmpty) emptyText = encodeText(s, "")
        }

        // 2. Photo -> latent with 8x fewer pixels per side
        progress(Stage.PHOTO, 0, 1)
        val photo = open("vae_encoder").use { s ->
            floats(r.rgb, 1, 3, r.height.toLong(), r.width.toLong()).use { run(s, mapOf("image" to it)) }
        }
        val blank = FloatArray(latentSize)

        // 3. Start from pure noise and clean it up step by step
        progress(Stage.LOADING, 0, 1)
        val net = unet ?: open("unet").also { unet = it }
        val scheduler = Scheduler.create(bundle.scheduler, r.steps)
        val x = FloatArray(latentSize).also(noise)
        val eps = FloatArray(latentSize)
        val textDim = (text.size / ClipTokenizer.LENGTH).toLong()
        val total = r.steps * terms.size
        var done = 0
        for (i in 0 until r.steps) {
            eps.fill(0f)
            for (term in terms) {
                progress(Stage.DENOISING, done, total)
                // The photo latent is simply stacked behind the noisy latent: 4 + 4 channels
                val sample = direct(latentSize * 2)
                sample.put(x).put(if (term.usePhoto) photo else blank).rewind()
                val embedding = if (term.useText) text else emptyText!!
                val out = OnnxTensor.createTensor(env, sample, longArrayOf(1, 8, h, w)).use { s ->
                    OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(scheduler.timesteps[i].toLong())),
                        longArrayOf(1)).use { t ->
                        floats(embedding, 1, ClipTokenizer.LENGTH.toLong(), textDim).use { e ->
                            run(net, mapOf("sample" to s, "timestep" to t, "text" to e))
                        }
                    }
                }
                for (k in eps.indices) eps[k] += term.weight * out[k]
                done++
            }
            scheduler.step(i, x, eps) { FloatArray(latentSize).also(noise) }
        }
        progress(Stage.DENOISING, total, total)

        // 4. Clean latent -> pixels
        progress(Stage.DECODING, 0, 1)
        return open("vae_decoder").use { s ->
            floats(x, *latentShape).use { run(s, mapOf("latent" to it)) }
        }
    }

    private fun encodeText(s: OrtSession, prompt: String): FloatArray =
        OnnxTensor.createTensor(env, LongBuffer.wrap(tokenizer.encode(prompt)),
            longArrayOf(1, ClipTokenizer.LENGTH.toLong())).use { run(s, mapOf("input_ids" to it)) }

    private fun open(name: String): OrtSession {
        checkCancelled()
        return OrtSession.SessionOptions().use { o ->
            o.setIntraOpNumThreads(threads)
            o.setInterOpNumThreads(1)
            o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            // Image size may change between runs, so do not plan memory for one size
            // and do not let the arena keep its peak allocation.
            o.setMemoryPatternOptimization(false)
            o.setCPUArenaAllocator(false)
            env.createSession(bundle.file("$name.onnx").path, o)
        }
    }

    private fun run(s: OrtSession, inputs: Map<String, OnnxTensor>): FloatArray {
        val options = OrtSession.RunOptions()
        try {
            synchronized(this) { running = options }
            checkCancelled()
            s.run(inputs, options).use { result ->
                val b = (result.get(0) as OnnxTensor).floatBuffer
                return FloatArray(b.remaining()).also { b.get(it) }
            }
        } catch (e: OrtException) {
            if (cancelled) throw CancellationException() else throw e
        } finally {
            synchronized(this) { running = null; options.close() }
        }
    }

    private fun checkCancelled() {
        if (cancelled) throw CancellationException()
    }

    private fun direct(n: Int): FloatBuffer =
        ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

    private fun floats(data: FloatArray, vararg shape: Long): OnnxTensor {
        val b = direct(data.size)
        b.put(data).rewind()
        return OnnxTensor.createTensor(env, b, shape)
    }

    /** Frees the U-Net (about 1 GB). It is reopened on the next edit. */
    override fun close() {
        unet?.close()
        unet = null
    }

    companion object {
        fun gaussian(seed: Long): (FloatArray) -> Unit {
            val random = Random(seed)
            return { a -> for (i in a.indices) a[i] = random.nextGaussian().toFloat() }
        }
    }
}
