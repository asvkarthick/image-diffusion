package com.asvkarthick.diffuseedit.core

import java.io.File
import java.io.IOException
import java.io.InputStream
import java.security.MessageDigest
import java.util.Properties
import java.util.zip.ZipInputStream

/** A folder with the four ONNX networks, the tokenizer and model.properties. */
class ModelBundle(val dir: File, private val p: Properties) {
    val scheduler: String get() = p.getProperty("scheduler")
    val source: String get() = p.getProperty("source", "unknown")
    val defaultSteps get() = p.getProperty("default.steps").toInt()
    val maxSteps get() = p.getProperty("max.steps").toInt()
    val defaultTextGuidance get() = p.getProperty("default.text.guidance").toFloat()
    val maxTextGuidance get() = p.getProperty("max.text.guidance").toFloat()
    val defaultImageGuidance get() = p.getProperty("default.image.guidance").toFloat()

    fun file(name: String) = File(dir, name)

    companion object {
        const val PROPERTIES = "model.properties"
        private val SAFE_NAME = Regex("[A-Za-z0-9_][A-Za-z0-9_.]*")

        /** Null when there is no model; throws when a model is there but damaged. */
        fun open(dir: File): ModelBundle? {
            val f = File(dir, PROPERTIES)
            if (!f.isFile) return null
            val p = Properties().apply { f.inputStream().use { load(it) } }
            if (p.getProperty("format") != "1")
                throw IOException("This model was made by an incompatible exporter version")
            for (name in names(p)) {
                val want = p.getProperty("size.$name")?.toLong()
                if (File(dir, name).length() != want)
                    throw IOException("Model file $name is missing or incomplete")
            }
            return ModelBundle(dir, p)
        }

        private fun names(p: Properties) =
            (p.getProperty("files") ?: throw IOException("Bad $PROPERTIES")).split(",")

        /**
         * Unpacks a model zip into [target]. Everything goes to a temporary
         * folder first and is moved only after every checksum matched, so an
         * interrupted import never leaves a half-written model behind.
         */
        fun install(zip: InputStream, target: File, cancelled: () -> Boolean = { false },
                    progress: (Long) -> Unit) {
            val tmp = File(target.parentFile, target.name + ".tmp")
            tmp.deleteRecursively()
            if (!tmp.mkdirs()) throw IOException("Cannot create ${tmp.path}")
            try {
                val sums = HashMap<String, String>()
                val buffer = ByteArray(1 shl 20)
                var total = 0L
                ZipInputStream(zip.buffered(1 shl 16)).use { z ->
                    while (true) {
                        val e = z.nextEntry ?: break
                        if (e.isDirectory) continue
                        // Plain file names only: a zip must not write outside our folder.
                        if (!SAFE_NAME.matches(e.name)) throw IOException("Unexpected entry ${e.name}")
                        val sha = MessageDigest.getInstance("SHA-256")
                        File(tmp, e.name).outputStream().use { out ->
                            while (true) {
                                if (cancelled()) throw java.util.concurrent.CancellationException()
                                val n = z.read(buffer)
                                if (n < 0) break
                                out.write(buffer, 0, n)
                                sha.update(buffer, 0, n)
                                total += n
                                progress(total)
                            }
                        }
                        sums[e.name] = sha.digest().joinToString("") { "%02x".format(it) }
                    }
                }
                if (!File(tmp, PROPERTIES).isFile) throw IOException("Not a DiffuseEdit model zip")
                val p = Properties().apply { File(tmp, PROPERTIES).inputStream().use { load(it) } }
                for (name in names(p))
                    if (sums[name] == null || sums[name] != p.getProperty("sha256.$name"))
                        throw IOException("Checksum mismatch in $name. Copy the zip again.")
                open(tmp) // format check
                target.deleteRecursively()
                if (!tmp.renameTo(target)) throw IOException("Cannot move the model into place")
            } finally {
                tmp.deleteRecursively()
            }
        }
    }
}
