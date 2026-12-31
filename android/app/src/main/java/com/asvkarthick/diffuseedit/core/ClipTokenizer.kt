package com.asvkarthick.diffuseedit.core

import java.io.File

/**
 * CLIP byte-pair-encoding tokenizer (the one Stable Diffusion 1.x uses).
 *
 * text -> lower case -> words -> UTF-8 bytes mapped to printable characters
 *      -> repeatedly merge the highest-ranked pair -> token ids, padded to 77.
 */
class ClipTokenizer(vocab: List<String>, merges: List<String>) {
    private val ids = HashMap<String, Int>(vocab.size * 2).apply {
        vocab.forEachIndexed { i, t -> put(t, i) }
    }
    private val ranks = HashMap<String, Int>(merges.size * 2).apply {
        merges.forEachIndexed { i, m -> put(m, i) } // key is "left right"
    }
    private val start = ids.getValue("<|startoftext|>")
    private val end = ids.getValue("<|endoftext|>")
    private val byteToChar = byteAlphabet()
    private val cache = HashMap<String, IntArray>()

    /** Always returns [LENGTH] ids: start, words, end, end, end ... */
    fun encode(text: String): LongArray {
        val out = LongArray(LENGTH) { end.toLong() }
        out[0] = start.toLong()
        var n = 1
        val clean = text.trim().replace(SPACES, " ").lowercase()
        for (m in WORDS.findAll(clean)) {
            for (id in cache.getOrPut(m.value) { bpe(m.value) }) {
                if (n == LENGTH - 1) return out // last slot stays "end"
                out[n++] = id.toLong()
            }
        }
        return out
    }

    private fun bpe(word: String): IntArray {
        val parts = word.toByteArray(Charsets.UTF_8)
            .map { byteToChar[it.toInt() and 0xFF].toString() }.toMutableList()
        parts[parts.size - 1] = parts.last() + "</w>"
        while (parts.size > 1) {
            var best = Int.MAX_VALUE
            var pair = ""
            for (i in 0 until parts.size - 1) {
                val key = parts[i] + " " + parts[i + 1]
                val r = ranks[key] ?: continue
                if (r < best) { best = r; pair = key }
            }
            if (best == Int.MAX_VALUE) break
            var i = 0
            while (i < parts.size - 1) {
                if (parts[i] + " " + parts[i + 1] == pair) {
                    parts[i] = parts[i] + parts[i + 1]
                    parts.removeAt(i + 1)
                }
                i++
            }
        }
        return IntArray(parts.size) { ids[parts[it]] ?: end }
    }

    companion object {
        const val LENGTH = 77
        private val SPACES = Regex("\\s+")
        private val WORDS = Regex("'s|'t|'re|'ve|'m|'ll|'d|\\p{L}+|\\p{N}|[^\\s\\p{L}\\p{N}]+")

        fun load(dir: File) = ClipTokenizer(
            File(dir, "vocab.txt").readLines(), File(dir, "merges.txt").readLines())

        /** GPT-2 / CLIP trick: give every byte 0..255 a printable character. */
        private fun byteAlphabet(): CharArray {
            val table = CharArray(256)
            var extra = 256
            for (b in 0..255) {
                val printable = b in 33..126 || b in 161..172 || b in 174..255
                table[b] = if (printable) b.toChar() else (extra++).toChar()
            }
            return table
        }
    }
}
