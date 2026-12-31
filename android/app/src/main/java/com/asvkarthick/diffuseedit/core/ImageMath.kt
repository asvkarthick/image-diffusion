package com.asvkarthick.diffuseedit.core

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.roundToInt

object ImageMath {
    /**
     * Picks a model size for a w x h photo: both sides multiples of 64 (the
     * U-Net halves the latent three times), about base*base pixels in total,
     * aspect ratio as close as possible.
     */
    fun fitSize(w: Int, h: Int, base: Int): Pair<Int, Int> {
        var best = Double.MAX_VALUE
        var size = base to base
        for (cw in 64..1024 step 64) for (ch in 64..1024 step 64) {
            val area = cw.toDouble() * ch / (base.toDouble() * base)
            if (area < 0.7 || area > 1.13) continue
            val cost = abs(ln((cw.toDouble() / ch) / (w.toDouble() / h))) + 0.3 * abs(ln(area))
            if (cost < best - 1e-9) { best = cost; size = cw to ch }
        }
        return size
    }

    /** Largest centred rectangle with aspect tw:th inside w x h: left, top, width, height. */
    fun centerCrop(w: Int, h: Int, tw: Int, th: Int): IntArray {
        val cw: Int
        val ch: Int
        if (w.toLong() * th > h.toLong() * tw) {
            ch = h; cw = (h.toDouble() * tw / th).roundToInt().coerceIn(1, w)
        } else {
            cw = w; ch = (w.toDouble() * th / tw).roundToInt().coerceIn(1, h)
        }
        return intArrayOf((w - cw) / 2, (h - ch) / 2, cw, ch)
    }

    /** ARGB pixels -> planar RGB floats in -1..1 (what the VAE expects). */
    fun toPlanar(pixels: IntArray): FloatArray {
        val n = pixels.size
        val out = FloatArray(n * 3)
        for (i in 0 until n) {
            val p = pixels[i]
            out[i] = ((p shr 16) and 0xFF) / 127.5f - 1f
            out[i + n] = ((p shr 8) and 0xFF) / 127.5f - 1f
            out[i + 2 * n] = (p and 0xFF) / 127.5f - 1f
        }
        return out
    }

    fun toPixels(planar: FloatArray): IntArray {
        val n = planar.size / 3
        fun byte(v: Float) = ((v + 1f) * 127.5f + 0.5f).coerceIn(0f, 255f).toInt()
        return IntArray(n) { i ->
            (0xFF shl 24) or (byte(planar[i]) shl 16) or
                (byte(planar[i + n]) shl 8) or byte(planar[i + 2 * n])
        }
    }
}
