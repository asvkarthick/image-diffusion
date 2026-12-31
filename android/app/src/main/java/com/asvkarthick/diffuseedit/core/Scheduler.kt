package com.asvkarthick.diffuseedit.core

import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * A scheduler decides which noise levels are visited and how to go from one
 * to the next using the noise predicted by the U-Net.
 */
abstract class Scheduler(val steps: Int) {
    /** Timesteps to visit, from noisy (high) to clean (low). */
    abstract val timesteps: IntArray

    /** Updates [x] in place. [noise] is only called when fresh noise is needed. */
    abstract fun step(index: Int, x: FloatArray, eps: FloatArray, noise: () -> FloatArray)

    companion object {
        /** alphasCumprod[t] = share of the clean image still present at time t. */
        val alphasCumprod: DoubleArray = run {
            val lo = sqrt(0.00085)
            val hi = sqrt(0.012)
            var product = 1.0
            DoubleArray(1000) { i ->
                val beta = (lo + (hi - lo) * i / 999.0).pow(2)
                product *= 1.0 - beta
                product
            }
        }

        fun create(name: String, steps: Int): Scheduler = when (name) {
            "lcm" -> LcmScheduler(steps)
            "ddim" -> DdimScheduler(steps)
            else -> throw IllegalArgumentException("Unknown scheduler: $name")
        }
    }
}

/** Latent Consistency Model: jump to the clean image, add less noise, repeat. */
class LcmScheduler(steps: Int) : Scheduler(steps) {
    init { require(steps in 1..50) }

    override val timesteps = IntArray(steps) { i ->
        val fromEnd = (i * 50.0 / steps).toInt()
        (50 - fromEnd) * 20 - 1
    }

    override fun step(index: Int, x: FloatArray, eps: FloatArray, noise: () -> FloatArray) {
        val t = timesteps[index]
        val a = alphasCumprod[t]
        val scaled = t * 10.0
        val cSkip = 0.25 / (scaled * scaled + 0.25)
        val cOut = scaled / sqrt(scaled * scaled + 0.25)
        val sa = sqrt(a)
        val sb = sqrt(1 - a)
        val last = index == steps - 1
        val aPrev = if (last) 1.0 else alphasCumprod[timesteps[index + 1]]
        val n = if (last) null else noise()
        val keep = sqrt(aPrev)
        val add = sqrt(1 - aPrev)
        for (i in x.indices) {
            val x0 = (x[i] - sb * eps[i]) / sa
            val clean = cOut * x0 + cSkip * x[i]
            x[i] = (keep * clean + if (n == null) 0.0 else add * n[i]).toFloat()
        }
    }
}

/** Deterministic DDIM: many small steps, used with the non-distilled model. */
class DdimScheduler(steps: Int) : Scheduler(steps) {
    init { require(steps in 1..1000) }
    private val stride = 1000 / steps

    override val timesteps = IntArray(steps) { i -> (steps - 1 - i) * stride + 1 }

    override fun step(index: Int, x: FloatArray, eps: FloatArray, noise: () -> FloatArray) {
        val t = timesteps[index]
        val a = alphasCumprod[t]
        val b = alphasCumprod[max(t - stride, 0)]
        val sa = sqrt(a)
        val sna = sqrt(1 - a)
        val sb = sqrt(b)
        val snb = sqrt(1 - b)
        for (i in x.indices) {
            val x0 = (x[i] - sna * eps[i]) / sa
            x[i] = (sb * x0 + snb * eps[i]).toFloat()
        }
    }
}
