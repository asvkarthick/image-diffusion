package com.asvkarthick.diffuseedit

import java.io.File

object Cpu {
    /**
     * Number of cores that are not in the slowest cluster. Every parallel loop
     * waits for its slowest thread, so the small cores would hold back the rest.
     * Pixel 8 (Tensor G3): 1 big + 4 middle + 4 small cores -> 5.
     */
    fun fastCores(): Int {
        val speeds = (0 until Runtime.getRuntime().availableProcessors()).mapNotNull { i ->
            try {
                File("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq").readText().trim().toLong()
            } catch (e: Exception) {
                null
            }
        }
        val fast = speeds.count { it > (speeds.minOrNull() ?: 0L) }
        return if (fast in 1..8) fast else 4
    }
}
