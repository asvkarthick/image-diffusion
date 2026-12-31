package com.asvkarthick.diffuseedit.core

import kotlin.math.abs

/**
 * InstructPix2Pix uses two guidance scales:
 *
 *   eps = e(-,-) + sI * (e(I,-) - e(-,-)) + sT * (e(I,T) - e(I,-))
 *
 * I = input photo, T = text, "-" = left empty. Rewritten as a weighted sum:
 *
 *   eps = (1 - sI) * e(-,-)  +  (sI - sT) * e(I,-)  +  sT * e(I,T)
 *
 * Any term with weight 0 needs no U-Net run at all. With sI = 1 the first
 * term disappears, so each step costs two runs instead of three.
 */
data class GuidanceTerm(val weight: Float, val usePhoto: Boolean, val useText: Boolean)

object Guidance {
    fun terms(text: Float, image: Float): List<GuidanceTerm> = listOf(
        GuidanceTerm(1f - image, usePhoto = false, useText = false),
        GuidanceTerm(image - text, usePhoto = true, useText = false),
        GuidanceTerm(text, usePhoto = true, useText = true),
    ).filter { abs(it.weight) > 1e-4f }
}
