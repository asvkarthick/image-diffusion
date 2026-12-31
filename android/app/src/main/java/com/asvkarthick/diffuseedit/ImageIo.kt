package com.asvkarthick.diffuseedit

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ImageDecoder
import android.graphics.Paint
import android.graphics.Rect
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import com.asvkarthick.diffuseedit.core.ImageMath
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max

/** Bitmap loading, cropping and saving. */
object ImageIo {
    private const val MAX_SIDE = 1536

    /** Decodes a photo, applies EXIF rotation and limits its size. */
    fun load(c: Context, uri: Uri): Bitmap {
        val src = ImageDecoder.createSource(c.contentResolver, uri)
        return ImageDecoder.decodeBitmap(src) { d, info, _ ->
            d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE // we need to read pixels
            val side = max(info.size.width, info.size.height)
            if (side > MAX_SIDE) {
                val s = MAX_SIDE.toDouble() / side
                d.setTargetSize(max(1, (info.size.width * s).toInt()), max(1, (info.size.height * s).toInt()))
            }
        }
    }

    /** Centre crop with the aspect ratio tw:th, original resolution. */
    fun crop(b: Bitmap, tw: Int, th: Int): Bitmap {
        val r = ImageMath.centerCrop(b.width, b.height, tw, th)
        return Bitmap.createBitmap(b, r[0], r[1], r[2], r[3])
    }

    /** Resizes in halves first; one big bilinear jump would cause aliasing. */
    fun shrink(b: Bitmap, w: Int, h: Int): Bitmap {
        var cur = b
        while (cur.width >= w * 2 && cur.height >= h * 2)
            cur = draw(cur, cur.width / 2, cur.height / 2)
        return draw(cur, w, h)
    }

    private fun draw(b: Bitmap, w: Int, h: Int): Bitmap {
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(android.graphics.Color.WHITE) // transparent PNGs become white
        canvas.drawBitmap(b, null, Rect(0, 0, w, h), Paint(Paint.FILTER_BITMAP_FLAG))
        return out
    }

    /** Writes a PNG to Pictures/DiffuseEdit. Needs no permission on Android 10+. */
    fun save(c: Context, b: Bitmap): Uri {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "DiffuseEdit_$stamp.png")
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/DiffuseEdit")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val r = c.contentResolver
        val uri = r.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("cannot create a gallery entry")
        try {
            r.openOutputStream(uri).use { out ->
                if (out == null || !b.compress(Bitmap.CompressFormat.PNG, 100, out))
                    throw IOException("cannot write the picture")
            }
        } catch (e: Exception) {
            r.delete(uri, null, null)
            throw e
        }
        r.update(uri, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
        return uri
    }
}
