package com.omr.thpt2025.omr

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Đọc ảnh chuẩn xoay EXIF trên Android, đánh giá chất lượng ảnh đầu vào
 * và tiền xử lý (khử bóng đổ, loại mực hồng HSV, CLAHE, lọc nhiễu).
 */
object Preprocessing {

    /** Đọc ảnh từ Uri, tự động xoay theo thẻ EXIF và giới hạn cạnh lớn tối đa 2600px để mượt trên điện thoại. */
    fun loadBgrFromUri(context: Context, uri: Uri): Mat {
        val orientation = try {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        val maxDim = max(bounds.outWidth, bounds.outHeight)
        var sample = 1
        while (maxDim / (sample * 2) >= 2400) {
            sample *= 2
        }

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val rawBmp = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: throw IllegalArgumentException("Không thể giải mã tệp ảnh từ bộ nhớ.")

        val orientedBmp = applyExifRotation(rawBmp, orientation)
        if (orientedBmp !== rawBmp) rawBmp.recycle()

        val rgba = Mat()
        Utils.bitmapToMat(orientedBmp, rgba)
        orientedBmp.recycle()

        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        rgba.release()
        return bgr
    }

    /** Đọc ảnh từ tệp cục bộ (ví dụ ảnh vừa chụp từ CameraX). */
    fun loadBgrFromFile(file: File): Mat {
        val orientation = try {
            ExifInterface(file.absolutePath).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        val maxDim = max(bounds.outWidth, bounds.outHeight)
        var sample = 1
        while (maxDim / (sample * 2) >= 2400) sample *= 2

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val rawBmp = BitmapFactory.decodeFile(file.absolutePath, opts)
            ?: throw IllegalArgumentException("Không thể đọc tệp ảnh: ${file.name}")
        val orientedBmp = applyExifRotation(rawBmp, orientation)
        if (orientedBmp !== rawBmp) rawBmp.recycle()

        val rgba = Mat()
        Utils.bitmapToMat(orientedBmp, rgba)
        orientedBmp.recycle()

        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        rgba.release()
        return bgr
    }

    private fun applyExifRotation(bmp: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
            else -> return bmp
        }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
    }

    /** Đánh giá độ mờ (phương sai Laplacian), độ sáng trung bình và độ tương phản. */
    fun assessImageQuality(bgr: Mat): ImageQualityReport {
        val h = bgr.rows()
        val w = bgr.cols()
        val scale = 1200.0 / max(h, w).toDouble()
        val small = if (scale < 1.0) {
            Mat().also {
                Imgproc.resize(
                    bgr, it,
                    Size((w * scale).roundToInt().toDouble(), (h * scale).roundToInt().toDouble()),
                    0.0, 0.0, Imgproc.INTER_AREA
                )
            }
        } else {
            bgr.clone()
        }

        val gray = Mat()
        Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY)
        small.release()

        val lap = Mat()
        Imgproc.Laplacian(gray, lap, CvType.CV_64F)
        val lapMean = MatOfDouble()
        val lapStd = MatOfDouble()
        Core.meanStdDev(lap, lapMean, lapStd)
        val blurScore = lapStd.toArray()[0].let { it * it }
        lap.release(); lapMean.release(); lapStd.release()

        val gMean = MatOfDouble()
        val gStd = MatOfDouble()
        Core.meanStdDev(gray, gMean, gStd)
        val meanBrightness = gMean.toArray()[0]
        val contrastStd = gStd.toArray()[0]
        gray.release(); gMean.release(); gStd.release()

        val isBlurry = blurScore < 65.0
        val isLowContrast = contrastStd < 22.0
        val isDark = meanBrightness < 110.0
        val isOverexposed = meanBrightness > 247.0

        val warnings = mutableListOf<String>()
        if (isBlurry) warnings += "Ảnh bị mờ (độ nét=${"%.1f".format(blurScore)})"
        if (isLowContrast) warnings += "Độ tương phản thấp (std=${"%.1f".format(contrastStd)})"
        if (isDark) warnings += "Ảnh thiếu sáng (độ sáng TB=${"%.1f".format(meanBrightness)})"
        if (isOverexposed) warnings += "Ảnh bị lóa/trắng xóa (độ sáng TB=${"%.1f".format(meanBrightness)})"

        return ImageQualityReport(
            w, h, blurScore, meanBrightness, contrastStd,
            isBlurry, isLowContrast, isDark, isOverexposed, warnings
        )
    }

    /** Phát hiện phiếu in mực đỏ/hồng qua không gian màu HSV (Hue 0–15 và 158–179). */
    fun detectPinkForm(warpedBgr: Mat): Boolean {
        val roi = Mat(warpedBgr, Rect(120, 750, 1460 - 120, 2090 - 750))
        val hsv = Mat()
        Imgproc.cvtColor(roi, hsv, Imgproc.COLOR_BGR2HSV)
        roi.release()

        val maskLow = Mat()
        val maskHigh = Mat()
        val pinkMask = Mat()
        Core.inRange(hsv, Scalar(0.0, 24.0, 130.0), Scalar(15.0, 255.0, 255.0), maskLow)
        Core.inRange(hsv, Scalar(158.0, 24.0, 130.0), Scalar(179.0, 255.0, 255.0), maskHigh)
        Core.bitwise_or(maskLow, maskHigh, pinkMask)
        val ratio = Core.countNonZero(pinkMask).toDouble() / (pinkMask.rows() * pinkMask.cols()).toDouble()

        hsv.release(); maskLow.release(); maskHigh.release(); pinkMask.release()
        return ratio > 0.015
    }

    /**
     * Khử bóng đổ và ánh sáng không đều: ước lượng bề mặt nền bằng phép đóng hình thái học
     * (MORPH_CLOSE) ở độ phân giải 1/4 rồi chia chuẩn hóa bằng Core.divide(..., 255.0).
     */
    fun normalizeIllumination(gray: Mat, kernelSize: Int = 49): Mat {
        val h = gray.rows()
        val w = gray.cols()
        val ds = if (max(h, w) >= 1000) 4 else 2
        val sw = max(32, w / ds)
        val sh = max(32, h / ds)

        val small = Mat()
        Imgproc.resize(gray, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)

        val sk = max(5, (kernelSize / ds) or 1)
        val se = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(sk.toDouble(), sk.toDouble()))
        val bgSmall = Mat()
        Imgproc.morphologyEx(small, bgSmall, Imgproc.MORPH_CLOSE, se)
        Imgproc.GaussianBlur(bgSmall, bgSmall, Size(7.0, 7.0), 0.0)
        small.release(); se.release()

        val bg = Mat()
        Imgproc.resize(bgSmall, bg, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        bgSmall.release()

        val bgSafe = Mat()
        Core.max(bg, Scalar(20.0), bgSafe)
        bg.release()

        val out = Mat()
        Core.divide(gray, bgSafe, out, 255.0, CvType.CV_8U)
        bgSafe.release()
        return out
    }

    /** Tính độ lớn gradient cạnh Sobel (CV_32F). */
    fun computeEdgeMagnitude(gray: Mat): Mat {
        val gx = Mat()
        val gy = Mat()
        val mag = Mat()
        Imgproc.Sobel(gray, gx, CvType.CV_32F, 1, 0, 3)
        Imgproc.Sobel(gray, gy, CvType.CV_32F, 0, 1, 3)
        Core.magnitude(gx, gy, mag)
        gx.release(); gy.release()
        return mag
    }

    /** Cân bằng tương phản cục bộ CLAHE. */
    fun enhanceContrast(gray: Mat, clipLimit: Double = 2.5, gridSize: Int = 8): Mat {
        val clahe = Imgproc.createCLAHE(clipLimit, Size(gridSize.toDouble(), gridSize.toDouble()))
        val out = Mat()
        clahe.apply(gray, out)
        return out
    }

    /** Khử nhiễu muối tiêu và vân giấy nhưng vẫn giữ nét tô bút chì nhạt. */
    fun denoiseSheet(gray: Mat): Mat {
        val med = Mat()
        val out = Mat()
        Imgproc.medianBlur(gray, med, 3)
        Imgproc.GaussianBlur(med, out, Size(3.0, 3.0), 0.6)
        med.release()
        return out
    }

    /**
     * Chuẩn bị ảnh xám phục vụ chấm 572 ô: tự động áp dụng Red-Channel Dropout (85% kênh Đỏ)
     * nếu phát hiện phiếu in mực hồng/đỏ.
     */
    fun prepareScoringImage(warpedBgr: Mat): Pair<Mat, Boolean> {
        val isPink = detectPinkForm(warpedBgr)
        val gray = Mat()
        Imgproc.cvtColor(warpedBgr, gray, Imgproc.COLOR_BGR2GRAY)
        val normGray = normalizeIllumination(gray, 49)
        gray.release()

        val combined = if (isPink) {
            val channels = ArrayList<Mat>(3)
            Core.split(warpedBgr, channels)
            val normRed = normalizeIllumination(channels[2], 49)
            channels.forEach { it.release() }
            val blend = Mat()
            Core.addWeighted(normRed, 0.85, normGray, 0.15, 0.0, blend)
            normRed.release(); normGray.release()
            blend
        } else {
            normGray
        }

        val scoringGray = denoiseSheet(combined)
        combined.release()
        return scoringGray to isPink
    }
}
