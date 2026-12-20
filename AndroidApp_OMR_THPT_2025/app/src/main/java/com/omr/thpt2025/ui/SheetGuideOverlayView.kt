package com.omr.thpt2025.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.min

/** Lớp phủ khung căn khổ A4 (tỷ lệ 1 : 1.414) hỗ trợ canh thẳng phiếu khi chụp bằng CameraX. */
class SheetGuideOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val shadePaint = Paint().apply {
        color = Color.argb(115, 0, 0, 0)
        style = Paint.Style.FILL
    }
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(215, 255, 255, 255)
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(45, 212, 191)
        style = Paint.Style.STROKE
        strokeWidth = 8f
        strokeCap = Paint.Cap.ROUND
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        val marginX = w * 0.06f
        val availW = w - 2f * marginX
        val availH = h * 0.74f
        val a4Ratio = 1.414f

        val frameW = min(availW, availH / a4Ratio)
        val frameH = frameW * a4Ratio
        val left = (w - frameW) * 0.5f
        val top = (h - frameH) * 0.44f
        val rect = RectF(left, top, left + frameW, top + frameH)

        // Vùng tối nhẹ xung quanh khung phiếu
        canvas.drawRect(0f, 0f, w, rect.top, shadePaint)
        canvas.drawRect(0f, rect.bottom, w, h, shadePaint)
        canvas.drawRect(0f, rect.top, rect.left, rect.bottom, shadePaint)
        canvas.drawRect(rect.right, rect.top, w, rect.bottom, shadePaint)

        canvas.drawRect(rect, borderPaint)

        // 4 dấu góc nổi bật màu xanh ngọc
        val cLen = 44f
        // Trên trái
        canvas.drawLine(rect.left, rect.top, rect.left + cLen, rect.top, cornerPaint)
        canvas.drawLine(rect.left, rect.top, rect.left, rect.top + cLen, cornerPaint)
        // Trên phải
        canvas.drawLine(rect.right, rect.top, rect.right - cLen, rect.top, cornerPaint)
        canvas.drawLine(rect.right, rect.top, rect.right, rect.top + cLen, cornerPaint)
        // Dưới trái
        canvas.drawLine(rect.left, rect.bottom, rect.left + cLen, rect.bottom, cornerPaint)
        canvas.drawLine(rect.left, rect.bottom, rect.left, rect.bottom - cLen, cornerPaint)
        // Dưới phải
        canvas.drawLine(rect.right, rect.bottom, rect.right - cLen, rect.bottom, cornerPaint)
        canvas.drawLine(rect.right, rect.bottom, rect.right, rect.bottom - cLen, cornerPaint)
    }
}
