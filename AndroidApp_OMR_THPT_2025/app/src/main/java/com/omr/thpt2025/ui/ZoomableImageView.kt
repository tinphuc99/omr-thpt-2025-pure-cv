package com.omr.thpt2025.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.PointF
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import androidx.appcompat.widget.AppCompatImageView
import kotlin.math.max
import kotlin.math.min

/**
 * ImageView hỗ trợ thu phóng 2 ngón tay (pinch-to-zoom), kéo di chuyển và chạm đúp để phóng to/thu nhỏ
 * nhằm soi chi tiết từng ô tô, chữ viết tay SBD/Mã đề và Phần III ngay trên màn hình điện thoại.
 */
class ZoomableImageView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : AppCompatImageView(context, attrs, defStyleAttr) {

    private val drawMatrix = Matrix()
    private val matrixValues = FloatArray(9)
    private var minScale = 1f
    private var maxScale = 5f
    private var currentScale = 1f
    private var lastTouch = PointF()
    private var isDragging = false

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                val factor = detector.scaleFactor
                val target = (currentScale * factor).coerceIn(minScale, maxScale)
                val applied = target / currentScale
                drawMatrix.postScale(applied, applied, detector.focusX, detector.focusY)
                currentScale = target
                clampTranslation()
                imageMatrix = drawMatrix
                return true
            }
        }
    )

    private val gestureDetector = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                if (currentScale > minScale * 1.25f) {
                    resetZoom()
                } else {
                    val target = minScale * 2.6f
                    val applied = target / currentScale
                    drawMatrix.postScale(applied, applied, e.x, e.y)
                    currentScale = target
                    clampTranslation()
                    imageMatrix = drawMatrix
                }
                return true
            }
        }
    )

    init {
        scaleType = ScaleType.MATRIX
    }

    override fun setImageBitmap(bm: Bitmap?) {
        super.setImageBitmap(bm)
        post { resetZoom() }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        post { resetZoom() }
    }

    fun resetZoom() {
        val d = drawable ?: return
        val vw = width.toFloat()
        val vh = height.toFloat()
        val dw = d.intrinsicWidth.toFloat()
        val dh = d.intrinsicHeight.toFloat()
        if (vw <= 0f || vh <= 0f || dw <= 0f || dh <= 0f) return

        val fit = min(vw / dw, vh / dh)
        minScale = fit
        maxScale = fit * 5.0f
        currentScale = fit

        val dx = (vw - dw * fit) * 0.5f
        val dy = (vh - dh * fit) * 0.5f
        drawMatrix.reset()
        drawMatrix.postScale(fit, fit)
        drawMatrix.postTranslate(dx, dy)
        imageMatrix = drawMatrix
    }

    private fun clampTranslation() {
        val d = drawable ?: return
        drawMatrix.getValues(matrixValues)
        val tx = matrixValues[Matrix.MTRANS_X]
        val ty = matrixValues[Matrix.MTRANS_Y]
        val contentW = d.intrinsicWidth * currentScale
        val contentH = d.intrinsicHeight * currentScale
        val vw = width.toFloat()
        val vh = height.toFloat()

        val clampedX = if (contentW <= vw) (vw - contentW) * 0.5f else tx.coerceIn(vw - contentW, 0f)
        val clampedY = if (contentH <= vh) (vh - contentH) * 0.5f else ty.coerceIn(vh - contentH, 0f)
        drawMatrix.postTranslate(clampedX - tx, clampedY - ty)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (drawable == null) return false
        parent?.requestDisallowInterceptTouchEvent(currentScale > minScale * 1.05f || event.pointerCount > 1)
        scaleDetector.onTouchEvent(event)
        gestureDetector.onTouchEvent(event)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                lastTouch.set(event.x, event.y)
                isDragging = true
            }
            MotionEvent.ACTION_MOVE -> {
                if (isDragging && !scaleDetector.isInProgress && currentScale > minScale * 1.02f) {
                    val dx = event.x - lastTouch.x
                    val dy = event.y - lastTouch.y
                    drawMatrix.postTranslate(dx, dy)
                    clampTranslation()
                    imageMatrix = drawMatrix
                    lastTouch.set(event.x, event.y)
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                isDragging = false
            }
        }
        return true
    }
}
