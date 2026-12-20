package com.omr.thpt2025.omr

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Vẽ đánh dấu trực quan 4 màu, hiển thị 6 ô SBD + 3 ô Mã đề phía trên tiêu đề
 * và khung kết quả Phần III bên phải chữ "Câu 1..6" (100% không che chữ viết tay thí sinh).
 */
object Visualizer {

    fun renderAnnotatedSheet(alignment: AlignmentResult, extraction: ExtractionResult): Mat {
        val warped = alignment.warpedBgr
        if (warped == null) {
            val canvas = Mat(900, 1200, CvType.CV_8UC3, Scalar(248.0, 248.0, 248.0))
            Imgproc.rectangle(canvas, Point(30.0, 30.0), Point(1170.0, 870.0), Scalar(60.0, 60.0, 210.0), 4)
            Imgproc.putText(
                canvas, "KHONG THE NHAN DIEN PHIEU THPT 2025", Point(110.0, 420.0),
                Imgproc.FONT_HERSHEY_SIMPLEX, 1.35, Scalar(40.0, 40.0, 200.0), 3, Imgproc.LINE_AA
            )
            var y = 490.0
            for (err in (alignment.errors + extraction.errors).take(4)) {
                Imgproc.putText(
                    canvas, err.take(85), Point(80.0, y),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.72, Scalar(50.0, 50.0, 50.0), 2, Imgproc.LINE_AA
                )
                y += 45.0
            }
            return canvas
        }

        val vis = warped.clone()
        val overlay = vis.clone()

        val filledPerItem = HashMap<String, Int>()
        for (m in extraction.measurements) {
            if (m.status == "filled") {
                val key = "${m.spec.section}:${m.spec.itemId}"
                filledPerItem[key] = (filledPerItem[key] ?: 0) + 1
            }
        }

        for (m in extraction.measurements) {
            val cx = m.cx.roundToInt().toDouble()
            val cy = m.cy.roundToInt().toDouble()
            val r = m.r.roundToInt()
            val key = "${m.spec.section}:${m.spec.itemId}"
            when (m.status) {
                "filled" -> {
                    val isMulti = (filledPerItem[key] ?: 0) > 1
                    if (isMulti) {
                        Imgproc.circle(overlay, Point(cx, cy), r + 2, Scalar(0.0, 125.0, 255.0), -1)
                        Imgproc.circle(vis, Point(cx, cy), r + 3, Scalar(0.0, 80.0, 240.0), 3, Imgproc.LINE_AA)
                    } else {
                        Imgproc.circle(overlay, Point(cx, cy), r + 1, Scalar(60.0, 200.0, 70.0), -1)
                        Imgproc.circle(vis, Point(cx, cy), r + 2, Scalar(20.0, 145.0, 35.0), 3, Imgproc.LINE_AA)
                    }
                }
                "ambiguous" -> {
                    Imgproc.circle(vis, Point(cx, cy), r + 2, Scalar(0.0, 190.0, 235.0), 2, Imgproc.LINE_AA)
                    Imgproc.putText(
                        vis, "?", Point(cx + r - 2, cy - r + 4),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0.0, 140.0, 210.0), 2, Imgproc.LINE_AA
                    )
                }
                "cropped" -> {
                    Imgproc.line(vis, Point(cx - 6, cy - 6), Point(cx + 6, cy + 6), Scalar(30.0, 30.0, 220.0), 2)
                    Imgproc.line(vis, Point(cx - 6, cy + 6), Point(cx + 6, cy - 6), Scalar(30.0, 30.0, 220.0), 2)
                }
            }
        }

        Core.addWeighted(overlay, 0.30, vis, 0.70, 0.0, vis)
        overlay.release()

        // 1. Hiển thị 6 ô Số báo danh & 3 ô Mã đề ở khoảng trống phía trên tiêu đề (KHÔNG che chữ viết tay)
        val (sbdY0, sbdY1) = if (alignment.templateVariant == "square_marker_2025") 104 to 134 else 120 to 152
        for ((secName, nCols) in listOf("sbd" to 6, "mdt" to 3)) {
            val secMs = extraction.measurements.filter { it.spec.section == secName }
            if (secMs.isEmpty()) continue
            val byCol = Array(nCols) { ArrayList<BubbleMeasurement>() }
            for (m in secMs) if (m.spec.colIdx in 0 until nCols) byCol[m.spec.colIdx].add(m)
            if (byCol.any { it.isEmpty() }) continue

            val colXs = DoubleArray(nCols) { c -> byCol[c].map { it.cx.toDouble() }.average() }
            val step = if (nCols > 1) {
                val diffs = DoubleArray(nCols - 1) { i -> colXs[i + 1] - colXs[i] }.sorted()
                diffs[diffs.size / 2]
            } else 30.0
            val halfW = max(12, (step * 0.50).roundToInt())

            for (c in 0 until nCols) {
                val colM = byCol[c]
                val cxC = colXs[c].roundToInt()
                val x0 = (cxC - halfW).toDouble()
                val x1 = (cxC + halfW).toDouble()
                val filledM = colM.filter { it.status == "filled" }
                val ambM = colM.filter { it.status == "ambiguous" }
                val hasCrop = colM.any { it.status == "cropped" }

                val ch: String
                val bgCol: Scalar; val bdCol: Scalar; val txtCol: Scalar
                when {
                    filledM.size == 1 && ambM.isEmpty() -> {
                        ch = filledM[0].spec.rowIdx.toString()
                        bgCol = Scalar(235.0, 252.0, 235.0); bdCol = Scalar(25.0, 145.0, 40.0); txtCol = Scalar(15.0, 110.0, 25.0)
                    }
                    filledM.size > 1 -> {
                        ch = filledM.maxBy { it.deltaScore }.spec.rowIdx.toString()
                        bgCol = Scalar(222.0, 240.0, 255.0); bdCol = Scalar(0.0, 100.0, 240.0); txtCol = Scalar(0.0, 70.0, 200.0)
                    }
                    filledM.size == 1 -> {
                        ch = filledM[0].spec.rowIdx.toString()
                        bgCol = Scalar(228.0, 248.0, 255.0); bdCol = Scalar(0.0, 165.0, 230.0); txtCol = Scalar(0.0, 115.0, 190.0)
                    }
                    hasCrop -> {
                        ch = "X"
                        bgCol = Scalar(235.0, 235.0, 255.0); bdCol = Scalar(30.0, 30.0, 220.0); txtCol = Scalar(30.0, 30.0, 220.0)
                    }
                    ambM.isNotEmpty() -> {
                        ch = "?"
                        bgCol = Scalar(228.0, 248.0, 255.0); bdCol = Scalar(0.0, 165.0, 230.0); txtCol = Scalar(0.0, 115.0, 190.0)
                    }
                    else -> {
                        ch = "-"
                        bgCol = Scalar(245.0, 247.0, 250.0); bdCol = Scalar(160.0, 170.0, 180.0); txtCol = Scalar(130.0, 140.0, 150.0)
                    }
                }

                Imgproc.rectangle(vis, Point(x0, sbdY0.toDouble()), Point(x1, sbdY1.toDouble()), bgCol, -1)
                Imgproc.rectangle(vis, Point(x0, sbdY0.toDouble()), Point(x1, sbdY1.toDouble()), bdCol, 2)
                val sz = Imgproc.getTextSize(ch, Imgproc.FONT_HERSHEY_SIMPLEX, 0.72, 2, IntArray(1))
                val tx = cxC - sz.width / 2.0
                val ty = (sbdY0 + sbdY1 + sz.height) / 2.0
                Imgproc.putText(vis, ch, Point(tx, ty), Imgproc.FONT_HERSHEY_SIMPLEX, 0.72, txtCol, 2, Imgproc.LINE_AA)
            }
        }

        // 2. Hiển thị kết quả Phần III bên phải chữ "Câu 1..6" (y=1565..1597, KHÔNG che chữ thí sinh điền)
        val p3Bounds = if (alignment.templateVariant == "square_marker_2025") {
            listOf(140 to 360, 360 to 582, 582 to 800, 800 to 1018, 1018 to 1236, 1236 to 1455)
        } else {
            listOf(126 to 348, 348 to 569, 569 to 790, 790 to 1011, 1011 to 1232, 1232 to 1453)
        }
        val p3Y0 = 1565.0; val p3Y1 = 1597.0
        for (qIdx in 0 until 6) {
            val qk = (qIdx + 1).toString()
            val value = extraction.dg[qk].orEmpty()
            val note = extraction.dgNotes[qk].orEmpty()
            if (note.isEmpty() && value.isEmpty()) continue

            val (pl, pr) = p3Bounds[qIdx]
            val slotLeft = pl + 100
            val slotRight = pr - 6
            val maxW = max(80, slotRight - slotLeft)

            val lbl: String
            val bgCol: Scalar; val bdCol: Scalar; val txtCol: Scalar
            var scaleTxt: Double; val thickTxt: Int
            if (note.isNotEmpty()) {
                lbl = when {
                    "dấu âm" in note -> if (value.isNotEmpty()) "KT dau am:$value" else "KT dau am"
                    "nhiều ô" in note -> if (value.isNotEmpty()) "KT nhieu:$value" else "KT nhieu o"
                    else -> if (value.isNotEmpty()) "KT mo:$value" else "KT to mo"
                }
                bgCol = Scalar(222.0, 240.0, 255.0); bdCol = Scalar(0.0, 100.0, 240.0); txtCol = Scalar(0.0, 70.0, 200.0)
                scaleTxt = 0.44; thickTxt = 1
            } else {
                lbl = value
                bgCol = Scalar(235.0, 252.0, 235.0); bdCol = Scalar(25.0, 145.0, 40.0); txtCol = Scalar(15.0, 110.0, 25.0)
                scaleTxt = 0.68; thickTxt = 2
            }

            var sz = Imgproc.getTextSize(lbl, Imgproc.FONT_HERSHEY_SIMPLEX, scaleTxt, thickTxt, IntArray(1))
            while (scaleTxt > 0.34 && sz.width + 10 > maxW) {
                scaleTxt -= 0.03
                sz = Imgproc.getTextSize(lbl, Imgproc.FONT_HERSHEY_SIMPLEX, scaleTxt, thickTxt, IntArray(1))
            }
            val boxW = min(maxW.toDouble(), max(64.0, sz.width + 12.0))
            val bx1 = slotRight.toDouble()
            val bx0 = bx1 - boxW
            Imgproc.rectangle(vis, Point(bx0, p3Y0), Point(bx1, p3Y1), bgCol, -1)
            Imgproc.rectangle(vis, Point(bx0, p3Y0), Point(bx1, p3Y1), bdCol, 2)
            val tx = bx0 + (boxW - sz.width) / 2.0
            val ty = (p3Y0 + p3Y1 + sz.height) / 2.0
            Imgproc.putText(vis, lbl, Point(tx, ty), Imgproc.FONT_HERSHEY_SIMPLEX, scaleTxt, txtCol, thickTxt, Imgproc.LINE_AA)
        }

        // 3. Thanh tóm tắt phía trên cùng (y=0..74)
        val fcCount = extraction.fc.values.count { it.isNotEmpty() }
        val tfCount = extraction.tf.values.count { it.isNotEmpty() }
        val dgCount = extraction.dg.values.count { it.isNotEmpty() }

        val nMulti = extraction.multiMarkItems.size
        val nAmb = extraction.ambiguousItems.size
        val nCrop = extraction.unreadableItems.size
        val nPos = nMulti + nAmb + nCrop
        val nSheetWarn = alignment.warnings.size + max(
            0,
            extraction.warnings.size - (if (nMulti > 0) 1 else 0) - (if (nAmb > 0) 1 else 0) - (if (nCrop > 0) 1 else 0)
        )
        val hasAnyWarn = nPos > 0 || nSheetWarn > 0

        val barColor = if (!hasAnyWarn) Scalar(30.0, 125.0, 50.0) else Scalar(20.0, 125.0, 215.0)
        Imgproc.rectangle(vis, Point(0.0, 0.0), Point(vis.cols().toDouble(), 74.0), barColor, -1)

        val headerLeft = "SBD: ${extraction.sbd.ifEmpty { "------" }}  |  " +
            "MDT: ${extraction.mdt.ifEmpty { "---" }}  |  " +
            "P.I: $fcCount/40  |  P.II: $tfCount/32  |  P.III: $dgCount/6"
        val lw = Imgproc.getTextSize(headerLeft, Imgproc.FONT_HERSHEY_SIMPLEX, 0.84, 2, IntArray(1)).width
        Imgproc.putText(
            vis, headerLeft, Point(24.0, 48.0),
            Imgproc.FONT_HERSHEY_SIMPLEX, 0.84, Scalar(255.0, 255.0, 255.0), 2, Imgproc.LINE_AA
        )

        val statusRight = when {
            !hasAnyWarn -> "OK (SIFT: ${alignment.siftInliers})"
            nPos > 0 -> {
                val parts = ArrayList<String>()
                if (nMulti > 0) parts += "$nMulti nhieu o"
                if (nAmb > 0) parts += "$nAmb mo"
                if (nCrop > 0) parts += "$nCrop cat"
                "CB $nPos vi tri (${parts.joinToString(", ")})"
            }
            else -> "CB phieu: $nSheetWarn"
        }

        var rightScale = 0.72
        var tw = Imgproc.getTextSize(statusRight, Imgproc.FONT_HERSHEY_SIMPLEX, rightScale, 2, IntArray(1)).width
        while (rightScale > 0.48 && (vis.cols() - tw - 24.0) < (24.0 + lw + 20.0)) {
            rightScale -= 0.06
            tw = Imgproc.getTextSize(statusRight, Imgproc.FONT_HERSHEY_SIMPLEX, rightScale, 2, IntArray(1)).width
        }
        Imgproc.putText(
            vis, statusRight, Point(vis.cols() - tw - 24.0, 48.0),
            Imgproc.FONT_HERSHEY_SIMPLEX, rightScale, Scalar(255.0, 255.0, 255.0), 2, Imgproc.LINE_AA
        )

        // 4. Khung chú giải màu sắc ở góc dưới bên phải
        Imgproc.rectangle(vis, Point(1120.0, 2198.0), Point(1580.0, 2248.0), Scalar(245.0, 245.0, 245.0), -1)
        Imgproc.rectangle(vis, Point(1120.0, 2198.0), Point(1580.0, 2248.0), Scalar(180.0, 180.0, 180.0), 1)
        Imgproc.circle(vis, Point(1145.0, 2223.0), 9, Scalar(20.0, 145.0, 35.0), -1)
        Imgproc.putText(vis, "Hop le", Point(1162.0, 2229.0), Imgproc.FONT_HERSHEY_SIMPLEX, 0.58, Scalar(30.0, 30.0, 30.0), 2, Imgproc.LINE_AA)
        Imgproc.circle(vis, Point(1275.0, 2223.0), 9, Scalar(0.0, 100.0, 250.0), -1)
        Imgproc.putText(vis, "Nhieu o", Point(1292.0, 2229.0), Imgproc.FONT_HERSHEY_SIMPLEX, 0.58, Scalar(30.0, 30.0, 30.0), 2, Imgproc.LINE_AA)
        Imgproc.circle(vis, Point(1420.0, 2223.0), 9, Scalar(0.0, 190.0, 235.0), 2)
        Imgproc.putText(vis, "To mo", Point(1438.0, 2229.0), Imgproc.FONT_HERSHEY_SIMPLEX, 0.58, Scalar(30.0, 30.0, 30.0), 2, Imgproc.LINE_AA)

        return vis
    }
}
