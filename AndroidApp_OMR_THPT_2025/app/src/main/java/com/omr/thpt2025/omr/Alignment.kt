package com.omr.thpt2025.omr

import android.content.Context
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.DMatch
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.features2d.DescriptorMatcher
import org.opencv.features2d.SIFT
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Căn chỉnh hình học tinh gọn chỉ dùng SIFT + 10 góc khung bảng + mặt nạ valid_mask
 * (không cần 58 vạch định vị hay nắn cong TPS), khớp 1-1 với phiên bản DuAn_PureCV_ChiDung_SIFT.
 */
object Alignment {

    private data class TableAnchor(val cx: Int, val cy: Int, val hw: Int, val hh: Int)

    // 10 mốc góc khung bảng in sẵn trên mẫu standard_2025 (độc lập với 58 vạch viền ngoài)
    private val TABLE_ANCHORS_STD = listOf(
        TableAnchor(220, 260, 110, 60),
        TableAnchor(1300, 290, 120, 60),
        TableAnchor(220, 780, 100, 50),
        TableAnchor(790, 780, 100, 50),
        TableAnchor(1340, 780, 100, 50),
        TableAnchor(220, 1280, 100, 50),
        TableAnchor(1340, 1280, 100, 50),
        TableAnchor(240, 2040, 120, 65),
        TableAnchor(790, 2040, 120, 65),
        TableAnchor(1340, 2040, 120, 65)
    )

    private fun isValidHomography(H: Mat?, srcW: Int, srcH: Int, canonW: Int, canonH: Int): Boolean {
        if (H == null || H.empty() || H.rows() != 3 || H.cols() != 3) return false
        val vals = DoubleArray(9)
        H.get(0, 0, vals)
        if (vals.any { !it.isFinite() }) return false
        val det = vals[0] * vals[4] - vals[1] * vals[3]
        if (det <= 1e-6) return false // Chống lật gương / suy biến

        val hInv = Mat()
        if (Core.invert(H, hInv) == 0.0) {
            hInv.release()
            return false
        }

        val canonPts = MatOfPoint2f(
            Point(80.0, 120.0),
            Point((canonW - 80).toDouble(), 120.0),
            Point((canonW - 80).toDouble(), (canonH - 120).toDouble()),
            Point(80.0, (canonH - 120).toDouble())
        )
        val mappedMat = MatOfPoint2f()
        Core.perspectiveTransform(canonPts, mappedMat, hInv)
        hInv.release(); canonPts.release()

        val mapped = mappedMat.toArray()
        mappedMat.release()
        if (mapped.size != 4 || mapped.any { !it.x.isFinite() || !it.y.isFinite() }) return false

        val polyInt = MatOfPoint(*mapped.map { Point(it.x.roundToInt().toDouble(), it.y.roundToInt().toDouble()) }.toTypedArray())
        val convex = Imgproc.isContourConvex(polyInt)
        val quadArea = Imgproc.contourArea(polyInt)
        polyInt.release()
        if (!convex) return false

        val imgArea = srcW.toDouble() * srcH.toDouble()
        if (quadArea < 0.08 * imgArea || quadArea > 8.0 * imgArea) return false

        val topLen = hypot(mapped[1].x - mapped[0].x, mapped[1].y - mapped[0].y)
        val botLen = hypot(mapped[2].x - mapped[3].x, mapped[2].y - mapped[3].y)
        val leftLen = hypot(mapped[3].x - mapped[0].x, mapped[3].y - mapped[0].y)
        val rightLen = hypot(mapped[2].x - mapped[1].x, mapped[2].y - mapped[1].y)
        if (min(min(topLen, botLen), min(leftLen, rightLen)) < 80.0) return false
        if (max(topLen, botLen) / max(min(topLen, botLen), 1.0) > 2.2) return false
        if (max(leftLen, rightLen) / max(min(leftLen, rightLen), 1.0) > 2.2) return false
        val aspect = ((leftLen + rightLen) * 0.5) / max((topLen + botLen) * 0.5, 1.0)
        return aspect in 0.85..2.15
    }

    private fun estimateRotationDeg(H: Mat): Double {
        val src = MatOfPoint2f(Point(0.0, 0.0), Point(100.0, 0.0))
        val dst = MatOfPoint2f()
        Core.perspectiveTransform(src, dst, H)
        val pts = dst.toArray()
        src.release(); dst.release()
        return Math.toDegrees(atan2(pts[1].y - pts[0].y, pts[1].x - pts[0].x))
    }

    private fun coarseSiftHomography(bgr: Mat, tpl: Template2025): Pair<Mat?, Int> {
        val ih = bgr.rows()
        val iw = bgr.cols()
        val scale = 1130.0 / max(ih, iw).toDouble()
        val sw = max(64, (iw * scale).roundToInt())
        val sh = max(64, (ih * scale).roundToInt())

        val small = Mat()
        Imgproc.resize(
            bgr, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0,
            if (scale < 1.0) Imgproc.INTER_AREA else Imgproc.INTER_CUBIC
        )
        val gray = Mat()
        Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY)
        small.release()

        val flann = DescriptorMatcher.create(DescriptorMatcher.FLANNBASED)

        var bestH: Mat? = null
        var bestInliers = 0

        // Lượt 1: CLAHE chuẩn + SIFT nhanh; Lượt 2 (khi < 45 điểm): khử bóng + Unsharp Mask + SIFT dày
        val pass1Img = Preprocessing.enhanceContrast(gray, 2.5, 8)
        var pass2Img: Mat? = null

        val tplKpArrStd by lazy { tpl.kpTpl.toArray() }
        val tplKpArrDense by lazy { tpl.kpTplDense.toArray() }

        for (passIdx in 0..1) {
            if (passIdx == 1 && bestInliers >= 45) break
            val proc: Mat
            val detector: SIFT
            val desT: Mat
            val ratio: Double
            if (passIdx == 0) {
                proc = pass1Img
                detector = tpl.siftStd
                desT = tpl.desTpl
                ratio = 0.72
            } else {
                val normGray = Preprocessing.normalizeIllumination(gray, 31)
                val blur = Mat()
                val sharp = Mat()
                Imgproc.GaussianBlur(normGray, blur, Size(0.0, 0.0), 2.0)
                Core.addWeighted(normGray, 1.55, blur, -0.55, 0.0, sharp)
                normGray.release(); blur.release()
                pass2Img = Preprocessing.enhanceContrast(sharp, 3.5, 8)
                sharp.release()
                proc = pass2Img
                detector = tpl.siftDense
                desT = tpl.desTplDense
                ratio = 0.76
            }

            val kp = MatOfKeyPoint()
            val des = Mat()
            detector.detectAndCompute(proc, Mat(), kp, des)
            val kpArr = kp.toArray()
            kp.release()
            if (des.empty() || kpArr.size < 18) {
                des.release()
                continue
            }

            val knnMatches = ArrayList<MatOfDMatch>()
            flann.knnMatch(des, desT, knnMatches, 2)
            des.release()

            val good = ArrayList<DMatch>()
            for (mList in knnMatches) {
                val arr = mList.toArray()
                if (arr.size == 2 && arr[0].distance < ratio * arr[1].distance) {
                    good += arr[0]
                }
                mList.release()
            }
            if (good.size < 12) continue

            val kpTArr = if (passIdx == 0) tplKpArrStd else tplKpArrDense
            val ptsSrc = MatOfPoint2f(*good.map { m ->
                val p = kpArr[m.queryIdx].pt
                Point(p.x / scale, p.y / scale)
            }.toTypedArray())
            val ptsDst = MatOfPoint2f(*good.map { m ->
                val p = kpTArr[m.trainIdx].pt
                Point(p.x / tpl.siftScale, p.y / tpl.siftScale)
            }.toTypedArray())

            var candH: Mat? = null
            var candInliers = 0
            for (method in intArrayOf(Calib3d.RANSAC, Calib3d.USAC_MAGSAC)) {
                Core.setRNGSeed(42)
                val mask = Mat()
                val hTry = Calib3d.findHomography(ptsSrc, ptsDst, method, 8.0, mask, 3000, 0.995)
                if (!mask.empty() && isValidHomography(hTry, iw, ih, tpl.canonW, tpl.canonH)) {
                    candH = hTry
                    candInliers = Core.countNonZero(mask)
                    mask.release()
                    break
                }
                hTry.release(); mask.release()
            }
            if (candH == null) {
                Core.setRNGSeed(42)
                val mask = Mat()
                val aTry = Calib3d.estimateAffine2D(ptsSrc, ptsDst, mask, Calib3d.RANSAC, 10.0, 3000, 0.99, 10)
                if (!aTry.empty() && !mask.empty()) {
                    val hTry = Mat.eye(3, 3, CvType.CV_64F)
                    val aVals = DoubleArray(6)
                    aTry.get(0, 0, aVals)
                    hTry.put(0, 0, aVals[0], aVals[1], aVals[2], aVals[3], aVals[4], aVals[5], 0.0, 0.0, 1.0)
                    if (isValidHomography(hTry, iw, ih, tpl.canonW, tpl.canonH)) {
                        candH = hTry
                        candInliers = Core.countNonZero(mask)
                    } else {
                        hTry.release()
                    }
                }
                aTry.release(); mask.release()
            }
            ptsSrc.release(); ptsDst.release()

            if (candH != null && candInliers > bestInliers) {
                bestH?.release()
                bestH = candH
                bestInliers = candInliers
            } else {
                candH?.release()
            }
        }

        gray.release(); pass1Img.release(); pass2Img?.release()
        return bestH to bestInliers
    }

    /** Tinh chỉnh Homography bằng 10 góc khung bảng in sẵn (không dùng 58 vạch định vị). */
    private fun refineHomographyByTableEdges(bgr: Mat, hCoarse: Mat, tpl: Template2025): Mat {
        if (tpl.variant != "standard_2025") return hCoarse
        val ih = bgr.rows()
        val iw = bgr.cols()
        val ones = Mat(ih, iw, CvType.CV_8U, Scalar(255.0))
        val wC = Mat()
        val mC = Mat()
        Imgproc.warpPerspective(
            bgr, wC, hCoarse, Size(tpl.canonW.toDouble(), tpl.canonH.toDouble()),
            Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(255.0, 255.0, 255.0)
        )
        Imgproc.warpPerspective(
            ones, mC, hCoarse, Size(tpl.canonW.toDouble(), tpl.canonH.toDouble()),
            Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0)
        )
        ones.release()

        val gC = Mat()
        Imgproc.cvtColor(wC, gC, Imgproc.COLOR_BGR2GRAY)
        wC.release()
        val normC = Preprocessing.normalizeIllumination(gC, 45)
        gC.release()
        val eW = Preprocessing.computeEdgeMagnitude(normC)
        normC.release()

        val srcPts = ArrayList<Point>()
        val dstPts = ArrayList<Point>()
        val sr = 30
        for (a in TABLE_ANCHORS_STD) {
            val rx0 = a.cx - a.hw
            val ry0 = a.cy - a.hh
            val rx1 = a.cx + a.hw
            val ry1 = a.cy + a.hh
            val sx0 = max(0, rx0 - sr)
            val sy0 = max(0, ry0 - sr)
            val sx1 = min(tpl.canonW, rx1 + sr)
            val sy1 = min(tpl.canonH, ry1 + sr)

            val mSub = Mat(mC, Rect(sx0, sy0, sx1 - sx0, sy1 - sy0))
            val cov = Core.countNonZero(mSub).toDouble() / (mSub.rows() * mSub.cols()).toDouble()
            mSub.release()
            if (cov < 0.85) continue

            val searchPatch = Mat(eW, Rect(sx0, sy0, sx1 - sx0, sy1 - sy0))
            val refPatch = Mat(tpl.templateEdge, Rect(rx0, ry0, rx1 - rx0, ry1 - ry0))
            val res = Mat()
            Imgproc.matchTemplate(searchPatch, refPatch, res, Imgproc.TM_CCOEFF_NORMED)
            val mm = Core.minMaxLoc(res)
            searchPatch.release(); refPatch.release(); res.release()

            val dx = (sx0 + mm.maxLoc.x) - rx0
            val dy = (sy0 + mm.maxLoc.y) - ry0
            if (mm.maxVal > 0.35 && abs(dx) <= 26.0 && abs(dy) <= 26.0) {
                srcPts += Point(a.cx + dx, a.cy + dy)
                dstPts += Point(a.cx.toDouble(), a.cy.toDouble())
            }
        }
        mC.release(); eW.release()

        if (srcPts.size >= 6) {
            val hInv = Mat()
            if (Core.invert(hCoarse, hInv) != 0.0) {
                val srcMat = MatOfPoint2f(*srcPts.toTypedArray())
                val origMat = MatOfPoint2f()
                Core.perspectiveTransform(srcMat, origMat, hInv)
                val dstMat = MatOfPoint2f(*dstPts.toTypedArray())
                val hRef = Calib3d.findHomography(origMat, dstMat, 0)
                srcMat.release(); origMat.release(); dstMat.release(); hInv.release()
                if (isValidHomography(hRef, iw, ih, tpl.canonW, tpl.canonH)) {
                    hCoarse.release()
                    return hRef
                }
                hRef.release()
            } else {
                hInv.release()
            }
        }
        return hCoarse
    }

    /** Vi căn chỉnh dịch chuyển (dx, dy) từng vùng theo tương quan cạnh Sobel. */
    private fun computeSectionMicroOffsets(warpedBgr: Mat, tpl: Template2025, maxShift: Int = 20): Map<String, Pair<Float, Float>> {
        val g = Mat()
        Imgproc.cvtColor(warpedBgr, g, Imgproc.COLOR_BGR2GRAY)
        val norm = Preprocessing.normalizeIllumination(g, 45)
        g.release()
        val edgeImg = Preprocessing.computeEdgeMagnitude(norm)
        norm.release()

        val offsets = linkedMapOf<String, Pair<Float, Float>>()
        val h = edgeImg.rows()
        val w = edgeImg.cols()
        for ((sec, box) in tpl.sectionBoxes) {
            val x0 = box.x; val y0 = box.y
            val x1 = box.x + box.width; val y1 = box.y + box.height
            val sx0 = max(0, x0 - maxShift)
            val sy0 = max(0, y0 - maxShift)
            val sx1 = min(w, x1 + maxShift)
            val sy1 = min(h, y1 + maxShift)
            if (sy1 - sy0 <= box.height || sx1 - sx0 <= box.width) {
                offsets[sec] = 0f to 0f
                continue
            }
            val patch = Mat(edgeImg, Rect(sx0, sy0, sx1 - sx0, sy1 - sy0))
            val ref = Mat(tpl.templateEdge, box)
            val res = Mat()
            Imgproc.matchTemplate(patch, ref, res, Imgproc.TM_CCOEFF_NORMED)
            val mm = Core.minMaxLoc(res)
            val zx = x0 - sx0
            val zy = y0 - sy0
            val zeroVal = if (zy in 0 until res.rows() && zx in 0 until res.cols()) res.get(zy, zx)[0] else 0.0
            val dx = (mm.maxLoc.x - zx).toFloat()
            val dy = (mm.maxLoc.y - zy).toFloat()
            patch.release(); ref.release(); res.release()

            offsets[sec] = if (mm.maxVal > 0.22 && (mm.maxVal - zeroVal) > 0.015) dx to dy else 0f to 0f
        }
        edgeImg.release()
        return offsets
    }

    private data class StructureCheck(
        val ok: Boolean, val nccP2: Double, val nccP3: Double, val gapDark: Double, val errors: List<String>
    )

    /** Kiểm chứng cấu trúc 3 phần THPT 2025 (bảo vệ chống từ chối oan phiếu cắt mép). */
    private fun verify2025Structure(warpedBgr: Mat, validMask: Mat, tpl: Template2025): StructureCheck {
        val g = Mat()
        Imgproc.cvtColor(warpedBgr, g, Imgproc.COLOR_BGR2GRAY)
        val gray = Preprocessing.normalizeIllumination(g, 45)
        g.release()

        val channels = ArrayList<Mat>(3)
        Core.split(warpedBgr, channels)
        val rNorm = Preprocessing.normalizeIllumination(channels[2], 45)
        channels.forEach { it.release() }

        fun matchNcc(searchRect: Rect, tplRect: Rect): Double {
            val s = Mat(gray, searchRect)
            val t = Mat(tpl.templateFull, tplRect)
            val res = Mat()
            Imgproc.matchTemplate(s, t, res, Imgproc.TM_CCOEFF_NORMED)
            val mv = Core.minMaxLoc(res).maxVal
            s.release(); t.release(); res.release()
            return mv
        }

        val nccP2 = matchNcc(Rect(70, 1205, 320 - 70, 1315 - 1205), Rect(95, 1225, 285 - 95, 1295 - 1225))
        val nccP3 = matchNcc(Rect(70, 1490, 320 - 70, 1600 - 1490), Rect(95, 1510, 285 - 95, 1580 - 1510))

        // Khe trắng cạnh phải giữa Phần II và Phần III (y=1505..1635, x=1495..1545)
        val gapRect = Rect(1495, 1505, 1545 - 1495, 1635 - 1505)
        val gapValid = Mat(validMask, gapRect)
        val gapValidRatio = Core.countNonZero(gapValid).toDouble() / (gapValid.rows() * gapValid.cols()).toDouble()
        val gapDark = if (gapValidRatio > 0.5) {
            val rSub = Mat(rNorm, gapRect)
            val darkMask = Mat()
            Imgproc.threshold(rSub, darkMask, 134.0, 255.0, Imgproc.THRESH_BINARY_INV)
            val validDark = Mat()
            Core.bitwise_and(darkMask, gapValid, validDark)
            val ratio = Core.countNonZero(validDark).toDouble() / (validDark.rows() * validDark.cols()).toDouble()
            rSub.release(); darkMask.release(); validDark.release()
            ratio
        } else 0.0
        gapValid.release(); gray.release(); rNorm.release()

        if (gapDark > 0.055 && (nccP2 < 0.45 || nccP3 < 0.35)) {
            return StructureCheck(
                false, nccP2, nccP3, gapDark,
                listOf(
                    "Không đúng mẫu phiếu THPT 2025 (phát hiện cấu trúc phiếu khác/120 câu: " +
                        "gap_dark=${"%.2f".format(gapDark)}, ncc_p2=${"%.2f".format(nccP2)}, ncc_p3=${"%.2f".format(nccP3)})"
                )
            )
        }

        val p2Mask = Mat(validMask, Rect(95, 1225, 285 - 95, 1295 - 1225))
        val p3Mask = Mat(validMask, Rect(95, 1510, 285 - 95, 1580 - 1510))
        val p2Vis = Core.countNonZero(p2Mask).toDouble() / (p2Mask.rows() * p2Mask.cols()).toDouble()
        val p3Vis = Core.countNonZero(p3Mask).toDouble() / (p3Mask.rows() * p3Mask.cols()).toDouble()
        p2Mask.release(); p3Mask.release()

        if (p2Vis > 0.8 && p3Vis > 0.8 && nccP2 < 0.32 && nccP3 < 0.32) {
            return StructureCheck(
                false, nccP2, nccP3, gapDark,
                listOf("Không khớp cấu trúc 3 phần của phiếu THPT 2025 (ncc_p2=${"%.2f".format(nccP2)}, ncc_p3=${"%.2f".format(nccP3)})")
            )
        }
        return StructureCheck(true, nccP2, nccP3, gapDark, emptyList())
    }

    /** Căn chỉnh phiếu hoàn chỉnh: SIFT → 10 góc khung bảng → valid_mask → kiểm chứng → vi căn chỉnh Sobel. */
    fun alignSheet(context: Context, bgr: Mat): AlignmentResult {
        val stdTpl = Template2025.get(context, "standard_2025")
        val ih = bgr.rows()
        val iw = bgr.cols()

        var (hFinal, siftInliers) = coarseSiftHomography(bgr, stdTpl)
        var activeTpl = stdTpl

        // Tự nhận diện mẫu ô vuông góc square_marker_2025 hoàn toàn bằng tỷ số điểm khớp SIFT
        if (siftInliers < 110) {
            val sqTpl = Template2025.get(context, "square_marker_2025")
            val (hSq, sqInl) = coarseSiftHomography(bgr, sqTpl)
            if (hSq != null && sqInl >= 80 && sqInl >= 1.8 * max(siftInliers, 1)) {
                hFinal?.release()
                hFinal = hSq
                activeTpl = sqTpl
                siftInliers = sqInl
            } else {
                hSq?.release()
            }
        }

        if (hFinal == null || siftInliers < 20) {
            hFinal?.release()
            return AlignmentResult(
                success = false,
                siftInliers = siftInliers,
                errors = listOf("Không thể nhận diện phiếu trắc nghiệm THPT 2025 trong ảnh (chỉ khớp $siftInliers đặc trưng)")
            )
        }

        val warnings = mutableListOf<String>()
        val rotDeg = estimateRotationDeg(hFinal)
        if (abs(rotDeg) > 12.0) {
            warnings += "Phiếu bị xoay/nghiêng ${"%.1f".format(rotDeg)}° (đã tự động căn chỉnh)"
        }

        hFinal = refineHomographyByTableEdges(bgr, hFinal, activeTpl)

        val onesMask = Mat(ih, iw, CvType.CV_8U, Scalar(255.0))
        val warpedFinal = Mat()
        val validMask = Mat()
        Imgproc.warpPerspective(
            bgr, warpedFinal, hFinal, Size(activeTpl.canonW.toDouble(), activeTpl.canonH.toDouble()),
            Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(255.0, 255.0, 255.0)
        )
        Imgproc.warpPerspective(
            onesMask, validMask, hFinal, Size(activeTpl.canonW.toDouble(), activeTpl.canonH.toDouble()),
            Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0)
        )
        onesMask.release()

        var nccP2 = 0.0
        var nccP3 = 0.0
        var gapDark = 0.0
        if (activeTpl.variant == "standard_2025") {
            val sc = verify2025Structure(warpedFinal, validMask, activeTpl)
            nccP2 = sc.nccP2; nccP3 = sc.nccP3; gapDark = sc.gapDark
            if (!sc.ok) {
                hFinal.release()
                return AlignmentResult(
                    success = false,
                    warpedBgr = warpedFinal,
                    validMask = validMask,
                    siftInliers = siftInliers,
                    rotationDeg = rotDeg,
                    nccP2 = nccP2,
                    nccP3 = nccP3,
                    gapDarkRatio = gapDark,
                    warnings = warnings,
                    errors = sc.errors
                )
            }
        }

        val secNames = mapOf(
            "sbd" to "Số báo danh", "mdt" to "Mã đề thi",
            "p1" to "Phần I", "p2" to "Phần II", "p3" to "Phần III"
        )
        val coverage = linkedMapOf<String, Double>()
        for ((sec, box) in activeTpl.sectionBoxes) {
            val sub = Mat(validMask, box)
            val cov = Core.countNonZero(sub).toDouble() / (sub.rows() * sub.cols()).toDouble()
            sub.release()
            coverage[sec] = cov
            if (cov < 0.92) {
                warnings += "Vùng ${secNames[sec]} bị cắt một phần (chỉ còn ${(cov * 100).roundToInt()}% diện tích)"
            }
        }

        val secOffsets = computeSectionMicroOffsets(warpedFinal, activeTpl, maxShift = 20)
        return AlignmentResult(
            success = true,
            warpedBgr = warpedFinal,
            validMask = validMask,
            homography = hFinal,
            siftInliers = siftInliers,
            rotationDeg = rotDeg,
            templateVariant = activeTpl.variant,
            sectionCoverage = coverage,
            sectionOffsets = secOffsets,
            nccP2 = nccP2,
            nccP3 = nccP3,
            gapDarkRatio = gapDark,
            warnings = warnings
        )
    }
}
