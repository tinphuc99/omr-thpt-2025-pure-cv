package com.omr.thpt2025.omr

import android.content.Context
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Chấm điểm độ đậm ô tô thích ứng và trích xuất toàn bộ 572 ô đáp án (SBD, Mã đề, Phần I, II, III).
 * Đọc toàn bộ ảnh xám vào ByteArray một lần duy nhất giúp chấm 572 ô mất < 5 ms trên điện thoại.
 */
object Extractor {

    private data class DiskOffsets(val dy: IntArray, val dx: IntArray)

    private fun makeDiskMask(radius: Double): DiskOffsets {
        val ir = ceil(radius).toInt()
        val ys = ArrayList<Int>()
        val xs = ArrayList<Int>()
        val r2 = radius * radius
        for (y in -ir..ir) {
            for (x in -ir..ir) {
                if (x * x + y * y <= r2) {
                    ys += y; xs += x
                }
            }
        }
        return DiskOffsets(ys.toIntArray(), xs.toIntArray())
    }

    private val INNER_DISK = makeDiskMask(7.3)
    private val TIGHT_DISK = makeDiskMask(6.3)

    /** Tính phân vị tuyến tính (khớp np.percentile). */
    private fun percentile(values: DoubleArray, p: Double): Double {
        if (values.isEmpty()) return 0.0
        val sorted = values.copyOf()
        sorted.sort()
        if (sorted.size == 1) return sorted[0]
        val pos = (p / 100.0) * (sorted.size - 1)
        val lo = pos.toInt()
        val hi = min(lo + 1, sorted.size - 1)
        val frac = pos - lo
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    private fun percentileList(values: List<Double>, p: Double): Double {
        if (values.isEmpty()) return 0.0
        val arr = DoubleArray(values.size) { values[it] }
        return percentile(arr, p)
    }

    private fun measureBubble(
        grayBytes: ByteArray,
        maskBytes: ByteArray,
        w: Int,
        h: Int,
        spec: BubbleSpec,
        secDx: Float,
        secDy: Float
    ): BubbleMeasurement {
        val cx = spec.cx + secDx
        val cy = spec.cy + secDy
        val icx = cx.roundToInt()
        val icy = cy.roundToInt()

        if (icx < 10 || icy < 10 || icx >= w - 10 || icy >= h - 10) {
            return BubbleMeasurement(spec, cx, cy, spec.r, visible = false, status = "cropped")
        }

        val disk = if (spec.section == "sbd" || spec.section == "mdt") TIGHT_DISK else INNER_DISK
        val n = disk.dy.size
        var visCount = 0
        for (k in 0 until n) {
            val idx = (icy + disk.dy[k]) * w + (icx + disk.dx[k])
            if ((maskBytes[idx].toInt() and 0xFF) > 128) visCount++
        }
        if (visCount.toDouble() / n.toDouble() < 0.80) {
            return BubbleMeasurement(spec, cx, cy, spec.r, visible = false, status = "cropped")
        }

        // Ước lượng độ sáng nền giấy cục bộ (phân vị 90 trong cửa sổ 39x39 quanh ô)
        val y0 = max(0, icy - 19); val y1 = min(h, icy + 20)
        val x0 = max(0, icx - 19); val x1 = min(w, icx + 20)
        val hist = IntArray(256)
        var totalNeigh = 0
        for (yy in y0 until y1) {
            val rowOff = yy * w
            for (xx in x0 until x1) {
                hist[grayBytes[rowOff + xx].toInt() and 0xFF]++
                totalNeigh++
            }
        }
        val targetRank = ((totalNeigh - 1) * 0.90).roundToInt()
        var acc = 0
        var p90Paper = 255.0
        for (v in 0..255) {
            acc += hist[v]
            if (acc > targetRank) {
                p90Paper = v.toDouble()
                break
            }
        }
        val localPaper = max(p90Paper, 180.0)

        val darkness = DoubleArray(n)
        var sumDark = 0.0
        var fillCnt = 0
        for (k in 0 until n) {
            val idx = (icy + disk.dy[k]) * w + (icx + disk.dx[k])
            val v = (grayBytes[idx].toInt() and 0xFF).toDouble()
            val d = max(0.0, min(255.0, localPaper - v))
            darkness[k] = d
            sumDark += d
            if (d > 24.0) fillCnt++
        }

        val meanDark = sumDark / n.toDouble()
        val p45Dark = percentile(darkness, 45.0)
        val p20Dark = percentile(darkness, 20.0)
        val fillRatio = fillCnt.toDouble() / n.toDouble()
        val rawScore = 0.55 * meanDark + 0.45 * p45Dark

        return BubbleMeasurement(
            spec = spec, cx = cx, cy = cy, r = spec.r, visible = true,
            meanDark = meanDark, p45Dark = p45Dark, fillRatio = fillRatio,
            rawScore = rawScore, p20Dark = p20Dark
        )
    }

    private fun baselineAndDeltasColumns(cols: List<List<BubbleMeasurement>>): Double {
        val bases = ArrayList<Double>()
        val colRel = ArrayList<DoubleArray>(cols.size)
        for (col in cols) {
            val vis = col.filter { it.visible }.map { it.rawScore }
            val base = if (vis.isNotEmpty()) percentileList(vis, 40.0) else 0.0
            if (vis.isNotEmpty()) bases += base
            colRel += DoubleArray(col.size) { i -> if (col[i].visible) col[i].rawScore - base else 0.0 }
        }

        // Khử độ lệch đều theo từng hàng ngang (rowIdx 0..11) trên 24 cột Phần III khi giấy hơi cong mép dưới
        val rowVals = HashMap<Int, ArrayList<Double>>()
        for (c in cols.indices) {
            for (i in cols[c].indices) {
                val m = cols[c][i]
                if (m.visible) {
                    rowVals.getOrPut(m.spec.rowIdx) { ArrayList() }.add(colRel[c][i])
                }
            }
        }
        val rowBias = HashMap<Int, Double>()
        for ((rIdx, vals) in rowVals) {
            rowBias[rIdx] = if (vals.size >= 6) percentileList(vals, 20.0).coerceIn(0.0, 30.0) else 0.0
        }

        for (c in cols.indices) {
            for (i in cols[c].indices) {
                val m = cols[c][i]
                if (m.visible) {
                    val rb = rowBias[m.spec.rowIdx] ?: 0.0
                    m.deltaScore = max(0.0, colRel[c][i] - rb)
                }
            }
        }
        return if (bases.isNotEmpty()) percentileList(bases, 50.0) else 0.0
    }

    private fun baselineAndDeltasSbdMdt(
        sbdCols: List<List<BubbleMeasurement>>,
        mdtCols: List<List<BubbleMeasurement>>
    ): Double {
        val allCols = sbdCols + mdtCols
        val colBases = ArrayList<Double>(allCols.size)
        val colRel = ArrayList<DoubleArray>(allCols.size)

        for (col in allCols) {
            val vis = col.filter { it.visible }.map { it.rawScore }
            val cBase = if (vis.isNotEmpty()) percentileList(vis, 40.0) else 0.0
            colBases += cBase
            colRel += DoubleArray(col.size) { r -> if (col[r].visible) col[r].rawScore - cBase else 0.0 }
        }
        val globalColBase = if (colBases.isNotEmpty()) percentileList(colBases, 50.0) else 0.0

        val rowDigitBias = DoubleArray(10)
        for (r in 0 until 10) {
            val rVals = ArrayList<Double>()
            for (c in allCols.indices) {
                if (r < allCols[c].size && allCols[c][r].visible) {
                    rVals += colRel[c][r]
                }
            }
            rowDigitBias[r] = if (rVals.isNotEmpty()) percentileList(rVals, 25.0).coerceIn(-5.0, 45.0) else 0.0
        }

        for (c in allCols.indices) {
            for (r in allCols[c].indices) {
                val m = allCols[c][r]
                if (m.visible) {
                    m.deltaScore = max(0.0, colRel[c][r] - max(0.0, rowDigitBias[r]))
                }
            }
        }
        return globalColBase
    }

    /** Trích xuất đáp án SBD, Mã đề, Phần I, Phần II và Phần III từ phiếu đã căn chỉnh. */
    fun extractAnswers(context: Context, alignment: AlignmentResult): ExtractionResult {
        val out = ExtractionResult()
        for (i in 1..40) out.fc[i.toString()] = emptyList()
        for (i in 1..32) out.tf[i.toString()] = emptyList()
        for (i in 1..6) out.dg[i.toString()] = ""

        val warpedBgr = alignment.warpedBgr
        val validMask = alignment.validMask
        if (!alignment.success || warpedBgr == null || validMask == null) {
            out.errors += alignment.errors.ifEmpty { listOf("Phiếu chưa được căn chỉnh thành công") }
            return out
        }

        val tpl = Template2025.get(context, alignment.templateVariant)
        val (scoringGray, isPink) = Preprocessing.prepareScoringImage(warpedBgr)
        out.isPinkForm = isPink

        val w = scoringGray.cols()
        val h = scoringGray.rows()
        val grayBytes = ByteArray(w * h)
        val maskBytes = ByteArray(w * h)
        scoringGray.get(0, 0, grayBytes)
        validMask.get(0, 0, maskBytes)
        scoringGray.release()

        val secOffs = alignment.sectionOffsets
        fun measureGroup(specs: List<BubbleSpec>, sec: String): List<BubbleMeasurement> {
            val (dx, dy) = secOffs[sec] ?: (0f to 0f)
            return specs.map { sp -> measureBubble(grayBytes, maskBytes, w, h, sp, dx, dy) }
        }

        // 1. Đo toàn bộ 572 ô tròn
        val sbdM = tpl.sbdBubbles.map { col -> measureGroup(col, "sbd") }
        val mdtM = tpl.mdtBubbles.map { col -> measureGroup(col, "mdt") }
        val p1M = tpl.p1Bubbles.mapValues { (_, specs) -> measureGroup(specs, "p1") }
        val p2M = tpl.p2Bubbles.mapValues { (_, specs) -> measureGroup(specs, "p2") }
        val p3M = tpl.p3Bubbles.mapValues { (_, cols) -> cols.map { col -> measureGroup(col, "p3") } }

        // 2. Khử nền ô trống theo đặc thù từng khu vực
        val sbdBase = baselineAndDeltasSbdMdt(sbdM, mdtM)
        val p3AllCols = p3M.values.flatten()
        val p3Base = baselineAndDeltasColumns(p3AllCols)

        val p1VisAll = p1M.values.flatten().filter { it.visible }.map { it.rawScore }
        val p1Base = if (p1VisAll.isNotEmpty()) percentileList(p1VisAll, 35.0) else 0.0
        for (opts in p1M.values) {
            val visRow = opts.filter { it.visible }.map { it.rawScore }
            val rowMin = visRow.minOrNull() ?: p1Base
            val localBase = min(rowMin + 4.0, p1Base + 10.0)
            for (m in opts) if (m.visible) m.deltaScore = max(0.0, m.rawScore - localBase)
        }

        val pairMins = p2M.values.mapNotNull { opts -> opts.filter { it.visible }.minOfOrNull { it.rawScore } }
        val p2Base = if (pairMins.isNotEmpty()) percentileList(pairMins, 50.0) else p1Base
        val emptyCircleRef = percentileList(listOf(p1Base, p2Base, p3Base).filter { it >= 0.0 }, 50.0)
        for (opts in p2M.values) {
            val visRow = opts.filter { it.visible }.map { it.rawScore }
            val rowMin = visRow.minOrNull() ?: p2Base
            val localBase = min(rowMin + 4.0, emptyCircleRef + 10.0)
            for (m in opts) if (m.visible) m.deltaScore = max(0.0, m.rawScore - localBase)
        }

        out.sbdHasInnerDigits = (sbdBase - emptyCircleRef) > 8.0

        val allM = out.measurements
        sbdM.forEach { allM.addAll(it) }
        mdtM.forEach { allM.addAll(it) }
        p1M.values.forEach { allM.addAll(it) }
        p2M.values.forEach { allM.addAll(it) }
        p3M.values.forEach { qCols -> qCols.forEach { allM.addAll(it) } }

        // 3. Tính ngưỡng thích ứng theo độ đậm riêng của từng phiếu
        val p1SecondDeltas = ArrayList<Double>()
        for (opts in p1M.values) {
            val ds = opts.filter { it.visible }.map { it.deltaScore }.sortedDescending()
            if (ds.size >= 2) p1SecondDeltas += ds[1]
        }
        val emptyNoise = if (p1SecondDeltas.isNotEmpty()) percentileList(p1SecondDeltas, 85.0) else 8.0
        val dynamicFloor = max(13.5, emptyNoise * 2.1).coerceIn(13.5, 22.0)

        val strongDeltas = allM.filter {
            it.spec.section in setOf("p1", "p2", "p3") && it.visible &&
                it.deltaScore > 16.0 && it.meanDark > 15.0 && it.p45Dark > 5.0
        }.map { it.deltaScore }

        val baseThresh = if (strongDeltas.size >= 6) {
            val typicalFill = percentileList(strongDeltas, 65.0)
            (0.27 * typicalFill).coerceIn(dynamicFloor, 38.0)
        } else {
            max(28.0, dynamicFloor + 8.0)
        }
        out.adaptiveThreshold = baseThresh

        data class GroupResult(val filled: List<Int>, val amb: List<Int>, val cropped: Boolean)

        fun classifyGroup(
            bubbles: List<BubbleMeasurement>,
            thresh: Double,
            minP45: Double = 5.0,
            allowRelativePrune: Boolean = true,
            singleWinnerRescue: Boolean = false,
            minRescueDelta: Double = 11.5,
            minRescueGap: Double = 8.0,
            minRescueRatio: Double = 2.0,
            rejectPrintedDigit: Boolean = false
        ): GroupResult {
            val hasCropped = bubbles.any { !it.visible }
            fun isPrintedDigit(m: BubbleMeasurement): Boolean {
                if (!rejectPrintedDigit) return false
                return m.deltaScore < 48.0 &&
                    m.p20Dark < 0.52 * max(m.p45Dark, 1.0) &&
                    (m.p45Dark - m.p20Dark) >= 45.0
            }

            val vis = bubbles.mapIndexedNotNull { i, m -> if (m.visible && !isPrintedDigit(m)) i to m else null }
            if (vis.isEmpty()) return GroupResult(emptyList(), emptyList(), hasCropped)

            val candidates = ArrayList<Pair<Int, BubbleMeasurement>>()
            val ambiguous = ArrayList<Pair<Int, BubbleMeasurement>>()
            for ((i, m) in vis) {
                val isSolid = (m.p45Dark >= minP45) || (m.meanDark >= thresh + 8.0 && m.fillRatio >= 0.28)
                if (m.deltaScore >= thresh && isSolid) {
                    candidates += i to m
                } else if (m.deltaScore >= 0.72 * thresh && m.deltaScore >= 12.0 && m.meanDark >= 14.0) {
                    ambiguous += i to m
                }
            }

            if (singleWinnerRescue && candidates.isEmpty() && vis.size >= 2) {
                val ranked = vis.sortedByDescending { it.second.deltaScore }
                val (topI, topM) = ranked[0]
                val secD = ranked[1].second.deltaScore
                val isSolid = (topM.p45Dark >= minP45) || (topM.fillRatio >= 0.28)
                if (topM.deltaScore >= max(minRescueDelta, 0.45 * thresh) &&
                    (topM.deltaScore - secD) >= minRescueGap &&
                    topM.deltaScore >= minRescueRatio * max(secD, 1.0) &&
                    isSolid
                ) {
                    candidates += topI to topM
                    ambiguous.removeAll { it.first == topI }
                }
            }

            val filledIdx = ArrayList<Int>()
            val ambIdx = ArrayList<Int>(ambiguous.map { it.first })
            if (candidates.isNotEmpty()) {
                val maxD = candidates.maxOf { it.second.deltaScore }
                for ((i, m) in candidates) {
                    if (allowRelativePrune && maxD > 75.0 && m.deltaScore < 0.36 * maxD && m.p45Dark < 0.32 * maxD) {
                        m.status = "ambiguous"
                        ambIdx += i
                    } else {
                        m.status = "filled"
                        filledIdx += i
                    }
                }
                if (rejectPrintedDigit && maxD > 60.0) {
                    ambIdx.removeAll { idx -> bubbles[idx].deltaScore < 0.42 * maxD }
                }
            }

            for (i in ambIdx) {
                if (bubbles[i].status == "empty") bubbles[i].status = "ambiguous"
            }
            return GroupResult(filledIdx, ambIdx, hasCropped)
        }

        // Ngưỡng riêng cho SBD/Mã đề
        val sbdThresh: Double
        val sbdMinP45: Double
        if (out.sbdHasInnerDigits) {
            val sbdStrong = allM.filter {
                (it.spec.section == "sbd" || it.spec.section == "mdt") && it.visible && it.deltaScore > 24.0
            }.map { it.deltaScore }
            sbdThresh = if (sbdStrong.size >= 2) {
                (0.50 * percentileList(sbdStrong, 60.0)).coerceIn(28.0, 36.0)
            } else 28.0
            sbdMinP45 = 10.0
        } else {
            sbdThresh = baseThresh
            sbdMinP45 = 5.0
        }

        // 4. Trích xuất SBD (6 cột)
        val sbdSb = StringBuilder()
        sbdM.forEachIndexed { c, col ->
            val (filled, amb, cropped) = classifyGroup(
                col, sbdThresh, minP45 = sbdMinP45,
                singleWinnerRescue = true, minRescueGap = 7.2, rejectPrintedDigit = out.sbdHasInnerDigits
            )
            if (cropped) out.unreadableItems += "SBD cột ${c + 1} (bị cắt)"
            when {
                filled.size == 1 -> sbdSb.append(filled[0])
                filled.size > 1 -> {
                    val bestI = filled.maxBy { col[it].deltaScore }
                    sbdSb.append(bestI)
                    out.multiMarkItems += "SBD cột ${c + 1} (tô ${filled.size} ô: ${filled.joinToString(",")})"
                }
            }
            if (amb.isNotEmpty()) {
                val note = if (filled.isEmpty()) "tô mờ: ${amb.joinToString(",")}" else "tô mờ/tẩy chưa sạch: ${amb.joinToString(",")}"
                out.ambiguousItems += "SBD cột ${c + 1} ($note)"
            }
        }
        out.sbd = sbdSb.toString()
        if (out.sbd.isNotEmpty() && out.sbd.length < 6) {
            out.warnings += "Số báo danh chưa tô đủ 6 chữ số (đọc được: '${out.sbd}')"
        }

        // 5. Trích xuất Mã đề (3 cột)
        val mdtSb = StringBuilder()
        mdtM.forEachIndexed { c, col ->
            val (filled, amb, cropped) = classifyGroup(
                col, sbdThresh, minP45 = sbdMinP45,
                singleWinnerRescue = true, minRescueGap = 7.2, rejectPrintedDigit = out.sbdHasInnerDigits
            )
            if (cropped) out.unreadableItems += "Mã đề cột ${c + 1} (bị cắt)"
            when {
                filled.size == 1 -> mdtSb.append(filled[0])
                filled.size > 1 -> {
                    val bestI = filled.maxBy { col[it].deltaScore }
                    mdtSb.append(bestI)
                    out.multiMarkItems += "Mã đề cột ${c + 1} (tô ${filled.size} ô: ${filled.joinToString(",")})"
                }
            }
            if (amb.isNotEmpty()) {
                val note = if (filled.isEmpty()) "tô mờ: ${amb.joinToString(",")}" else "tô mờ/tẩy chưa sạch: ${amb.joinToString(",")}"
                out.ambiguousItems += "Mã đề cột ${c + 1} ($note)"
            }
        }
        out.mdt = mdtSb.toString()
        if (out.mdt.isNotEmpty() && out.mdt.length < 3) {
            out.warnings += "Mã đề thi chưa tô đủ 3 chữ số (đọc được: '${out.mdt}')"
        }

        // 6. Phần I (40 câu)
        for (qNum in 1..40) {
            val qk = qNum.toString()
            val (filled, amb, cropped) = classifyGroup(
                p1M.getValue(qk), baseThresh, minP45 = 7.0,
                singleWinnerRescue = true, minRescueDelta = max(18.0, 0.78 * baseThresh),
                minRescueGap = 14.0, minRescueRatio = 2.4
            )
            out.fc[qk] = filled
            if (cropped) out.unreadableItems += "Phần I Câu $qNum (bị cắt)"
            if (filled.size > 1) {
                out.multiMarkItems += "Phần I Câu $qNum (tô nhiều ô: ${filled.joinToString("/") { OmrConstants.FC_LABELS[it] }})"
            }
            if (amb.isNotEmpty()) {
                val lbls = amb.joinToString("/") { OmrConstants.FC_LABELS[it] }
                val note = if (filled.isEmpty()) "tô mờ: $lbls" else "tô mờ/vết bẩn: $lbls"
                out.ambiguousItems += "Phần I Câu $qNum ($note)"
            }
        }

        // 7. Phần II (32 ý)
        for (itemNum in 1..32) {
            val ik = itemNum.toString()
            val qIdx = (itemNum - 1) / 4 + 1
            val subLbl = OmrConstants.TF_SUB_LABELS[(itemNum - 1) % 4]
            val (filled, amb, cropped) = classifyGroup(p2M.getValue(ik), baseThresh, minP45 = 8.0)
            out.tf[ik] = filled
            if (cropped) out.unreadableItems += "Phần II Câu $qIdx$subLbl (bị cắt)"
            if (filled.size > 1) out.multiMarkItems += "Phần II Câu $qIdx$subLbl (tô cả Đúng và Sai)"
            if (amb.isNotEmpty()) {
                val lbls = amb.joinToString("/") { OmrConstants.TF_LABELS[it] }
                val note = if (filled.isEmpty()) "tô mờ: $lbls" else "tô mờ/vết bẩn: $lbls"
                out.ambiguousItems += "Phần II Câu $qIdx$subLbl ($note)"
            }
        }

        // 8. Phần III (6 câu)
        for (qNum in 1..6) {
            val qk = qNum.toString()
            val qCols = p3M.getValue(qk)
            val sb = StringBuilder()
            var hasMultiQ = false
            var hasAmbQ = false
            var hasMinusCheck = false
            qCols.forEachIndexed { c, col ->
                val (filled, amb, cropped) = classifyGroup(
                    col, baseThresh, minP45 = 7.0,
                    singleWinnerRescue = true, minRescueDelta = max(17.0, 0.75 * baseThresh),
                    minRescueGap = 12.0, minRescueRatio = 2.4
                )
                if (cropped) out.unreadableItems += "Phần III Câu $qNum cột ${c + 1} (bị cắt)"
                when {
                    filled.size == 1 -> sb.append(col[filled[0]].spec.label)
                    filled.size > 1 -> {
                        hasMultiQ = true
                        val bestI = filled.maxBy { col[it].deltaScore }
                        sb.append(col[bestI].spec.label)
                        val lblList = filled.map { col[it].spec.label }
                        val lbls = lblList.joinToString("/")
                        if (c == 0 && "-" in lblList) {
                            hasMinusCheck = true
                            out.multiMarkItems += "Phần III Câu $qNum cột 1 (tô nhiều ô: $lbls — Cần kiểm tra dấu âm)"
                        } else {
                            out.multiMarkItems += "Phần III Câu $qNum cột ${c + 1} (tô nhiều ô: $lbls — Tô nhiều ô, cần kiểm tra)"
                        }
                    }
                }
                if (amb.isNotEmpty()) {
                    hasAmbQ = true
                    val lblList = amb.map { col[it].spec.label }
                    val lbls = lblList.joinToString("/")
                    if (c == 0 && "-" in lblList) {
                        hasMinusCheck = true
                        out.ambiguousItems += "Phần III Câu $qNum cột 1 (tô mờ: $lbls — Cần kiểm tra dấu âm)"
                    } else {
                        val note = if (filled.isEmpty()) "tô mờ: $lbls" else "tô mờ/vết bẩn: $lbls"
                        out.ambiguousItems += "Phần III Câu $qNum cột ${c + 1} ($note)"
                    }
                }
            }
            out.dg[qk] = sb.toString()
            when {
                hasMinusCheck -> out.dgNotes[qk] = "Cần kiểm tra dấu âm"
                hasMultiQ -> out.dgNotes[qk] = "Tô nhiều ô, cần kiểm tra"
                hasAmbQ -> out.dgNotes[qk] = "Tô mờ, cần kiểm tra"
            }
        }

        if (out.multiMarkItems.isNotEmpty()) {
            out.warnings += "Phát hiện tô nhiều ô (${out.multiMarkItems.size} vị trí): " +
                out.multiMarkItems.take(8).joinToString("; ") +
                if (out.multiMarkItems.size > 8) " ..." else ""
        }
        if (out.ambiguousItems.isNotEmpty()) {
            out.warnings += "Phát hiện ô tô mờ/khó xác định (${out.ambiguousItems.size} vị trí): " +
                out.ambiguousItems.take(6).joinToString("; ") +
                if (out.ambiguousItems.size > 6) " ..." else ""
        }
        if (out.unreadableItems.isNotEmpty()) {
            out.warnings += "Không thể xác định do bị cắt/hỏng (${out.unreadableItems.size} vị trí): " +
                out.unreadableItems.take(6).joinToString("; ") +
                if (out.unreadableItems.size > 6) " ..." else ""
        }

        return out
    }
}
