package com.omr.thpt2025.omr

import android.content.Context
import android.net.Uri
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfInt
import org.opencv.imgcodecs.Imgcodecs
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Pipeline OMR khép kín chạy 100% offline trên điện thoại Android,
 * cùng bộ xuất output.json, CSV (UTF-8 BOM cho Excel) và TXT báo cáo tiếng Việt.
 */
object OmrPipeline {

    private val idCounter = AtomicLong(1L)

    private fun emptyFc(): Map<String, List<Int>> = (1..40).associate { it.toString() to emptyList() }
    private fun emptyTf(): Map<String, List<Int>> = (1..32).associate { it.toString() to emptyList() }
    private fun emptyDg(): Map<String, String> = (1..6).associate { it.toString() to "" }

    private fun encodeJpgBytes(bgr: Mat, quality: Int = 90): ByteArray {
        val buf = MatOfByte()
        val params = MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, quality)
        Imgcodecs.imencode(".jpg", bgr, buf, params)
        val out = buf.toArray()
        buf.release(); params.release()
        return out
    }

    /** Chấm 1 phiếu từ Mat BGR và đóng gói gọn JPEG bytes để tiết kiệm RAM khi chấm hàng loạt. */
    fun processBgr(
        context: Context,
        bgr: Mat,
        filename: String,
        sourceUri: Uri?,
        sourcePath: String
    ): GradedSheetItem {
        val t0 = SystemClock.elapsedRealtime()
        val quality = Preprocessing.assessImageQuality(bgr)
        val alignment = Alignment.alignSheet(context, bgr)

        val warnings = ArrayList<String>()
        val errors = ArrayList<String>()

        if (!alignment.success) {
            errors += alignment.errors
            warnings += quality.warnings
            val emptyEx = ExtractionResult().apply {
                for (i in 1..40) fc[i.toString()] = emptyList()
                for (i in 1..32) tf[i.toString()] = emptyList()
                for (i in 1..6) dg[i.toString()] = ""
                this.errors += errors
            }
            val annotated = Visualizer.renderAnnotatedSheet(alignment, emptyEx)
            val jpg = encodeJpgBytes(annotated, 90)
            annotated.release()
            alignment.releaseMats()

            val rec = OmrRecord(
                org = sourcePath, out = "", warn = warnings.joinToString(" | "),
                err = errors, fc = emptyFc(), tf = emptyTf(), dg = emptyDg(), sbd = "", mdt = ""
            )
            return GradedSheetItem(
                id = idCounter.getAndIncrement(), filename = filename, sourceUri = sourceUri,
                sourcePath = sourcePath, record = rec, gradedJpgBytes = jpg,
                templateVariant = "unknown", siftInliers = alignment.siftInliers,
                rotationDeg = alignment.rotationDeg, adaptiveThreshold = 0.0,
                dgNotes = emptyMap(), nPosWarn = 0, elapsedMs = SystemClock.elapsedRealtime() - t0
            )
        }

        val extraction = Extractor.extractAnswers(context, alignment)
        warnings += quality.warnings
        warnings += alignment.warnings
        warnings += extraction.warnings
        errors += extraction.errors

        val annotated = Visualizer.renderAnnotatedSheet(alignment, extraction)
        val jpg = encodeJpgBytes(annotated, 90)
        annotated.release()
        alignment.releaseMats()

        val rec = OmrRecord(
            org = sourcePath, out = "", warn = warnings.joinToString(" | "),
            err = errors, fc = extraction.fc.toMap(), tf = extraction.tf.toMap(),
            dg = extraction.dg.toMap(), sbd = extraction.sbd, mdt = extraction.mdt
        )
        val nPosWarn = extraction.multiMarkItems.size + extraction.ambiguousItems.size + extraction.unreadableItems.size

        return GradedSheetItem(
            id = idCounter.getAndIncrement(), filename = filename, sourceUri = sourceUri,
            sourcePath = sourcePath, record = rec, gradedJpgBytes = jpg,
            templateVariant = alignment.templateVariant, siftInliers = alignment.siftInliers,
            rotationDeg = alignment.rotationDeg, adaptiveThreshold = extraction.adaptiveThreshold,
            dgNotes = extraction.dgNotes.toMap(), nPosWarn = nPosWarn,
            elapsedMs = SystemClock.elapsedRealtime() - t0
        )
    }

    fun processUri(context: Context, uri: Uri, filename: String): GradedSheetItem {
        val t0 = SystemClock.elapsedRealtime()
        return try {
            val bgr = Preprocessing.loadBgrFromUri(context, uri)
            try {
                processBgr(context, bgr, filename, uri, uri.toString())
            } finally {
                bgr.release()
            }
        } catch (exc: Exception) {
            val rec = OmrRecord(
                org = uri.toString(), out = "", warn = "", err = listOf(exc.message ?: "Lỗi đọc ảnh"),
                fc = emptyFc(), tf = emptyTf(), dg = emptyDg(), sbd = "", mdt = ""
            )
            GradedSheetItem(
                id = idCounter.getAndIncrement(), filename = filename, sourceUri = uri,
                sourcePath = uri.toString(), record = rec, gradedJpgBytes = null,
                templateVariant = "unknown", siftInliers = 0, rotationDeg = 0.0,
                adaptiveThreshold = 0.0, dgNotes = emptyMap(), nPosWarn = 0,
                elapsedMs = SystemClock.elapsedRealtime() - t0
            )
        }
    }

    fun processFile(context: Context, file: File): GradedSheetItem {
        val t0 = SystemClock.elapsedRealtime()
        return try {
            val bgr = Preprocessing.loadBgrFromFile(file)
            try {
                processBgr(context, bgr, file.name, Uri.fromFile(file), file.absolutePath)
            } finally {
                bgr.release()
            }
        } catch (exc: Exception) {
            val rec = OmrRecord(
                org = file.absolutePath, out = "", warn = "", err = listOf(exc.message ?: "Lỗi đọc ảnh"),
                fc = emptyFc(), tf = emptyTf(), dg = emptyDg(), sbd = "", mdt = ""
            )
            GradedSheetItem(
                id = idCounter.getAndIncrement(), filename = file.name, sourceUri = Uri.fromFile(file),
                sourcePath = file.absolutePath, record = rec, gradedJpgBytes = null,
                templateVariant = "unknown", siftInliers = 0, rotationDeg = 0.0,
                adaptiveThreshold = 0.0, dgNotes = emptyMap(), nPosWarn = 0,
                elapsedMs = SystemClock.elapsedRealtime() - t0
            )
        }
    }

    /** Chuyển 1 OmrRecord sang JSONObject đúng schema output.json (7 khóa chuẩn). */
    fun recordToJsonObject(rec: OmrRecord): JSONObject {
        val fcObj = JSONObject()
        for (i in 1..40) {
            val k = i.toString()
            fcObj.put(k, JSONArray(rec.fc[k].orEmpty()))
        }
        val tfObj = JSONObject()
        for (i in 1..32) {
            val k = i.toString()
            tfObj.put(k, JSONArray(rec.tf[k].orEmpty()))
        }
        val dgObj = JSONObject()
        for (i in 1..6) {
            val k = i.toString()
            dgObj.put(k, rec.dg[k].orEmpty())
        }
        val resObj = JSONObject().apply {
            put("fc", fcObj)
            put("tf", tfObj)
            put("dg", dgObj)
        }
        return JSONObject().apply {
            put("org", rec.org)
            put("out", rec.out)
            put("warn", rec.warn)
            put("err", JSONArray(rec.err))
            put("res", resObj)
            put("sbd", rec.sbd)
            put("mdt", rec.mdt)
        }
    }

    fun recordsToJsonString(records: List<OmrRecord>): String {
        val arr = JSONArray()
        records.forEach { arr.put(recordToJsonObject(it)) }
        return arr.toString(2)
    }

    /** Xuất chuỗi CSV mã hóa UTF-8 có BOM (\uFEFF) tương thích Excel. */
    fun recordsToCsvString(records: List<OmrRecord>): String {
        fun esc(s: String): String = "\"${s.replace("\"", "\"\"")}\""
        val sb = StringBuilder("\uFEFF")
        val headers = mutableListOf("file", "sbd", "mdt", "status", "warn", "err")
        for (i in 1..40) headers += "P1_C$i"
        for (q in 1..8) for (sub in OmrConstants.TF_SUB_LABELS) headers += "P2_C$q$sub"
        for (i in 1..6) headers += "P3_C$i"
        sb.append(headers.joinToString(",") { esc(it) }).append("\r\n")

        for (r in records) {
            val status = when {
                r.err.isNotEmpty() -> "LOI"
                r.warn.isNotEmpty() -> "CANH_BAO"
                else -> "OK"
            }
            val row = mutableListOf(
                File(r.org).name, r.sbd, r.mdt, status, r.warn, r.err.joinToString(" | ")
            )
            for (i in 1..40) {
                val vals = r.fc[i.toString()].orEmpty()
                row += vals.filter { it in 0..3 }.joinToString("/") { OmrConstants.FC_LABELS[it] }
            }
            for (i in 1..32) {
                val vals = r.tf[i.toString()].orEmpty()
                row += vals.filter { it in 0..1 }.joinToString("/") { OmrConstants.TF_LABELS[it] }
            }
            for (i in 1..6) row += r.dg[i.toString()].orEmpty()
            sb.append(row.joinToString(",") { esc(it) }).append("\r\n")
        }
        return sb.toString()
    }

    /** Định dạng báo cáo TXT tiếng Việt dễ đọc. */
    fun recordsToTxtString(records: List<OmrRecord>): String {
        val sb = StringBuilder()
        records.forEachIndexed { idx, r ->
            if (idx > 0) sb.append("\n\n")
            sb.append("====================================================================\n")
            sb.append("TỆP ẢNH    : ${File(r.org).name}\n")
            sb.append("SỐ BÁO DANH: ${r.sbd.ifEmpty { "(Trống)" }}\n")
            sb.append("MÃ ĐỀ THI  : ${r.mdt.ifEmpty { "(Trống)" }}\n")
            if (r.err.isNotEmpty()) sb.append("LỖI        : ${r.err.joinToString(" | ")}\n")
            if (r.warn.isNotEmpty()) sb.append("CẢNH BÁO   : ${r.warn}\n")

            sb.append("\n--- PHẦN I: TRẮC NGHIỆM NHIỀU LỰA CHỌN (1-40) ---\n")
            for (row in 0 until 10) {
                val cells = (0 until 4).map { col ->
                    val q = col * 10 + row + 1
                    val ans = r.fc[q.toString()].orEmpty()
                        .filter { it in 0..3 }
                        .joinToString("/") { OmrConstants.FC_LABELS[it] }
                        .ifEmpty { "-" }
                    String.format("Câu %2d: %-8s", q, ans)
                }
                sb.append(cells.joinToString(" | ")).append("\n")
            }

            sb.append("\n--- PHẦN II: TRẮC NGHIỆM ĐÚNG / SAI (Câu 1-8) ---\n")
            for (q in 1..8) {
                val subs = (0 until 4).map { s ->
                    val ik = ((q - 1) * 4 + s + 1).toString()
                    val ans = r.tf[ik].orEmpty()
                        .filter { it in 0..1 }
                        .joinToString("/") { OmrConstants.TF_LABELS[it] }
                        .ifEmpty { "-" }
                    "${OmrConstants.TF_SUB_LABELS[s]}) $ans"
                }
                sb.append("Câu $q: ${subs.joinToString("   ")}\n")
            }

            sb.append("\n--- PHẦN III: TRẢ LỜI NGẮN (Câu 1-6) ---\n")
            for (q in 1..6) {
                val v = r.dg[q.toString()].orEmpty().ifEmpty { "(Trống)" }
                sb.append("Câu $q: $v\n")
            }
        }
        return sb.toString()
    }
}
