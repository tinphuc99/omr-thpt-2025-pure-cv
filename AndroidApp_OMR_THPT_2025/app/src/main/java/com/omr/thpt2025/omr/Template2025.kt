package com.omr.thpt2025.omr

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.features2d.SIFT
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc

/**
 * Hình học chuẩn 1600x2260 px của phiếu trả lời trắc nghiệm THPT 2025 (572 ô tròn)
 * kèm bộ nhớ đệm đặc trưng SIFT (2 mật độ) và bản đồ cạnh Sobel mẫu chuẩn.
 */
class Template2025 private constructor(
    context: Context,
    val variant: String
) {
    val canonW: Int
    val canonH: Int
    val siftScale: Double

    val templateHalf: Mat
    val templateFull: Mat
    val templateEdge: Mat

    val siftStd: SIFT
    val kpTpl: MatOfKeyPoint
    val desTpl: Mat

    val siftDense: SIFT
    val kpTplDense: MatOfKeyPoint
    val desTplDense: Mat

    val sbdBubbles: List<List<BubbleSpec>>
    val mdtBubbles: List<List<BubbleSpec>>
    val p1Bubbles: Map<String, List<BubbleSpec>>
    val p2Bubbles: Map<String, List<BubbleSpec>>
    val p3Bubbles: Map<String, List<List<BubbleSpec>>>
    val sectionBoxes: Map<String, Rect>

    init {
        val (geomFile, imgFile) = VARIANT_FILES[variant]
            ?: throw IllegalArgumentException("Biến thể mẫu không hợp lệ: $variant")

        val jsonText = context.assets.open(geomFile).bufferedReader(Charsets.UTF_8).use { it.readText() }
        val raw = JSONObject(jsonText)
        canonW = raw.getInt("canon_w")
        canonH = raw.getInt("canon_h")

        // Đọc ảnh mẫu nửa độ phân giải (800x1130) từ assets bằng OpenCV imdecode
        val imgBytes = context.assets.open(imgFile).use { it.readBytes() }
        val buf = MatOfByte(*imgBytes)
        templateHalf = Imgcodecs.imdecode(buf, Imgcodecs.IMREAD_GRAYSCALE)
        buf.release()
        require(!templateHalf.empty()) { "Không đọc được ảnh mẫu chuẩn: $imgFile" }
        siftScale = templateHalf.cols().toDouble() / canonW.toDouble()

        // Phóng lên 1600x2260 để tính bản đồ cạnh Sobel và so khớp tiêu đề Phần II/III
        templateFull = Mat()
        Imgproc.resize(templateHalf, templateFull, Size(canonW.toDouble(), canonH.toDouble()), 0.0, 0.0, Imgproc.INTER_CUBIC)
        templateEdge = Preprocessing.computeEdgeMagnitude(templateFull)

        // Tính trước đặc trưng SIFT ở 2 mức mật độ (2800 nhanh & 5000 dày dự phòng)
        siftStd = SIFT.create(2800)
        kpTpl = MatOfKeyPoint()
        desTpl = Mat()
        siftStd.detectAndCompute(templateHalf, Mat(), kpTpl, desTpl)

        siftDense = SIFT.create(5000, 3, 0.025, 10.0, 1.6)
        kpTplDense = MatOfKeyPoint()
        desTplDense = Mat()
        siftDense.detectAndCompute(templateHalf, Mat(), kpTplDense, desTplDense)

        // Xây dựng lưới 572 ô tròn chuẩn (60 SBD + 30 Mã đề + 160 Phần I + 64 Phần II + 258 Phần III)
        sbdBubbles = buildGridCols(raw.getJSONObject("sbd"), "sbd")
        mdtBubbles = buildGridCols(raw.getJSONObject("mdt"), "mdt")
        p1Bubbles = buildP1Bubbles(raw.getJSONObject("p1"))
        p2Bubbles = buildP2Bubbles(raw.getJSONObject("p2"))
        p3Bubbles = buildP3Bubbles(raw.getJSONObject("p3"))

        sectionBoxes = if (variant == "square_marker_2025") {
            linkedMapOf(
                "sbd" to Rect(1160, 215, 1365 - 1160, 655 - 215),
                "mdt" to Rect(1395, 215, 1505 - 1395, 655 - 215),
                "p1" to Rect(115, 795, 1480 - 115, 1190 - 795),
                "p2" to Rect(115, 1265, 1480 - 115, 1490 - 1265),
                "p3" to Rect(115, 1595, 1480 - 115, 2125 - 1595)
            )
        } else {
            linkedMapOf(
                "sbd" to Rect(1140, 270, 1335 - 1140, 700 - 270),
                "mdt" to Rect(1370, 270, 1480 - 1370, 700 - 270),
                "p1" to Rect(125, 780, 1455 - 125, 1195 - 780),
                "p2" to Rect(125, 1270, 1455 - 125, 1495 - 1270),
                "p3" to Rect(125, 1585, 1455 - 125, 2095 - 1585)
            )
        }
    }

    private fun jsonToFloatList(arr: JSONArray): List<Float> =
        List(arr.length()) { i -> arr.getDouble(i).toFloat() }

    private fun buildGridCols(grid: JSONObject, sec: String): List<List<BubbleSpec>> {
        val xs = jsonToFloatList(grid.getJSONArray("xs"))
        val ys = jsonToFloatList(grid.getJSONArray("ys"))
        val r = grid.getDouble("r").toFloat()
        return xs.mapIndexed { c, x ->
            ys.mapIndexed { row, y ->
                BubbleSpec(x, y, r, sec, "${sec}_$c", c, row, row.toString())
            }
        }
    }

    private fun buildP1Bubbles(grid: JSONObject): Map<String, List<BubbleSpec>> {
        val xs = jsonToFloatList(grid.getJSONArray("xs"))
        val ys = jsonToFloatList(grid.getJSONArray("ys"))
        val r = grid.getDouble("r").toFloat()
        val out = linkedMapOf<String, List<BubbleSpec>>()
        for (block in 0 until 4) {
            for (row in 0 until 10) {
                val qKey = (block * 10 + row + 1).toString()
                out[qKey] = List(4) { optIdx ->
                    BubbleSpec(
                        xs[block * 4 + optIdx], ys[row], r,
                        "p1", qKey, optIdx, row, OmrConstants.FC_LABELS[optIdx]
                    )
                }
            }
        }
        return out
    }

    private fun buildP2Bubbles(grid: JSONObject): Map<String, List<BubbleSpec>> {
        val xs = jsonToFloatList(grid.getJSONArray("xs"))
        val ys = jsonToFloatList(grid.getJSONArray("ys"))
        val r = grid.getDouble("r").toFloat()
        val out = linkedMapOf<String, List<BubbleSpec>>()
        for (qIdx in 0 until 8) {
            for (subIdx in 0 until 4) {
                val itemKey = (qIdx * 4 + subIdx + 1).toString()
                out[itemKey] = List(2) { optIdx ->
                    BubbleSpec(
                        xs[qIdx * 2 + optIdx], ys[subIdx], r,
                        "p2", itemKey, optIdx, subIdx, OmrConstants.TF_LABELS[optIdx]
                    )
                }
            }
        }
        return out
    }

    private fun buildP3Bubbles(grid: JSONObject): Map<String, List<List<BubbleSpec>>> {
        val xs = jsonToFloatList(grid.getJSONArray("xs"))
        val ys = jsonToFloatList(grid.getJSONArray("ys"))
        val r = grid.getDouble("r").toFloat()
        val validRowsForCol = mapOf(
            0 to (listOf(0) + (2..11).toList()),
            1 to (listOf(1) + (2..11).toList()),
            2 to (listOf(1) + (2..11).toList()),
            3 to (2..11).toList()
        )
        val out = linkedMapOf<String, List<List<BubbleSpec>>>()
        for (qIdx in 0 until 6) {
            val qKey = (qIdx + 1).toString()
            out[qKey] = List(4) { c ->
                val x = xs[qIdx * 4 + c]
                validRowsForCol.getValue(c).map { rowIdx ->
                    BubbleSpec(
                        x, ys[rowIdx], r,
                        "p3", "${qKey}_$c", c, rowIdx, OmrConstants.DG_ROW_CHARS[rowIdx]
                    )
                }
            }
        }
        return out
    }

    companion object {
        private val VARIANT_FILES = mapOf(
            "standard_2025" to ("geometry_2025.json" to "canonical_template_half.png"),
            "square_marker_2025" to ("geometry_square_2025.json" to "square_template_half.png")
        )
        private val cache = mutableMapOf<String, Template2025>()

        @Synchronized
        fun get(context: Context, variant: String = "standard_2025"): Template2025 {
            val key = if (variant in VARIANT_FILES) variant else "standard_2025"
            return cache.getOrPut(key) { Template2025(context.applicationContext, key) }
        }
    }
}
