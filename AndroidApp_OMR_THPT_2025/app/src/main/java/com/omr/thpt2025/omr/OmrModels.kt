package com.omr.thpt2025.omr

import android.net.Uri
import org.opencv.core.Mat

/** Hằng số nhãn đáp án chuẩn kỳ thi THPT Quốc gia 2025. */
object OmrConstants {
    val FC_LABELS = listOf("A", "B", "C", "D")
    val TF_LABELS = listOf("Đúng", "Sai")
    val TF_SUB_LABELS = listOf("a", "b", "c", "d")
    val DG_ROW_CHARS = listOf("-", ",", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
}

/** Tọa độ chuẩn của 1 ô tròn trên khung 1600x2260 px. */
data class BubbleSpec(
    val cx: Float,
    val cy: Float,
    val r: Float,
    val section: String,
    val itemId: String,
    val colIdx: Int,
    val rowIdx: Int,
    val label: String
)

/** Báo cáo đánh giá chất lượng ảnh đầu vào. */
data class ImageQualityReport(
    val width: Int,
    val height: Int,
    val blurScore: Double,
    val meanBrightness: Double,
    val contrastStd: Double,
    val isBlurry: Boolean,
    val isLowContrast: Boolean,
    val isDark: Boolean,
    val isOverexposed: Boolean,
    val warnings: List<String>
)

/** Kết quả căn chỉnh hình học SIFT + 10 góc khung bảng + valid_mask. */
data class AlignmentResult(
    val success: Boolean,
    val warpedBgr: Mat? = null,
    val validMask: Mat? = null,
    val homography: Mat? = null,
    val siftInliers: Int = 0,
    val rotationDeg: Double = 0.0,
    val templateVariant: String = "standard_2025",
    val sectionCoverage: Map<String, Double> = emptyMap(),
    val sectionOffsets: Map<String, Pair<Float, Float>> = emptyMap(),
    val nccP2: Double = 0.0,
    val nccP3: Double = 0.0,
    val gapDarkRatio: Double = 0.0,
    val warnings: List<String> = emptyList(),
    val errors: List<String> = emptyList()
) {
    fun releaseMats() {
        warpedBgr?.release()
        validMask?.release()
        homography?.release()
    }
}

/** Kết quả đo độ tối và phân loại của từng ô tròn trong 572 ô. */
data class BubbleMeasurement(
    val spec: BubbleSpec,
    val cx: Float,
    val cy: Float,
    val r: Float,
    val visible: Boolean,
    val meanDark: Double = 0.0,
    val p45Dark: Double = 0.0,
    val fillRatio: Double = 0.0,
    val rawScore: Double = 0.0,
    val p20Dark: Double = 0.0,
    var deltaScore: Double = 0.0,
    var status: String = "empty" // empty | filled | ambiguous | cropped
)

/** Kết quả trích xuất toàn bộ đáp án trên 1 phiếu THPT 2025. */
data class ExtractionResult(
    var sbd: String = "",
    var mdt: String = "",
    val fc: MutableMap<String, List<Int>> = linkedMapOf(),
    val tf: MutableMap<String, List<Int>> = linkedMapOf(),
    val dg: MutableMap<String, String> = linkedMapOf(),
    val dgNotes: MutableMap<String, String> = linkedMapOf(),
    val measurements: MutableList<BubbleMeasurement> = mutableListOf(),
    val multiMarkItems: MutableList<String> = mutableListOf(),
    val ambiguousItems: MutableList<String> = mutableListOf(),
    val unreadableItems: MutableList<String> = mutableListOf(),
    val warnings: MutableList<String> = mutableListOf(),
    val errors: MutableList<String> = mutableListOf(),
    var adaptiveThreshold: Double = 0.0,
    var isPinkForm: Boolean = false,
    var sbdHasInnerDigits: Boolean = false
)

/** Bản ghi chuẩn output.json cho 1 phiếu đã chấm. */
data class OmrRecord(
    val org: String,
    var out: String,
    val warn: String,
    val err: List<String>,
    val fc: Map<String, List<Int>>,
    val tf: Map<String, List<Int>>,
    val dg: Map<String, String>,
    val sbd: String,
    val mdt: String
)

/** Mục dữ liệu hoàn chỉnh hiển thị trong danh sách chấm đơn lẻ / hàng loạt trên Android. */
data class GradedSheetItem(
    val id: Long,
    val filename: String,
    val sourceUri: Uri?,
    val sourcePath: String,
    val record: OmrRecord,
    val gradedJpgBytes: ByteArray?,
    val templateVariant: String,
    val siftInliers: Int,
    val rotationDeg: Double,
    val adaptiveThreshold: Double,
    val dgNotes: Map<String, String>,
    val nPosWarn: Int,
    val elapsedMs: Long
) {
    val isError: Boolean get() = record.err.isNotEmpty()
    val hasWarning: Boolean get() = !isError && record.warn.isNotBlank()
    val isCleanOk: Boolean get() = !isError && record.warn.isBlank()
}
