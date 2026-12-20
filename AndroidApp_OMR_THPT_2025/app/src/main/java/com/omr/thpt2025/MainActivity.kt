package com.omr.thpt2025

import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.SystemClock
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.util.Log
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.recyclerview.widget.LinearLayoutManager
import com.google.android.material.tabs.TabLayout
import com.omr.thpt2025.databinding.ActivityMainBinding
import com.omr.thpt2025.omr.GradedSheetItem
import com.omr.thpt2025.omr.OmrConstants
import com.omr.thpt2025.omr.OmrPipeline
import com.omr.thpt2025.omr.Preprocessing
import com.omr.thpt2025.omr.Template2025
import com.omr.thpt2025.ui.BatchSheetAdapter
import com.omr.thpt2025.ui.CameraActivity
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.imgproc.Imgproc
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Màn hình chính của ứng dụng Android: Chụp CameraX, chọn 1 hoặc nhiều ảnh chấm hàng loạt,
 * lọc OK/Cảnh báo/Lỗi, phóng to soi ô tô (không che chữ viết tay) và xuất JSON/CSV/TXT/Ảnh.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var gradingJob: Job? = null

    private val allItems = mutableListOf<GradedSheetItem>()
    private var filteredItems: List<GradedSheetItem> = emptyList()
    private var activeItemId: Long = -1L
    private var activeTabIdx: Int = 0
    private var showGraded: Boolean = true
    private var batchStartMs: Long = 0L
    private var batchTotal: Int = 0
    private var opencvReady: Boolean = false

    private lateinit var batchAdapter: BatchSheetAdapter

    private val cameraLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        if (res.resultCode == RESULT_OK) {
            val path = res.data?.getStringExtra(CameraActivity.EXTRA_CAPTURED_PATH) ?: return@registerForActivityResult
            val f = File(path)
            if (f.exists()) startGradingFiles(listOf(f))
        }
    }

    private val pickImagesLauncher = registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        if (!uris.isNullOrEmpty()) {
            startGradingUris(uris)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        applyEdgeToEdgeInsets()
        setupUi()
        initOpenCvAsync()
    }

    /** Căn chỉnh khoảng đệm an toàn cho thanh trạng thái, tai thỏ và thanh điều hướng trên Android 15+. */
    private fun applyEdgeToEdgeInsets() {
        WindowCompat.getInsetsController(window, window.decorView).isAppearanceLightStatusBars = false
        val headerBaseTop = binding.headerBar.paddingTop
        val headerBaseLeft = binding.headerBar.paddingLeft
        val headerBaseRight = binding.headerBar.paddingRight
        val headerBaseBottom = binding.headerBar.paddingBottom

        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, windowInsets ->
            val bars = windowInsets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            binding.headerBar.setPadding(
                headerBaseLeft + bars.left,
                headerBaseTop + bars.top,
                headerBaseRight + bars.right,
                headerBaseBottom
            )
            binding.mainScroll.setPadding(bars.left, 0, bars.right, bars.bottom)
            windowInsets
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        scope.cancel()
    }

    private fun setupUi() {
        batchAdapter = BatchSheetAdapter { item ->
            activeItemId = item.id
            refreshBatchList()
            renderActiveItem()
        }
        binding.rvBatch.layoutManager = LinearLayoutManager(this, LinearLayoutManager.HORIZONTAL, false)
        binding.rvBatch.adapter = batchAdapter

        binding.btnCamera.setOnClickListener {
            if (!opencvReady) {
                Toast.makeText(this, "Đang nạp OpenCV, vui lòng chờ 1 giây...", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            cameraLauncher.launch(Intent(this, CameraActivity::class.java))
        }

        binding.btnPickImages.setOnClickListener {
            if (!opencvReady) {
                Toast.makeText(this, "Đang nạp OpenCV, vui lòng chờ 1 giây...", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            pickImagesLauncher.launch(arrayOf("image/*"))
        }

        binding.btnStop.setOnClickListener {
            gradingJob?.cancel()
            binding.tvStatus.text = "Đang dừng chấm hàng loạt..."
        }

        binding.chipGroupFilter.setOnCheckedStateChangeListener { _, _ ->
            refreshBatchList()
        }

        binding.toggleViewMode.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (isChecked) {
                showGraded = (checkedId == R.id.btnModeGraded)
                renderPreviewBitmap()
            }
        }

        binding.btnPrev.setOnClickListener { stepItem(-1) }
        binding.btnNext.setOnClickListener { stepItem(1) }

        listOf("Phần I", "Phần II", "Phần III", "JSON").forEach { title ->
            binding.tabDetails.addTab(binding.tabDetails.newTab().setText(title))
        }
        binding.tabDetails.addOnTabSelectedListener(object : TabLayout.OnTabSelectedListener {
            override fun onTabSelected(tab: TabLayout.Tab) {
                activeTabIdx = tab.position
                renderActiveTabText()
            }
            override fun onTabUnselected(tab: TabLayout.Tab) = Unit
            override fun onTabReselected(tab: TabLayout.Tab) = Unit
        })

        binding.btnExportAll.setOnClickListener { exportBatchAllToDownloads() }
        binding.btnSaveImg.setOnClickListener { saveActiveImageToGallery() }
        binding.btnShareJson.setOnClickListener { shareExportFile("output.json", "application/json", OmrPipeline.recordsToJsonString(allItems.map { it.record })) }
        binding.btnShareCsv.setOnClickListener { shareExportFile("results.csv", "text/csv", OmrPipeline.recordsToCsvString(allItems.map { it.record })) }
        binding.btnShareTxt.setOnClickListener { shareExportFile("report.txt", "text/plain", OmrPipeline.recordsToTxtString(allItems.map { it.record })) }
    }

    /** Nạp thư viện OpenCV C++ và tạo trước bộ nhớ đệm SIFT mẫu chuẩn trong luồng nền. */
    private fun initOpenCvAsync() {
        scope.launch {
            val ok = withContext(Dispatchers.Default) {
                val loaded = OpenCVLoader.initLocal()
                if (loaded) {
                    Template2025.get(this@MainActivity, "standard_2025")
                }
                loaded
            }
            opencvReady = ok
            if (ok) {
                binding.tvStatus.text = "Sẵn sàng (100% Offline). Bấm 'Chụp phiếu' hoặc 'Chọn ảnh (1 / nhiều)'."
                // Hỗ trợ intent kiểm thử tự động qua ADB: --es test_dir <thư_mục_trên_máy>
                val testDir = intent?.getStringExtra("test_dir")
                if (!testDir.isNullOrBlank()) {
                    val dir = if (testDir == "app_external") {
                        File(getExternalFilesDir(null), "test_sheets")
                    } else {
                        File(testDir)
                    }
                    val imgs = dir.listFiles()?.filter {
                        it.isFile && it.extension.lowercase(Locale.US) in setOf("jpg", "jpeg", "png", "bmp")
                    }?.sortedBy { it.name }.orEmpty()
                    Log.i("OMR_ANDROID", "TEST_DIR path=${dir.absolutePath} exists=${dir.exists()} canRead=${dir.canRead()} count=${imgs.size}")
                    if (imgs.isNotEmpty()) startGradingFiles(imgs)
                }
            } else {
                binding.tvStatus.text = "Lỗi khởi tạo OpenCV trên thiết bị."
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String {
        try {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val name = c.getString(0)
                    if (!name.isNullOrBlank()) return name
                }
            }
        } catch (_: Exception) {
        }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "phieu_${System.currentTimeMillis()}.jpg"
    }

    private fun setBusy(busy: Boolean) {
        binding.btnCamera.isEnabled = !busy
        binding.btnPickImages.isEnabled = !busy
        binding.btnStop.visibility = if (busy) View.VISIBLE else View.GONE
        binding.progressBar.visibility = if (busy) View.VISIBLE else View.GONE
    }

    private fun startGradingUris(uris: List<Uri>) {
        beginBatch(uris.size) { index ->
            val uri = uris[index]
            val name = queryDisplayName(uri)
            name to { OmrPipeline.processUri(this@MainActivity, uri, name) }
        }
    }

    private fun startGradingFiles(files: List<File>) {
        beginBatch(files.size) { index ->
            val f = files[index]
            f.name to { OmrPipeline.processFile(this@MainActivity, f) }
        }
    }

    private fun beginBatch(total: Int, taskProvider: (Int) -> Pair<String, () -> GradedSheetItem>) {
        gradingJob?.cancel()
        allItems.clear()
        activeItemId = -1L
        batchTotal = total
        batchStartMs = SystemClock.elapsedRealtime()
        binding.chipAll.isChecked = true
        binding.progressBar.max = total.coerceAtLeast(1)
        binding.progressBar.progress = 0
        setBusy(true)
        binding.cardBatch.visibility = if (total > 1) View.VISIBLE else View.GONE
        binding.tvStatus.text = "Đang chuẩn bị chấm $total phiếu..."

        gradingJob = scope.launch {
            var cancelled = false
            try {
                for (i in 0 until total) {
                    if (!isActive) {
                        cancelled = true
                        break
                    }
                    val (fname, runner) = taskProvider(i)
                    val dt = (SystemClock.elapsedRealtime() - batchStartMs) / 1000.0
                    binding.tvStatus.text = "Đang chấm [${i + 1}/$total]: $fname  (${"%.1f".format(dt)}s)"

                    val item = withContext(Dispatchers.Default) { runner() }
                    allItems += item
                    Log.i("OMR_ANDROID", "[${i + 1}/$total] ${item.filename} | SBD=${item.record.sbd} | MDT=${item.record.mdt} | PI=${item.record.fc.values.count { it.isNotEmpty() }}/40 | PII=${item.record.tf.values.count { it.isNotEmpty() }}/32 | PIII=${item.record.dg.values.count { it.isNotEmpty() }}/6 | err=${item.record.err} | ${item.elapsedMs}ms")

                    binding.progressBar.progress = allItems.size
                    updateBatchStats()
                    refreshBatchList()
                    if (allItems.size == 1) {
                        activeItemId = item.id
                        renderActiveItem()
                    }
                }
            } catch (_: CancellationException) {
                cancelled = true
            } finally {
                setBusy(false)
                updateBatchStats()
                refreshBatchList()
                if (activeItemId == -1L && allItems.isNotEmpty()) {
                    activeItemId = allItems.first().id
                }
                renderActiveItem()

                val totalSec = (SystemClock.elapsedRealtime() - batchStartMs) / 1000.0
                val okN = allItems.count { !it.isError }
                val errN = allItems.size - okN
                val avgSec = totalSec / allItems.size.coerceAtLeast(1)
                val prefix = if (cancelled) "Đã dừng" else "Hoàn tất"
                binding.tvStatus.text =
                    "$prefix: ${allItems.size}/$batchTotal phiếu (Hợp lệ: $okN, Lỗi: $errN) — ${"%.1f".format(totalSec)}s (${"%.2f".format(avgSec)}s/ảnh)"
            }
        }
    }

    private fun updateBatchStats() {
        val errN = allItems.count { it.isError }
        val warnN = allItems.count { it.hasWarning }
        val okN = allItems.count { it.isCleanOk }
        val sec = (SystemClock.elapsedRealtime() - batchStartMs) / 1000.0
        binding.tvBatchStats.text =
            "Đã chấm: ${allItems.size}/$batchTotal  |  OK: $okN  |  Cảnh báo: $warnN  |  Lỗi: $errN  |  ${"%.1f".format(sec)}s"
    }

    private fun refreshBatchList() {
        binding.cardBatch.visibility = if (batchTotal > 1 || allItems.size > 1) View.VISIBLE else View.GONE
        filteredItems = when (binding.chipGroupFilter.checkedChipId) {
            R.id.chipOk -> allItems.filter { it.isCleanOk }
            R.id.chipWarn -> allItems.filter { it.hasWarning }
            R.id.chipErr -> allItems.filter { it.isError }
            else -> allItems.toList()
        }
        if (filteredItems.none { it.id == activeItemId } && filteredItems.isNotEmpty()) {
            activeItemId = filteredItems.first().id
            renderActiveItem()
        }
        batchAdapter.submit(filteredItems, activeItemId)
        val hasNav = filteredItems.size > 1
        binding.btnPrev.isEnabled = hasNav
        binding.btnNext.isEnabled = hasNav
    }

    private fun stepItem(delta: Int) {
        if (filteredItems.isEmpty()) return
        val idx = filteredItems.indexOfFirst { it.id == activeItemId }.coerceAtLeast(0)
        val nxt = (idx + delta).coerceIn(0, filteredItems.lastIndex)
        if (nxt != idx) {
            activeItemId = filteredItems[nxt].id
            batchAdapter.submit(filteredItems, activeItemId)
            binding.rvBatch.smoothScrollToPosition(nxt)
            renderActiveItem()
        }
    }

    private fun getActiveItem(): GradedSheetItem? =
        allItems.firstOrNull { it.id == activeItemId } ?: filteredItems.firstOrNull()

    private fun renderActiveItem() {
        val item = getActiveItem()
        val has = item != null
        binding.cardSummary.visibility = if (has) View.VISIBLE else View.GONE
        binding.cardDetails.visibility = if (has) View.VISIBLE else View.GONE
        binding.cardExport.visibility = if (has) View.VISIBLE else View.GONE
        binding.tvEmptyPreview.visibility = if (has) View.GONE else View.VISIBLE
        if (item == null) {
            binding.ivPreview.setImageBitmap(null)
            return
        }

        val rec = item.record
        val p1 = rec.fc.values.count { it.isNotEmpty() }
        val p2 = rec.tf.values.count { it.isNotEmpty() }
        val p3 = rec.dg.values.count { it.isNotEmpty() }
        val posIdx = allItems.indexOfFirst { it.id == item.id } + 1

        binding.tvSummaryHeader.text =
            "[$posIdx/${allItems.size}] ${item.filename}\n" +
                "SBD: ${rec.sbd.ifEmpty { "Trống" }}  |  Mã đề: ${rec.mdt.ifEmpty { "Trống" }}  |  P.I: $p1/40  P.II: $p2/32  P.III: $p3/6"

        binding.tvDiag.text =
            "Mẫu: ${item.templateVariant} | SIFT: ${item.siftInliers} điểm | " +
                "Xoay: ${"%.1f".format(item.rotationDeg)}° | Ngưỡng: ${"%.1f".format(item.adaptiveThreshold)} | ${item.elapsedMs} ms"

        val alertLines = ArrayList<String>()
        rec.err.forEach { alertLines += "[LỖI] $it" }
        if (rec.warn.isNotBlank()) rec.warn.split(" | ").forEach { alertLines += "[CẢNH BÁO] $it" }

        if (alertLines.isNotEmpty()) {
            val bgRes = if (item.isError) R.color.status_err_bg else R.color.status_warn_bg
            val fgRes = if (item.isError) R.color.status_err_fg else R.color.status_warn_fg
            binding.tvAlerts.setBackgroundColor(ContextCompat.getColor(this, bgRes))
            binding.tvAlerts.setTextColor(ContextCompat.getColor(this, fgRes))
            binding.tvAlerts.text = alertLines.joinToString("\n")
        } else {
            binding.tvAlerts.setBackgroundColor(ContextCompat.getColor(this, R.color.status_ok_bg))
            binding.tvAlerts.setTextColor(ContextCompat.getColor(this, R.color.status_ok_fg))
            binding.tvAlerts.text = "Không phát hiện lỗi hay cảnh báo nào."
        }

        renderActiveTabText()
        renderPreviewBitmap()
    }

    private fun renderPreviewBitmap() {
        val item = getActiveItem() ?: return
        scope.launch {
            val bmp: Bitmap? = withContext(Dispatchers.Default) {
                if (showGraded) {
                    val bytes = item.gradedJpgBytes ?: return@withContext null
                    BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                } else {
                    try {
                        val bgr = when {
                            item.sourceUri != null && item.sourceUri.scheme == "content" ->
                                Preprocessing.loadBgrFromUri(this@MainActivity, item.sourceUri)
                            File(item.sourcePath).exists() ->
                                Preprocessing.loadBgrFromFile(File(item.sourcePath))
                            else -> return@withContext null
                        }
                        val rgba = org.opencv.core.Mat()
                        Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA)
                        val out = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
                        Utils.matToBitmap(rgba, out)
                        bgr.release(); rgba.release()
                        out
                    } catch (_: Exception) {
                        null
                    }
                }
            }
            binding.ivPreview.setImageBitmap(bmp)
        }
    }

    private fun renderActiveTabText() {
        val item = getActiveItem() ?: return
        val rec = item.record
        val text = when (activeTabIdx) {
            0 -> buildString {
                for (row in 0 until 10) {
                    val cells = (0 until 4).map { col ->
                        val q = col * 10 + row + 1
                        val ans = rec.fc[q.toString()].orEmpty()
                            .filter { it in 0..3 }
                            .joinToString("/") { OmrConstants.FC_LABELS[it] }
                            .ifEmpty { "-" }
                        String.format("C%02d:%-5s", q, ans)
                    }
                    append(cells.joinToString(" | ")).append("\n")
                }
            }.trimEnd()
            1 -> buildString {
                for (q in 1..8) {
                    val subs = (0 until 4).map { s ->
                        val ik = ((q - 1) * 4 + s + 1).toString()
                        val ans = rec.tf[ik].orEmpty()
                            .filter { it in 0..1 }
                            .joinToString("/") { OmrConstants.TF_LABELS[it] }
                            .ifEmpty { "-" }
                        "${OmrConstants.TF_SUB_LABELS[s]}) $ans"
                    }
                    append("Câu $q:  ${subs.joinToString("   ")}\n")
                }
            }.trimEnd()
            2 -> buildString {
                for (q in 1..6) {
                    val qk = q.toString()
                    val v = rec.dg[qk].orEmpty().ifEmpty { "(Chưa tô)" }
                    val note = item.dgNotes[qk].orEmpty()
                    val warnStr = if (note.isNotEmpty()) "   [! $note]" else ""
                    append(String.format("Câu %d:  %-10s%s\n", q, v, warnStr))
                }
            }.trimEnd()
            else -> "// Đang xem phiếu hiện tại (Xuất/Chia sẻ JSON sẽ bao gồm tất cả ${allItems.size} phiếu)\n" +
                OmrPipeline.recordToJsonObject(rec).toString(2)
        }
        binding.tvTabContent.text = text
    }

    /** Lưu ảnh đang xem trực tiếp vào Thư viện ảnh (Pictures/OMR_THPT_2025). */
    private fun saveActiveImageToGallery() {
        val item = getActiveItem() ?: return
        val bytes = item.gradedJpgBytes ?: return
        scope.launch {
            val savedName = withContext(Dispatchers.IO) {
                val base = File(item.filename).nameWithoutExtension
                val name = "graded_${base}_${System.currentTimeMillis() % 10000}.jpg"
                saveBytesToMediaStore(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, name, "image/jpeg", Environment.DIRECTORY_PICTURES + "/OMR_THPT_2025", bytes)
                name
            }
            Toast.makeText(this@MainActivity, "Đã lưu vào Pictures/OMR_THPT_2025/$savedName", Toast.LENGTH_LONG).show()
        }
    }

    /** Lưu trọn bộ kết quả hàng loạt (JSON, CSV, TXT và tất cả ảnh đã chấm) vào Downloads/OMR_THPT_2025/<batch>/. */
    private fun exportBatchAllToDownloads() {
        if (allItems.isEmpty()) return
        scope.launch {
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val relFolder = "${Environment.DIRECTORY_DOWNLOADS}/OMR_THPT_2025/Batch_$stamp"
            val savedImgs = withContext(Dispatchers.IO) {
                var imgCount = 0
                val exportRecs = allItems.map { item ->
                    val base = File(item.filename).nameWithoutExtension
                    val imgName = "graded_${base}.jpg"
                    val outRef = if (item.gradedJpgBytes != null) {
                        saveBytesToMediaStore(
                            MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                            imgName, "image/jpeg", "$relFolder/graded_images", item.gradedJpgBytes
                        )
                        imgCount++
                        "graded_images/$imgName"
                    } else ""
                    item.record.copy(out = outRef)
                }
                saveBytesToMediaStore(
                    MediaStore.Downloads.EXTERNAL_CONTENT_URI, "output.json", "application/json",
                    relFolder, OmrPipeline.recordsToJsonString(exportRecs).toByteArray(Charsets.UTF_8)
                )
                saveBytesToMediaStore(
                    MediaStore.Downloads.EXTERNAL_CONTENT_URI, "results.csv", "text/csv",
                    relFolder, OmrPipeline.recordsToCsvString(exportRecs).toByteArray(Charsets.UTF_8)
                )
                saveBytesToMediaStore(
                    MediaStore.Downloads.EXTERNAL_CONTENT_URI, "report.txt", "text/plain",
                    relFolder, OmrPipeline.recordsToTxtString(exportRecs).toByteArray(Charsets.UTF_8)
                )
                imgCount
            }
            Toast.makeText(
                this@MainActivity,
                "Đã lưu trọn bộ ${allItems.size} phiếu ($savedImgs ảnh + JSON/CSV/TXT) vào:\n$relFolder",
                Toast.LENGTH_LONG
            ).show()
        }
    }

    private fun saveBytesToMediaStore(
        collection: Uri,
        fileName: String,
        mimeType: String,
        relativePath: String,
        bytes: ByteArray
    ) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
                put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
                put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
            }
            val uri = contentResolver.insert(collection, values)
                ?: throw IllegalStateException("Không tạo được tệp $fileName")
            contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
        } else {
            val dir = File(getExternalFilesDir(null), relativePath)
            dir.mkdirs()
            File(dir, fileName).writeBytes(bytes)
        }
    }

    private fun shareExportFile(fileName: String, mimeType: String, content: String) {
        if (allItems.isEmpty()) return
        val outFile = File(cacheDir, fileName)
        outFile.writeText(content, Charsets.UTF_8)
        val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", outFile)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mimeType
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "Kết quả chấm phiếu THPT 2025 ($fileName)")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, "Chia sẻ $fileName"))
    }
}
