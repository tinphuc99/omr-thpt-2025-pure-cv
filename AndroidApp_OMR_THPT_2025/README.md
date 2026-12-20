# HỆ THỐNG CHẤM PHIẾU TRẮC NGHIỆM THPT — ANDROID APP (100% OFFLINE)

Ứng dụng Android viết thuần **Kotlin + OpenCV 4.10.0 + CameraX**, chạy **100% offline ngay trên điện thoại** (không cần máy tính, không cần máy chủ, không cần Internet, không dùng mô hình AI nặng).

Toàn bộ thuật toán được chuyển mã 1-1 từ nhánh thuần xử lý ảnh chỉ dùng SIFT (`DuAn_PureCV_ChiDung_SIFT`):
- Căn chỉnh toàn trang bằng **SIFT 2 lượt + 10 mốc cạnh Sobel khung bảng** (không phụ thuộc 4 góc giấy hay 58 vạch định vị cạnh phải).
- Theo dõi từng pixel bị cắt mép bằng mặt nạ **`valid_mask`**.
- Tự kiểm chứng cấu trúc 3 phần THPT 2025 (`verify2025Structure`) để từ chối phiếu 120 câu/mẫu cũ mà không từ chối oan phiếu cắt mép.
- Vi căn chỉnh độ dịch từng vùng theo bản đồ cạnh Sobel + khử nền theo cột và khử lệch hàng ngang 24 cột Phần III.
- Chấm toàn bộ **572 ô tròn** (6 cột SBD, 3 cột Mã đề, 40 câu Phần I, 32 ý Phần II, 6 câu Phần III) với ngưỡng thích ứng và chống nhầm chữ số in sẵn (`0, 4, 6, 8, 9`).

---

## 1. Tính năng chính trên điện thoại

1. **Chụp phiếu trực tiếp (CameraX):**
   - Khung căn chuẩn tỉ lệ A4 kèm hướng dẫn căn lề và 4 góc xanh.
   - Nút bật/tắt đèn Flash ngay trong màn hình chụp.
   - Tự xử lý góc xoay ảnh EXIF sau khi chụp và chấm ngay lập tức.
2. **Chấm 1 ảnh hoặc Chấm hàng loạt (Batch):**
   - Chọn 1 hoặc nhiều ảnh phiếu từ Thư viện/Tệp của điện thoại.
   - Thanh tiến độ trực tiếp, nút **Dừng** giữa chừng, thống kê **Tổng / OK / Cảnh báo / Lỗi / Thời gian**.
   - Bộ lọc nhanh bằng Chip: **Tất cả / Hợp lệ (OK) / Cảnh báo / Bị lỗi** và nút chuyển nhanh `◀` / `▶`.
3. **Xem ảnh đã chấm phóng to (Pinch-to-Zoom & Double-Tap):**
   - Chuyển đổi tức thì giữa **Ảnh đã chấm** và **Ảnh gốc**.
   - Hiển thị **6 ô Số báo danh** và **3 ô Mã đề thi** phía trên tiêu đề — **không che chữ viết tay thí sinh**.
   - Hiển thị kết quả **Phần III** bên phải chữ `Câu 1..6` — **không che ô chữ viết tay thí sinh**.
   - Đánh dấu trực quan 4 màu: Xanh lá (Hợp lệ), Cam (Tô nhiều ô), Vàng `?` (Tô mờ), `X` đỏ (Ô bị cắt mép).
4. **Chi tiết 4 Tab:** `Phần I` (4 cột 40 câu), `Phần II` (8 câu a-d), `Phần III` (kèm ghi chú kiểm tra dấu âm / tô nhiều ô), và `JSON` chuẩn `output.json`.
5. **Xuất & Chia sẻ trọn bộ:**
   - **Lưu trọn bộ:** lưu vào thư mục `Downloads/OMR_THPT_2025/Batch_<thời_gian>/` gồm `output.json`, `results.csv` (UTF-8 BOM mở thẳng Excel không lỗi tiếng Việt), `report.txt`, và toàn bộ ảnh `graded_images/graded_*.jpg`.
   - **Lưu ảnh vào Thư viện:** lưu ảnh đã chấm vào `Pictures/OMR_THPT_2025/`.
   - **Chia sẻ nhanh** file `JSON`, `CSV`, `TXT` qua Zalo, Gmail, Drive... bằng Android Share Sheet.

---

## 2. Cấu trúc mã nguồn

```text
AndroidApp_OMR_THPT_2025/
├── OMR_THPT_2025_Android.apk                 # File APK đã biên dịch sẵn (43.4 MB)
├── app/src/main/
│   ├── assets/                               # Mẫu phiếu 2025 & tọa độ 572 ô
│   │   ├── geometry_2025.json
│   │   ├── canonical_template_half.png
│   │   ├── geometry_square_2025.json
│   │   └── square_template_half.png
│   ├── java/com/omr/thpt2025/
│   │   ├── omr/
│   │   │   ├── OmrModels.kt                  # Mô hình dữ liệu phiếu & kết quả
│   │   │   ├── Template2025.kt               # Nạp tọa độ & đệm SIFT mẫu chuẩn
│   │   │   ├── Preprocessing.kt              # EXIF, chuẩn hóa sáng, tách kênh phiếu hồng, Sobel
│   │   │   ├── Alignment.kt                  # SIFT 2 lượt, 10 mốc bảng, valid_mask, kiểm chứng 2025
│   │   │   ├── Extractor.kt                  # Chấm 572 ô, khử nền + khử lệch hàng ngang, ngưỡng động
│   │   │   ├── Visualizer.kt                 # Vẽ 4 màu, SBD/MDT & Phần III không che chữ viết tay
│   │   │   └── OmrPipeline.kt                # Pipeline khép kín + xuất JSON / CSV / TXT
│   │   ├── ui/
│   │   │   ├── CameraActivity.kt             # Chụp CameraX + đèn Flash
│   │   │   ├── SheetGuideOverlayView.kt      # Khung căn A4 trên màn hình chụp
│   │   │   ├── ZoomableImageView.kt          # Phóng to 2 ngón tay & chạm đúp
│   │   │   └── BatchSheetAdapter.kt          # Thẻ kết quả danh sách chấm hàng loạt
│   │   └── MainActivity.kt                   # Màn hình chính + luồng chấm hàng loạt + xuất file
│   └── res/layout/                           # Giao diện Material 3 hỗ trợ Android 15 Edge-to-Edge
└── README.md
```

---

## 3. Kết quả kiểm thử thực tế trên thiết bị thật

- **Thiết bị kiểm thử:** Samsung Galaxy Z Flip3 (`SM-F7110`, Android 15, `arm64-v8a`)
- **Tốc độ xử lý offline trên CPU điện thoại:** trung bình **0,72 giây/ảnh** (4,34 giây cho cả 6 phiếu thực tế `PhieuQG`).

| Tệp ảnh kiểm thử | SBD đọc được | Mã đề | Phần I | Phần II | Phần III | Thời gian | Trạng thái / Ghi chú |
|---|---:|---:|---:|---:|---:|---:|---|
| `PhieuQG.0008.jpg` | `000001` | `001` | 40/40 | 29/32 | 6/6 | 1,08s | Đúng 100%, bắt đúng 1 cảnh báo tô nhiều ô (Phần III Câu 1 cột 2: `,`/`2`) |
| `PhieuQG.0050.jpg` | — | — | 0/40 | 0/32 | 0/6 | 0,64s | Từ chối đúng phiếu mẫu cũ 120 câu (`gap_dark=0.12, ncc_p2=0.20, ncc_p3=0.16`) |
| `PhieuQG.0052.jpg` | `000123` | `101` | 25/40 | 16/32 | 0/6 | 0,62s | Hợp lệ (OK), 0 cảnh báo giả |
| `PhieuQG.0100.jpg` | `250206` | `002` | 18/40 | 16/32 | 4/6 | 0,98s | Đúng 100%, bắt đúng cảnh báo dấu âm Phần III Câu 3 (`-/0`), 0 cảnh báo giả Phần III |
| `PhieuQG.0110.jpg` | `012345` | `123` | 40/40 | 16/32 | 6/6 | 0,49s | Hợp lệ (OK), 0 cảnh báo giả |
| `PhieuQG.0143.jpg` | `224` | `004` | 12/40 | 16/32 | 4/6 | 0,53s | Đúng 100%, cảnh báo SBD chưa tô đủ 6 chữ số |

---

## 4. Hướng dẫn cài đặt & biên dịch lại

### Cài nhanh file APK có sẵn qua ADB
```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" install -r "OMR_THPT_2025_Android.apk"
```
Hoặc chép trực tiếp file `OMR_THPT_2025_Android.apk` vào điện thoại Android (Android 8.0+ / API 26+) và bấm cài đặt.

### Biên dịch lại từ mã nguồn bằng Android Studio / Gradle
- Mở thư mục `AndroidApp_OMR_THPT_2025` bằng **Android Studio** và bấm **Run** (hoặc **Build → Build APK(s)**).
- Hoặc chạy dòng lệnh PowerShell:
```powershell
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio1\jbr"
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
gradle assembleDebug --no-daemon
```
File APK xuất ra tại `app\build\outputs\apk\debug\app-debug.apk`.
