# HỆ THỐNG CHẤM PHIẾU TRẮC NGHIỆM THPT 2025 — THUẦN XỬ LÝ ẢNH (PURE CV)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x%20Pure%20CV-5C3EE8?logo=opencv&logoColor=white)
![Android](https://img.shields.io/badge/Android-Kotlin%20%2B%20OpenCV%20Offline-3DDC84?logo=android&logoColor=white)
![No Training](https://img.shields.io/badge/Deep%20Learning-0%25%20Kh%C3%B4ng%20Train-0F766E)
![License](https://img.shields.io/badge/License-MIT-green)

Hệ thống tự động **nhận diện, căn chỉnh, tiền xử lý, trích xuất đáp án và cảnh báo lỗi** cho **Phiếu trả lời trắc nghiệm kỳ thi THPT Quốc gia 2025** hoàn toàn bằng các thuật toán **Xử lý ảnh cổ điển & Toán học (Pure Computer Vision — OpenCV, NumPy, SciPy)**.

**Không cần huấn luyện mô hình AI**, không cần tập dữ liệu gán nhãn, không cần GPU và chạy **100% offline** trên cả **Máy tính Windows (Python Tkinter/CLI)**, **Google Colab** và **Điện thoại Android (Kotlin + OpenCV 4.10.0)**.

---

## Mục lục

- [1. Tính năng nổi bật](#1-tính-năng-nổi-bật)
- [2. Ảnh kết quả chấm thực tế](#2-ảnh-kết-quả-chấm-thực-tế)
- [3. Kiến trúc & Nguyên lý xử lý](#3-kiến-trúc--nguyên-lý-xử-lý)
- [4. Cơ chế tự xử lý khi phiếu bị lỗi / mất góc / mất vạch định vị](#4-cơ-chế-tự-xử-lý-khi-phiếu-bị-lỗi--mất-góc--mất-vạch-định-vị)
- [5. Cấu trúc thư mục](#5-cấu-trúc-thư-mục)
- [6. Hướng dẫn cài đặt & sử dụng](#6-hướng-dẫn-cài-đặt--sử-dụng)
  - [6.1. Ứng dụng Desktop Windows (Tkinter GUI)](#61-ứng-dụng-desktop-windows-tkinter-gui)
  - [6.2. Công cụ dòng lệnh (CLI) & Kiểm thử](#62-công-cụ-dòng-lệnh-cli--kiểm-thử)
  - [6.3. Google Colab Notebook](#63-google-colab-notebook)
  - [6.4. Ứng dụng Android 100% Offline](#64-ứng-dụng-android-100-offline)
- [7. Định dạng dữ liệu đầu ra (`output.json`, CSV, TXT)](#7-định-dạng-dữ-liệu-đầu-ra-outputjson-csv-txt)
- [8. Kết quả kiểm thử thực nghiệm](#8-kết-quả-kiểm-thử-thực-nghiệm)
- [9. Tải bản phát hành (Releases)](#9-tải-bản-phát-hành-releases)

---

## 1. Tính năng nổi bật

- **Căn chỉnh bền vững 360° & phối cảnh 3D:**
  - Định vị phiếu bằng **SIFT 2 lượt + FLANN + RANSAC Homography**, tinh chỉnh bằng **58 vạch định vị đen** (fiducial timing marks) hoặc tự động nhận diện biến thể **31 ô vuông góc** (`square_marker_2025`), kết hợp **nắn cong 2D Thin-Plate Spline (TPS)** và **vi căn chỉnh bản đồ cạnh Sobel**.
  - Xử lý tốt phiếu xoay 90°/180°/270°, chụp nghiêng điện thoại, giấy cong/nhăn, cắt mất góc, thiếu sáng/bóng đổ, phiếu in màu hồng hoặc scan đen trắng.
- **Tiền xử lý ảnh đa tầng:**
  - **Chuẩn hóa chiếu sáng (Illumination Normalization)** bằng phép đóng hình thái học (`MORPH_CLOSE` + `cv2.divide`) khử bóng đổ.
  - **Tự động tách kênh phiếu hồng (Pink Form Dropout)** trong không gian HSV bằng kênh Đỏ để làm biến mất khung in màu hồng/đỏ.
  - **CLAHE** cân bằng tương phản cục bộ & lọc nhiễu `medianBlur + GaussianBlur`.
- **Trích xuất chính xác toàn bộ 572 ô đáp án theo chuẩn THPT 2025:**
  - **Số báo danh (`sbd`)**: 6 cột × 10 số (`0–9`), có chuẩn hóa từng hàng chữ số in sẵn và bộ lọc lõi `p20_dark` chống báo giả chữ số `0, 4, 6, 8, 9`.
  - **Mã đề thi (`mdt`)**: 3 cột × 10 số (`0–9`).
  - **Phần I (`fc`)**: 40 câu trắc nghiệm nhiều lựa chọn (`A, B, C, D` → `[0..3]`).
  - **Phần II (`tf`)**: 8 câu × 4 ý `a, b, c, d` Đúng/Sai (`32` ý → `[0]` hoặc `[1]`).
  - **Phần III (`dg`)**: 6 câu trả lời ngắn (dấu `-`, dấu `,` và chữ số `0–9`), có ghi chú riêng khi phát hiện tô nhiều ô hoặc nghi ngờ dấu âm.
- **Trực quan hóa 4 màu không che chữ viết tay thí sinh:**
  - **Xanh lá**: Ô tô hợp lệ · **Cam**: Tô nhiều ô · **Vàng `?`**: Tô mờ/tẩy chưa sạch · **`X` đỏ**: Ô bị cắt mép.
  - Hiển thị **6 ô Số báo danh** và **3 ô Mã đề** phía trên tiêu đề; hiển thị **kết quả Phần III** bên phải chữ `Câu 1..6` — hoàn toàn không che chữ viết tay của thí sinh.
- **Chấm hàng loạt (Batch Grading) & Xuất đầy đủ:**
  - Giao diện Desktop Tkinter (`app.py`) và ứng dụng Android hỗ trợ chấm hàng loạt nhiều phiếu, thanh tiến độ trực tiếp, nút **Dừng**, bộ lọc nhanh (**Tất cả / Hợp lệ / Cảnh báo / Bị lỗi**), phóng to soi ô, và xuất trọn bộ `output.json`, `results.csv` (UTF-8 BOM cho Excel), `report.txt` cùng thư mục `graded_images/`.

---

## 2. Ảnh kết quả chấm thực tế

| Phiếu viết tay `PhieuQG.0100.jpg` (SBD `250206`, MĐ `002`) | Phiếu scan `PhieuQG.0008.jpg` (SBD `000001`, MĐ `001`) |
| :---: | :---: |
| ![Kết quả chấm PhieuQG.0100](docs/images/demo_graded_0100.jpg) | ![Kết quả chấm PhieuQG.0008](docs/images/demo_graded_0008.jpg) |
| *SBD/Mã đề & Phần III hiển thị gọn gàng không che chữ viết tay; bắt đúng cảnh báo dấu âm Câu 3 (`KT dau am:0,8`).* | *Nhận đủ 40/40 P.I, 29/32 P.II, 6/6 P.III; bắt chính xác lỗi tô 2 ô `,` và `2` tại Phần III Câu 1 cột 2.* |

---

## 3. Kiến trúc & Nguyên lý xử lý

```mermaid
flowchart LR
    A["Ảnh phiếu đầu vào<br/>(Scan / Điện thoại)"] --> B["1. Tiền xử lý<br/>Đo độ nét, khử bóng đổ,<br/>CLAHE, tách kênh hồng"]
    B --> C["2. Căn chỉnh SIFT<br/>2 lượt + FLANN + RANSAC<br/>Homography + valid_mask"]
    C --> D["3. Tinh chỉnh hình học<br/>58 vạch định vị / 31 ô vuông<br/>+ TPS + Sobel Micro-Offset"]
    D --> E{"Kiểm chứng cấu trúc<br/>THPT 2025"}
    E -- "Sai mẫu / 120 câu" --> F["Từ chối & báo lỗi rõ ràng"]
    E -- "Hợp lệ" --> G["4. Chấm 572 ô thích ứng<br/>Đo lõi đĩa tròn, khử nền,<br/>ngưỡng động theo phiếu"]
    G --> H["5. Xuất kết quả<br/>Ảnh đánh dấu 4 màu,<br/>JSON / CSV / TXT"]
```

---

## 4. Cơ chế tự xử lý khi phiếu bị lỗi / mất góc / mất vạch định vị

1. **Mất góc / bị cắt mép một phần (`valid_mask`):**
   - Không phụ thuộc tìm 4 góc giấy (Canny) — SIFT lấy đặc trưng rải đều toàn trang (chỉ cần `≥ 20` inliers).
   - Chiếu song song mặt nạ nhị phân `valid_mask` để phân biệt pixel thật (`255`) và vùng bị cắt (`0`); bất kỳ ô tròn nào còn `< 80%` diện tích hợp lệ sẽ bị đánh dấu `X` đỏ (`cropped`) và loại khỏi phép tính ngưỡng để không làm sai câu khác.
2. **Mất vạch định vị cạnh phải (4 cấp dự phòng tự động):**
   - Còn `≥ 16/58` vạch: tinh chỉnh Homography + nắn cong TPS + bù dòng cục bộ.
   - `< 16/58` vạch: tự kiểm tra biến thể **31 ô vuông góc** (`square_marker_2025`).
   - Nếu vẫn thiếu vạch do cắt mất mép phải: tự chuyển sang **vi căn chỉnh bản đồ cạnh Sobel từng vùng** (`±26 px`).
3. **Ảnh mờ / thiếu sáng / bóng đổ mạnh:**
   - Khi SIFT Lượt 1 có `< 45` điểm khớp, tự bật **Lượt 2 tăng cường** (khử bóng đổ + Unsharp Mask + CLAHE `3.5` + SIFT `5000` điểm) kèm thác dự phòng `RANSAC → USAC_MAGSAC → Affine2D`.
4. **Nắn cong TPS an toàn có tự hoàn tác (Rollback):**
   - Lọc mốc ngoại lai bằng cây không gian `cKDTree` (`< 8.5 px`) và tự hoàn tác về ảnh trước TPS nếu số vạch khớp sau nắn bị giảm quá 2 vạch.

---

## 5. Cấu trúc thư mục

```text
DuAn_Khong_Model_CV_Thuan/
├── app.py                                    # Ứng dụng Desktop Windows (Tkinter GUI, chấm đơn lẻ & hàng loạt)
├── cli.py                                    # Công cụ dòng lệnh (grade đơn lẻ, batch, eval benchmark)
├── run.bat                                   # Chạy nhanh ứng dụng trên Windows
├── requirements.txt                          # Thư viện Python (opencv-python, numpy, scipy, Pillow)
├── OMR_THPT_2025_Colab.ipynb                 # Notebook chạy chấm phiếu trên Google Colab
├── Demo_Co_Che_Xu_Ly_Anh_PureCV_Colab.ipynb  # Notebook minh họa từng bước cơ chế xử lý ảnh
├── omr/
│   ├── template.py                           # Định nghĩa hình học chuẩn (572 ô, 58 vạch / 31 ô vuông)
│   ├── preprocessing.py                      # Đánh giá chất lượng, khử bóng đổ, tách kênh phiếu hồng, CLAHE
│   ├── alignment.py                          # SIFT 2 lượt, vạch định vị, TPS, Sobel micro-offset, kiểm chứng 2025
│   ├── extractor.py                          # Chấm 572 ô thích ứng, khử nhiễu chữ số in sẵn, xử lý tô lỗi
│   ├── visualizer.py                         # Vẽ đánh dấu 4 màu, SBD/MDT & Phần III không che chữ viết tay
│   ├── pipeline.py                           # Pipeline tổng thể & bộ xuất JSON / CSV / TXT
│   ├── evaluator.py                          # Kiểm thử tự động toàn bộ tập dữ liệu & 10 điều kiện biến dạng
│   └── assets/                               # Phiếu mẫu trắng & tệp tọa độ JSON
├── tests/
│   └── test_omr_unit.py                      # Bộ 8 kịch bản kiểm thử đơn vị & tích hợp tự động
├── AndroidApp_OMR_THPT_2025/                 # Mã nguồn ứng dụng Android thuần (Kotlin + OpenCV + CameraX)
├── Mẫu phiếu 2025-20261201T121854Z-1-001/    # Bộ phiếu mẫu chuẩn THPT 2025
├── PhieuQG-20261201T122202Z-1-001/           # Tập kiểm thử 155 phiếu thực tế
├── outputs/benchmark/                        # Báo cáo thực nghiệm JSON & CSV
└── docs/images/                              # Ảnh minh họa kết quả chấm thực tế
```

---

## 6. Hướng dẫn cài đặt & sử dụng

### 6.1. Ứng dụng Desktop Windows (Tkinter GUI)

```powershell
git clone https://github.com/tinphuc99/omr-thpt-2025-pure-cv.git
cd omr-thpt-2025-pure-cv
pip install -r requirements.txt
python app.py
```

*(Hoặc nhấp đúp tệp `run.bat` sau khi cài thư viện).*

### 6.2. Công cụ dòng lệnh (CLI) & Kiểm thử

```powershell
# Chấm 1 phiếu đơn lẻ
python cli.py grade "PhieuQG-20261201T122202Z-1-001/PhieuQG/PhieuQG.0143.jpg" --out-dir outputs/single

# Chấm hàng loạt cả thư mục
python cli.py batch "PhieuQG-20261201T122202Z-1-001/PhieuQG" --out-dir outputs/batch_out

# Chạy 8 bài kiểm thử đơn vị & tích hợp tự động
python tests/test_omr_unit.py

# Chạy lại toàn bộ benchmark tập PhieuQG + 10 điều kiện biến dạng ảnh
python cli.py eval --dataset "PhieuQG-20261201T122202Z-1-001/PhieuQG" --out-dir outputs/benchmark
```

### 6.3. Google Colab Notebook
- Mở [OMR_THPT_2025_Colab.ipynb](OMR_THPT_2025_Colab.ipynb) để tải ảnh phiếu lên và chấm trực tiếp trên trình duyệt.
- Mở [Demo_Co_Che_Xu_Ly_Anh_PureCV_Colab.ipynb](Demo_Co_Che_Xu_Ly_Anh_PureCV_Colab.ipynb) để xem hình ảnh trực quan từng giai đoạn (SIFT, `valid_mask`, TPS, khử bóng đổ, ngưỡng động).

### 6.4. Ứng dụng Android 100% Offline
- Mã nguồn đầy đủ nằm trong thư mục [AndroidApp_OMR_THPT_2025](AndroidApp_OMR_THPT_2025/README.md) (Kotlin + OpenCV 4.10.0 + CameraX + Material 3).
- Tải trực tiếp file cài đặt **`OMR_THPT_2025_Android.apk`** tại mục **[Releases](https://github.com/tinphuc99/omr-thpt-2025-pure-cv/releases)** và cài lên điện thoại Android 8.0+ (không cần máy tính hay mạng Internet).

---

## 7. Định dạng dữ liệu đầu ra (`output.json`, CSV, TXT)

```json
[
  {
    "org": "PhieuQG.0100.jpg",
    "out": "graded_PhieuQG.0100.jpg",
    "warn": "Phát hiện tô nhiều ô (1 vị trí): Phần III Câu 3 cột 1 (tô nhiều ô: -/0 — Cần kiểm tra dấu âm)",
    "err": [],
    "res": {
      "fc": { "1": [0], "2": [1], "3": [0], "...": "..." },
      "tf": { "1": [0], "2": [1], "...": "..." },
      "dg": { "1": "8100", "2": "1,5", "3": "0,8", "4": "", "5": "2000", "6": "" }
    },
    "sbd": "250206",
    "mdt": "002"
  }
]
```

Quy ước chỉ số: Phần I `0=A, 1=B, 2=C, 3=D` · Phần II `0=Đúng, 1=Sai` (câu `1..8` × `a..d` đánh số `1..32`) · Phần III chuỗi đáp án nguyên bản có dấu `-` và `,`.

---

## 8. Kết quả kiểm thử thực nghiệm

### 8.1. Kiểm thử toàn bộ tập thực tế `PhieuQG` (154 ảnh)
- **Phiếu THPT 2025 hợp lệ:** căn chỉnh & trích xuất thành công **145 / 145 (100.0%)**.
- **Ảnh sai mẫu (phiếu 120 câu cũ, ảnh lỗi/trắng):** từ chối chính xác **9 / 9 (100.0%)**, không chấm nhầm bất kỳ phiếu sai mẫu nào.
- **Tốc độ xử lý CPU:** trung bình **1.20 giây/ảnh** trên PC (và **0.72 giây/ảnh** trên điện thoại Samsung `SM-F7110` ARM64).

### 8.2. Độ bền trên 10 điều kiện biến dạng ảnh tổng hợp (`outputs/benchmark/benchmark_summary.json`)

| Điều kiện biến dạng ảnh | Tỉ lệ căn chỉnh | Phần I | Phần II | Phần III | Tổng thể | SBD | Mã đề |
|---|---:|---:|---:|---:|---:|---:|---:|
| Xoay nghiêng +15° | 100.0% | 99.50% | 100.0% | 100.0% | **99.74%** | 100.0% | 100.0% |
| Xoay ngang 90° | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% |
| Xoay ngược 180° | 100.0% | 99.50% | 99.38% | 100.0% | **99.49%** | 100.0% | 100.0% |
| Phối cảnh nghiêng (3D Tilt) | 100.0% | 99.00% | 100.0% | 100.0% | **99.49%** | 100.0% | 100.0% |
| Cắt mất viền định vị (Crop) | 100.0% | 100.0% | 100.0% | 96.67% | **99.74%** | 100.0% | 100.0% |
| Làm mờ (Gaussian Blur) | 100.0% | 99.00% | 98.75% | 100.0% | **98.97%** | 100.0% | 100.0% |
| Nhiễu & vết bẩn (Noise + Specks) | 100.0% | 99.50% | 100.0% | 100.0% | **99.74%** | 80.0% | 100.0% |
| Ánh sáng không đều / Bóng đổ | 100.0% | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% |
| Bản in mờ / Tương phản thấp | 100.0% | 98.00% | 98.12% | 100.0% | **98.21%** | 100.0% | 80.0% |
| Giấy nhăn nhẹ (Crumple Warp) | 100.0% | 98.50% | 98.75% | 100.0% | **98.72%** | 100.0% | 100.0% |

---

## 9. Tải bản phát hành (Releases)

Truy cập mục **[Releases (v1.0.0)](https://github.com/tinphuc99/omr-thpt-2025-pure-cv/releases)** để tải trực tiếp:
- **`OMR_THPT_2025_Android.apk`** — Bộ cài ứng dụng Android 100% offline (Android 8.0+).
- **`OMR_THPT_2025_PureCV_Desktop_v1.0.0.zip`** — Gói mã nguồn Python Desktop/CLI gọn nhẹ sẵn sàng chạy.
- **`Tai_Lieu_Chi_Tiet_Code_Va_Bao_Cao_OMR_2025.pdf`** — Tài liệu chi tiết giải thích toàn bộ mã nguồn & báo cáo thực nghiệm.
- **`Tai_Lieu_Xu_Ly_Tinh_Huong_Loi_Pure_CV.pdf`** — Tài liệu chuyên sâu các tình huống lỗi (mất góc, mất vạch định vị, mờ/tối, cong giấy, tô lỗi).
