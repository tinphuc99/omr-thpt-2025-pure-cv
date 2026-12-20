"""Đọc/ghi ảnh hỗ trợ đường dẫn Unicode trên Windows, đánh giá chất lượng ảnh và tiền xử lý OMR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class ImageQualityReport:
    width: int
    height: int
    blur_score: float
    mean_brightness: float
    contrast_std: float
    is_blurry: bool
    is_low_contrast: bool
    is_dark: bool
    is_overexposed: bool
    warnings: List[str]


def load_image_unicode(path: str | Path) -> np.ndarray:
    """Đọc ảnh an toàn ngay cả khi đường dẫn chứa ký tự tiếng Việt / Unicode."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không thể giải mã hình ảnh (file hỏng hoặc sai định dạng): {p}")
    return img


def save_image_unicode(path: str | Path, img: np.ndarray, quality: int = 92) -> None:
    """Ghi ảnh an toàn tới đường dẫn chứa ký tự tiếng Việt / Unicode."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = []
    if ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Không thể mã hóa ảnh đầu ra: {p}")
    buf.tofile(str(p))


def assess_image_quality(bgr: np.ndarray) -> ImageQualityReport:
    """Đánh giá độ mờ, độ sáng trung bình và độ tương phản của ảnh phiếu đầu vào."""
    h, w = bgr.shape[:2]
    # Quy chuẩn ảnh về kích thước làm việc (~1200px) để phương sai Laplacian nhất quán theo tỷ lệ
    scale = 1200.0 / max(h, w)
    if scale < 1.0:
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    is_blurry = blur_score < 65.0
    is_low_contrast = contrast_std < 22.0
    is_dark = mean_brightness < 110.0
    is_overexposed = mean_brightness > 247.0

    warnings: List[str] = []
    if is_blurry:
        warnings.append(f"Ảnh bị mờ (độ nét={blur_score:.1f})")
    if is_low_contrast:
        warnings.append(f"Độ tương phản thấp (std={contrast_std:.1f})")
    if is_dark:
        warnings.append(f"Ảnh thiếu sáng (độ sáng TB={mean_brightness:.1f})")
    if is_overexposed:
        warnings.append(f"Ảnh bị lóa/trắng xóa (độ sáng TB={mean_brightness:.1f})")

    return ImageQualityReport(
        width=w,
        height=h,
        blur_score=blur_score,
        mean_brightness=mean_brightness,
        contrast_std=contrast_std,
        is_blurry=is_blurry,
        is_low_contrast=is_low_contrast,
        is_dark=is_dark,
        is_overexposed=is_overexposed,
        warnings=warnings,
    )


def detect_pink_form(warped_bgr: np.ndarray) -> bool:
    """Phát hiện phiếu được in bằng mực đỏ/hồng bằng phân ngưỡng không gian màu HSV."""
    roi = warped_bgr[750:2090, 120:1460]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask_low = cv2.inRange(hsv, (0, 24, 130), (15, 255, 255))
    mask_high = cv2.inRange(hsv, (158, 24, 130), (179, 255, 255))
    pink_mask = cv2.bitwise_or(mask_low, mask_high)
    pink_ratio = cv2.countNonZero(pink_mask) / float(pink_mask.size)
    return pink_ratio > 0.015


def normalize_illumination(gray: np.ndarray, kernel_size: int = 49) -> np.ndarray:
    """Chia loại bỏ nền giấy cục bộ mượt nhằm khử bóng đổ, ánh sáng không đều và ám màu.

    Ước lượng bề mặt nền bằng phép đóng hình thái (MORPH_CLOSE) ở độ phân giải 1/4
    (nhanh hơn ~30 lần với chất lượng tương đương) rồi chia bão hòa bằng cv2.divide.
    """
    h, w = gray.shape[:2]
    ds = 4 if max(h, w) >= 1000 else 2
    sw, sh = max(32, w // ds), max(32, h // ds)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    sk = max(5, (kernel_size // ds) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk, sk))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se)
    bg_small = cv2.GaussianBlur(bg_small, (7, 7), 0)
    bg = cv2.max(cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR), 20)
    return cv2.divide(gray, bg, scale=255.0, dtype=cv2.CV_8U)


def compute_edge_magnitude(gray: np.ndarray) -> np.ndarray:
    """Tính độ lớn gradient cạnh Sobel bằng phép toán vector C++ của OpenCV."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def enhance_contrast(gray: np.ndarray, clip_limit: float = 2.5, grid_size: int = 8) -> np.ndarray:
    """Cân bằng độ tương phản cục bộ bằng thuật toán CLAHE."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    return clahe.apply(gray)


def denoise_sheet(gray: np.ndarray) -> np.ndarray:
    """Khử nhiễu hạt muối tiêu và vân giấy nhưng vẫn bảo toàn nét tô bút chì nhạt."""
    med = cv2.medianBlur(gray, 3)
    return cv2.GaussianBlur(med, (3, 3), 0.6)


def prepare_scoring_image(warped_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Tạo ảnh xám đã khử bóng đổ, lọc nhiễu phục vụ chấm ô và ảnh CLAHE để hiển thị.

    Trả về:
        (scoring_gray, enhanced_gray, is_pink_form)
    """
    is_pink = detect_pink_form(warped_bgr)
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    norm_gray = normalize_illumination(gray, kernel_size=49)

    if is_pink:
        # Kênh Đỏ (Red) tự nhiên làm biến mất đường kẻ và chữ số in đỏ/hồng trong ô SBD/Mã đề,
        # đồng thời giữ đậm nét tô bằng bút chì than, bút bi đen và bút bi xanh.
        red_ch = warped_bgr[:, :, 2]
        norm_red = normalize_illumination(red_ch, kernel_size=49)
        combined = cv2.addWeighted(norm_red, 0.85, norm_gray, 0.15, 0)
    else:
        combined = norm_gray

    scoring_gray = denoise_sheet(combined)
    enhanced_gray = enhance_contrast(norm_gray, clip_limit=2.2, grid_size=8)
    return scoring_gray, enhanced_gray, is_pink
