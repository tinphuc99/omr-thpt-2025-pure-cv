"""Nhận diện phiếu, khử nghiêng, tinh chỉnh 58 vạch định vị, nắn cong TPS và kiểm chứng cấu trúc."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from .preprocessing import compute_edge_magnitude, enhance_contrast, normalize_illumination
from .template import Template2025, get_template

# Các mốc cấu trúc in sẵn tĩnh trên mẫu standard_2025 (cx, cy, half_w, half_h) phục vụ lưới nắn cong 2D TPS
_TPS_LANDMARKS_STD: List[Tuple[int, int, int, int]] = [
    (210, 265, 90, 40),
    (210, 650, 90, 40),
    (200, 760, 80, 35),
    (530, 785, 70, 30),
    (875, 785, 70, 30),
    (1220, 785, 70, 30),
    (200, 1255, 80, 35),
    (525, 1275, 70, 30),
    (865, 1275, 70, 30),
    (1210, 1275, 70, 30),
    (195, 1555, 80, 35),
    (405, 1590, 65, 30),
    (625, 1590, 65, 30),
    (845, 1590, 65, 30),
    (1065, 1590, 65, 30),
    (1285, 1590, 65, 30),
    (145, 2095, 50, 30),
]
_XX_FULL, _YY_FULL = np.meshgrid(np.arange(1600, dtype=np.float32), np.arange(2260, dtype=np.float32))
_GX_C = np.linspace(24.0, 1576.0, 32)
_GY_C = np.linspace(24.0, 2236.0, 44)
_XX_C, _YY_C = np.meshgrid(_GX_C, _GY_C)
_TPS_GRID_PTS = np.column_stack([_XX_C.ravel(), _YY_C.ravel()])


@dataclass
class AlignmentResult:
    success: bool
    warped_bgr: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None  # 255 nếu nằm trong ảnh gốc, 0 nếu bị cắt ngoài khung
    homography: Optional[np.ndarray] = None
    sift_inliers: int = 0
    fiducial_inliers: int = 0
    fiducial_median_err: float = 0.0
    rotation_deg: float = 0.0
    template_variant: str = "standard_2025"  # standard_2025 | square_marker_2025 | unknown
    section_coverage: Dict[str, float] = field(default_factory=dict)
    section_offsets: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    row_y_offsets: Dict[int, float] = field(default_factory=dict)  # Tọa độ y vạch định vị -> độ lệch dy cục bộ
    ncc_p2: float = 0.0
    ncc_p3: float = 0.0
    gap_dark_ratio: float = 0.0
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def _is_valid_homography(
    H: Optional[np.ndarray], src_w: int, src_h: int, canon_w: int, canon_h: int
) -> bool:
    """Kiểm tra ma trận Homography chiếu ngược 4 góc chuẩn về tứ giác lồi, hợp lệ và không suy biến."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    det = np.linalg.det(H[:2, :2])
    if det <= 1e-6:  # Loại bỏ ma trận bị lật gương hoặc suy biến
        return False
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False

    canon_pts = np.array(
        [[80, 120], [canon_w - 80, 120], [canon_w - 80, canon_h - 120], [80, canon_h - 120]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(canon_pts, H_inv).reshape(-1, 2)
    if not np.all(np.isfinite(mapped)):
        return False

    # Kiểm tra tính lồi của tứ giác
    if not cv2.isContourConvex(mapped.astype(np.float32)):
        return False

    # Kiểm tra diện tích hợp lý so với ảnh gốc (vẫn cho phép cắt một phần hoặc viền rộng)
    quad_area = float(cv2.contourArea(mapped.astype(np.float32)))
    img_area = float(src_w * src_h)
    if quad_area < 0.08 * img_area or quad_area > 8.0 * img_area:
        return False

    # Kiểm tra tỷ lệ chiều dài các cạnh (khổ A4 ~ 1 : 1.41, cho phép nghiêng phối cảnh tới 2.2x)
    top_len = np.linalg.norm(mapped[1] - mapped[0])
    bot_len = np.linalg.norm(mapped[2] - mapped[3])
    left_len = np.linalg.norm(mapped[3] - mapped[0])
    right_len = np.linalg.norm(mapped[2] - mapped[1])
    if min(top_len, bot_len, left_len, right_len) < 80:
        return False
    if max(top_len, bot_len) / max(min(top_len, bot_len), 1.0) > 2.2:
        return False
    if max(left_len, right_len) / max(min(left_len, right_len), 1.0) > 2.2:
        return False
    aspect = ((left_len + right_len) * 0.5) / max((top_len + bot_len) * 0.5, 1.0)
    if aspect < 0.85 or aspect > 2.15:
        return False
    return True


def _estimate_rotation_deg(H: np.ndarray) -> float:
    """Ước lượng góc xoay của phiếu (độ, trong [-180, 180]) từ ma trận Homography H (ảnh gốc -> chuẩn)."""
    # Chiếu vector đơn vị nằm ngang từ ảnh gốc sang khung tọa độ chuẩn
    p0 = np.array([[[0.0, 0.0]], [[100.0, 0.0]]], dtype=np.float32)
    q = cv2.perspectiveTransform(p0, H).reshape(2, 2)
    dx, dy = q[1, 0] - q[0, 0], q[1, 1] - q[0, 1]
    angle = float(np.degrees(np.arctan2(dy, dx)))
    return angle


def _coarse_sift_homography(
    bgr: np.ndarray, tpl: Template2025
) -> Tuple[Optional[np.ndarray], int, Optional[np.ndarray], Optional[np.ndarray]]:
    """Tìm ma trận Homography thô (ảnh gốc -> khung chuẩn 1600x2260) bằng SIFT 2 lượt + RANSAC.

    Trả về (H, số điểm khớp đúng, điểm nguồn inlier, điểm đích inlier) theo tọa độ gốc và chuẩn.
    """
    ih, iw = bgr.shape[:2]
    scale = 1130.0 / float(max(ih, iw))
    sw, sh = max(64, int(round(iw * scale))), max(64, int(round(ih * scale)))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    cv2.setRNGSeed(42)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=48))

    best_H: Optional[np.ndarray] = None
    best_inliers = 0
    best_src: Optional[np.ndarray] = None
    best_dst: Optional[np.ndarray] = None

    # Lượt 1: CLAHE chuẩn + SIFT tiêu chuẩn (nhanh, hiệu quả trên >95% số ảnh)
    # Lượt 2: Khử bóng đổ + làm nét unsharp mask + CLAHE mạnh + SIFT dày (cho ảnh mờ/tối/nhạt)
    norm_gray = normalize_illumination(gray, 31)
    sharp_gray = cv2.addWeighted(norm_gray, 1.55, cv2.GaussianBlur(norm_gray, (0, 0), 2.0), -0.55, 0)
    passes = [
        (enhance_contrast(gray, 2.5, 8), tpl._sift_std, tpl.kp_tpl, tpl.des_tpl, 0.72),
        (
            enhance_contrast(sharp_gray, 3.5, 8),
            tpl._sift_dense,
            tpl.kp_tpl_dense,
            tpl.des_tpl_dense,
            0.76,
        ),
    ]

    for idx, (proc, detector, kp_t, des_t, ratio) in enumerate(passes):
        if idx == 1 and best_inliers >= 45:
            break
        kp, des = detector.detectAndCompute(proc, None)
        if des is None or len(kp) < 18:
            continue
        matches = flann.knnMatch(des, des_t, k=2)
        good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
        if len(good) < 12:
            continue
        pts_src = (np.float32([kp[m.queryIdx].pt for m in good]) / scale).reshape(-1, 1, 2)
        pts_dst = (np.float32([kp_t[m.trainIdx].pt for m in good]) / tpl.sift_scale).reshape(-1, 1, 2)

        cand_H: Optional[np.ndarray] = None
        cand_mask: Optional[np.ndarray] = None
        for method in (cv2.RANSAC, cv2.USAC_MAGSAC):
            cv2.setRNGSeed(42)
            H_try, mask_try = cv2.findHomography(pts_src, pts_dst, method, 10.0, maxIters=3000)
            if mask_try is not None and _is_valid_homography(H_try, iw, ih, tpl.canon_w, tpl.canon_h):
                cand_H, cand_mask = H_try, mask_try
                break
        if cand_H is None:
            cv2.setRNGSeed(42)
            A_try, mask_try = cv2.estimateAffine2D(
                pts_src, pts_dst, method=cv2.RANSAC, ransacReprojThreshold=12.0, maxIters=3000
            )
            if A_try is not None and mask_try is not None:
                H_try = np.vstack([A_try, [0.0, 0.0, 1.0]])
                if _is_valid_homography(H_try, iw, ih, tpl.canon_w, tpl.canon_h):
                    cand_H, cand_mask = H_try, mask_try

        if cand_H is None or cand_mask is None:
            continue
        inl = int(cand_mask.sum())
        if inl > best_inliers:
            best_inliers = inl
            best_H = cand_H
            m_bool = cand_mask.ravel() == 1
            best_src = pts_src.reshape(-1, 2)[m_bool]
            best_dst = pts_dst.reshape(-1, 2)[m_bool]

    return best_H, best_inliers, best_src, best_dst


def _detect_fiducials_on_warped(
    warped_bgr: np.ndarray, valid_mask: np.ndarray, tpl: Template2025
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phát hiện 58 vạch định vị đen xung quanh vị trí chuẩn kỳ vọng.

    Kiểm tra tương phản cục bộ thích ứng để bản scan mờ/tương phản thấp vẫn bắt đủ vạch.
    Trả về (src_pts, dst_pts, indices) theo hệ tọa độ chuẩn.
    """
    # Kênh Đỏ làm biến mất mực in đỏ/hồng nhưng vẫn giữ rõ các vạch định vị màu đen
    r_ch = warped_bgr[:, :, 2]
    norm = normalize_illumination(r_ch, kernel_size=45)

    # Mẫu vạch định vị lý tưởng: thanh đen 30x10 nằm giữa nền trắng 46x24
    bar = np.full((24, 46), 255, dtype=np.uint8)
    bar[7:17, 8:38] = 0

    src_pts: List[List[float]] = []
    dst_pts: List[List[float]] = []
    indices: List[int] = []

    h, w = norm.shape
    for idx, (fx, fy) in enumerate(tpl.all_fiducials):
        x0, y0 = int(round(fx - 46)), int(round(fy - 32))
        x1, y1 = int(round(fx + 46)), int(round(fy + 32))
        if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
            continue
        # Chỉ cần cửa sổ tìm kiếm giao tối thiểu với vùng hợp lệ; kiểm tra kỹ vạch 46x24 tìm được bên trong
        if np.mean(valid_mask[y0:y1, x0:x1] > 128) < 0.35:
            continue
        patch = norm[y0:y1, x0:x1]
        if patch.shape[0] < 26 or patch.shape[1] < 48:
            continue
        res = cv2.matchTemplate(patch, bar, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.48:
            continue
        bx, by = max_loc[0], max_loc[1]
        if np.mean(valid_mask[y0 + by : y0 + by + 24, x0 + bx : x0 + bx + 46] > 128) < 0.85:
            continue
        matched = patch[by : by + 24, bx : bx + 46]
        # Kiểm tra độ tương phản cục bộ: thanh đen ở giữa phải tối hơn rõ rệt so với viền trắng bao quanh
        bar_mean = float(np.mean(matched[8:16, 11:35]))
        border_top = float(np.mean(matched[0:4, :]))
        border_bot = float(np.mean(matched[20:24, :]))
        border_mean = 0.5 * (border_top + border_bot)
        if border_mean - bar_mean < 18.0:
            continue

        # Tinh chỉnh tọa độ tâm dưới điểm ảnh (sub-pixel) bằng mô-men ảnh OpenCV (cv2.moments)
        inv = np.clip(border_mean - matched[4:20, 4:42].astype(np.float32), 0.0, None)
        _, thresh_inv = cv2.threshold(inv, 0.35 * float(inv.max()), 0.0, cv2.THRESH_TOZERO)
        mom = cv2.moments(thresh_inv)
        if mom["m00"] > 1e-3:
            mx = x0 + bx + 4.0 + mom["m10"] / mom["m00"]
            my = y0 + by + 4.0 + mom["m01"] / mom["m00"]
        else:
            mx = x0 + bx + 23.0
            my = y0 + by + 12.0

        src_pts.append([mx, my])
        dst_pts.append([float(fx), float(fy)])
        indices.append(idx)

    return (
        np.array(src_pts, dtype=np.float32),
        np.array(dst_pts, dtype=np.float32),
        np.array(indices, dtype=np.int32),
    )


def _detect_square_markers_on_warped(
    warped_bgr: np.ndarray, valid_mask: np.ndarray, sq_tpl: Template2025
) -> Tuple[np.ndarray, np.ndarray]:
    """Phát hiện 31 ô vuông định vị đen (8 ô lớn + 23 ô nhỏ) trên phiếu mẫu square_marker_2025."""
    norm = normalize_illumination(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY), kernel_size=45)
    h, w = norm.shape
    src_pts: List[List[float]] = []
    dst_pts: List[List[float]] = []

    specs = [
        (sq_tpl.fid_large, 40, 62, 5),   # Ô vuông lớn ~40x40 px
        (sq_tpl.fid_small, 20, 42, 4),   # Ô vuông nhỏ ~20x20 px
    ]
    for coords, sz, win_r, pad in specs:
        box = sz + 2 * pad
        tmpl = np.full((box, box), 255, dtype=np.uint8)
        tmpl[pad : pad + sz, pad : pad + sz] = 0
        for fx, fy in coords:
            x0, y0 = int(round(fx - win_r)), int(round(fy - win_r))
            x1, y1 = int(round(fx + win_r)), int(round(fy + win_r))
            if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
                continue
            if np.mean(valid_mask[y0:y1, x0:x1] > 128) < 0.75:
                continue
            patch = norm[y0:y1, x0:x1]
            if patch.shape[0] <= box or patch.shape[1] <= box:
                continue
            res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < 0.62:
                continue
            bx, by = max_loc
            matched = patch[by : by + box, bx : bx + box]
            center_mean = float(np.mean(matched[pad + 2 : pad + sz - 2, pad + 2 : pad + sz - 2]))
            border_mean = 0.5 * (float(np.mean(matched[:pad, :])) + float(np.mean(matched[-pad:, :])))
            if border_mean - center_mean < 45.0:
                continue
            src_pts.append([x0 + bx + box * 0.5, y0 + by + box * 0.5])
            dst_pts.append([float(fx), float(fy)])

    return np.array(src_pts, dtype=np.float32), np.array(dst_pts, dtype=np.float32)


def _rectify_nonlinear_tps(
    warped_bgr: np.ndarray, valid_mask: np.ndarray, tpl: Template2025
) -> Tuple[np.ndarray, np.ndarray, Optional[int], Optional[float]]:
    """Nắn phẳng phiếu bị cong/vênh (biến dạng phi tuyến) bằng lưới nội suy 2D Thin-Plate Spline (TPS).

    Kết hợp các vạch định vị 3 cạnh (trên/phải/dưới) với 17 mốc cấu trúc in sẵn ở cạnh trái và bên trong
    nhằm triệt tiêu độ cong ở Phần II & Phần III xuống sai số < 1 pixel.
    """
    src_fids, dst_fids, _ = _detect_fiducials_on_warped(warped_bgr, valid_mask, tpl)
    if len(src_fids) < 12:
        return warped_bgr, valid_mask, None, None

    fid_errs = np.linalg.norm(src_fids - dst_fids, axis=1)
    # Bỏ qua bước remap tốn chi phí nếu Homography phẳng đã khớp đủ chính xác (p90 <= 1.6px)
    if float(np.percentile(fid_errs, 90)) <= 1.6:
        return warped_bgr, valid_mask, None, None

    g = normalize_illumination(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY), kernel_size=45)
    edge = compute_edge_magnitude(g)

    src_lm: List[List[float]] = []
    dst_lm: List[List[float]] = []
    sr = 34
    h, w = g.shape
    for cx, cy, hw, hh in _TPS_LANDMARKS_STD:
        rx0, ry0, rx1, ry1 = cx - hw, cy - hh, cx + hw, cy + hh
        sx0, sy0 = max(0, rx0 - sr), max(0, ry0 - sr)
        sx1, sy1 = min(w, rx1 + sr), min(h, ry1 + sr)
        if np.mean(valid_mask[sy0:sy1, sx0:sx1] > 128) < 0.85:
            continue
        res = cv2.matchTemplate(edge[sy0:sy1, sx0:sx1], tpl.template_edge[ry0:ry1, rx0:rx1], cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > 0.35:
            dx = float((sx0 + ml[0]) - rx0)
            dy = float((sy0 + ml[1]) - ry0)
            if abs(dx) <= 32.0 and abs(dy) <= 32.0:
                src_lm.append([cx + dx, cy + dy])
                dst_lm.append([float(cx), float(cy)])

    all_s = np.vstack([src_fids, np.array(src_lm, dtype=np.float32)]) if src_lm else src_fids
    all_d = np.vstack([dst_fids, np.array(dst_lm, dtype=np.float32)]) if src_lm else dst_fids
    disp = all_s - all_d

    # Lọc điểm nhiễu ngoại lai theo nhất quán lân cận không gian bằng SciPy cKDTree
    if len(all_d) <= 1:
        keep = list(range(len(all_d)))
    else:
        tree = cKDTree(all_d)
        _, nn_idx = tree.query(all_d, k=min(5, len(all_d)))
        nbr_med = np.median(disp[nn_idx[:, 1:]], axis=1)
        keep = np.flatnonzero(np.linalg.norm(disp - nbr_med, axis=1) < 8.5).tolist()

    if len(keep) < 16:
        return warped_bgr, valid_mask, None, None

    rbf = RBFInterpolator(all_d[keep], disp[keep], kernel="thin_plate_spline", smoothing=16.0)
    pred_disp = rbf(_TPS_GRID_PTS).reshape(len(_GY_C), len(_GX_C), 2).astype(np.float32)
    disp_full = cv2.resize(pred_disp, (tpl.canon_w, tpl.canon_h), interpolation=cv2.INTER_LINEAR)
    map_x = _XX_FULL + disp_full[:, :, 0]
    map_y = _YY_FULL + disp_full[:, :, 1]

    rect_bgr = cv2.remap(warped_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    rect_mask = cv2.remap(valid_mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=0)

    sp_after, dp_after, _ = _detect_fiducials_on_warped(rect_bgr, rect_mask, tpl)
    if len(sp_after) >= len(src_fids) - 2:
        after_err = float(np.median(np.linalg.norm(sp_after - dp_after, axis=1)))
        return rect_bgr, rect_mask, len(sp_after), after_err
    return warped_bgr, valid_mask, None, None


def _compute_local_row_offsets(
    warped_bgr: np.ndarray, valid_mask: np.ndarray, tpl: Template2025
) -> Dict[int, float]:
    """Sau khi tinh chỉnh Homography, đo độ võng dọc nhỏ còn sót lại theo các vạch định vị cạnh phải."""
    src_pts, dst_pts, _ = _detect_fiducials_on_warped(warped_bgr, valid_mask, tpl)
    offsets: Dict[int, float] = {}
    for (mx, my), (fx, fy) in zip(src_pts, dst_pts):
        if fx > 1480 and 160 <= fy <= 2100:
            dy = float(my - fy)
            if abs(dy) <= 6.5:
                offsets[int(round(fy))] = dy
    return offsets


def _compute_section_micro_offsets(
    warped_bgr: np.ndarray, tpl: Template2025, max_shift: int = 12
) -> Dict[str, Tuple[float, float]]:
    """Ước lượng độ dịch tịnh tiến nhỏ (dx, dy) từng khu vực bằng tương quan biên cạnh với mẫu chuẩn."""
    gray = normalize_illumination(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY), kernel_size=45)
    # Dùng độ lớn gradient để các ô tô của thí sinh ít làm lệch cấu trúc khung bảng in sẵn
    edge_img = compute_edge_magnitude(gray)
    edge_tpl = tpl.template_edge

    offsets: Dict[str, Tuple[float, float]] = {}
    h, w = gray.shape
    for sec, (x0, y0, x1, y1) in tpl.section_boxes.items():
        sx0, sy0 = max(0, x0 - max_shift), max(0, y0 - max_shift)
        sx1, sy1 = min(w, x1 + max_shift), min(h, y1 + max_shift)
        patch = edge_img[sy0:sy1, sx0:sx1]
        ref = edge_tpl[y0:y1, x0:x1]
        if patch.shape[0] <= ref.shape[0] or patch.shape[1] <= ref.shape[1]:
            offsets[sec] = (0.0, 0.0)
            continue
        res = cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        dx = float(max_loc[0] - (x0 - sx0))
        dy = float(max_loc[1] - (y0 - sy0))
        # So sánh với độ tương quan tại độ dịch (0, 0); chỉ dịch khi cải thiện rõ rệt
        z_x, z_y = x0 - sx0, y0 - sy0
        zero_val = float(res[z_y, z_x]) if (0 <= z_y < res.shape[0] and 0 <= z_x < res.shape[1]) else 0.0
        if max_val > 0.22 and (max_val - zero_val) > 0.015:
            offsets[sec] = (dx, dy)
        else:
            offsets[sec] = (0.0, 0.0)
    return offsets


def _verify_2025_structure(
    warped_bgr: np.ndarray, valid_mask: np.ndarray, tpl: Template2025
) -> Tuple[bool, float, float, float, List[str]]:
    """Kiểm chứng ảnh sau căn chỉnh có đúng cấu trúc 3 phần THPT 2025 (loại phiếu 120 câu, bài tự luận...)."""
    gray = normalize_illumination(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY), kernel_size=45)
    r_norm = normalize_illumination(warped_bgr[:, :, 2], kernel_size=45)

    # 1. Kiểm tra tiêu đề PHẦN II và PHẦN III bằng tương quan chéo chuẩn hóa (NCC)
    ncc_p2 = float(
        cv2.matchTemplate(gray[1205:1315, 70:320], tpl.template_full[1225:1295, 95:285], cv2.TM_CCOEFF_NORMED).max()
    )
    ncc_p3 = float(
        cv2.matchTemplate(gray[1490:1600, 70:320], tpl.template_full[1510:1580, 95:285], cv2.TM_CCOEFF_NORMED).max()
    )

    # 2. Kiểm tra khoảng trắng trên dải định vị cạnh phải giữa PHẦN II và PHẦN III (y=1505..1635, x=1495..1545)
    # Trên phiếu mẫu cũ 120 câu (vd: 0050/0051), các vạch đen chạy liên tục qua khoảng trống này!
    gap_valid = valid_mask[1505:1635, 1495:1545] > 128
    if np.mean(gap_valid) > 0.5:
        gap_dark = float(np.mean((r_norm[1505:1635, 1495:1545] < 135) & gap_valid))
    else:
        gap_dark = 0.0

    errors: List[str] = []
    # Từ chối phiếu 120 câu (vạch đen xuất hiện trong khoảng trống P2-P3 VÀ thiếu tiêu đề P2/P3)
    if gap_dark > 0.055 and (ncc_p2 < 0.45 or ncc_p3 < 0.35):
        errors.append(
            f"Không đúng mẫu phiếu THPT 2025 (phát hiện cấu trúc phiếu khác/120 câu: "
            f"gap_dark={gap_dark:.2f}, ncc_p2={ncc_p2:.2f}, ncc_p3={ncc_p3:.2f})"
        )
        return False, ncc_p2, ncc_p3, gap_dark, errors

    # Từ chối phiếu sai cấu trúc hoàn toàn nếu cả tiêu đề P2 và P3 đều không nhận diện được
    # (vẫn cho phép phiếu bị cắt mép nếu vùng P2 hoặc P3 nằm ngoài valid_mask)
    p2_vis = float(np.mean(valid_mask[1225:1295, 95:285] > 128))
    p3_vis = float(np.mean(valid_mask[1510:1580, 95:285] > 128))
    if p2_vis > 0.8 and p3_vis > 0.8 and ncc_p2 < 0.32 and ncc_p3 < 0.32:
        errors.append(
            f"Không khớp cấu trúc 3 phần của phiếu THPT 2025 (ncc_p2={ncc_p2:.2f}, ncc_p3={ncc_p3:.2f})"
        )
        return False, ncc_p2, ncc_p3, gap_dark, errors

    return True, ncc_p2, ncc_p3, gap_dark, errors


def align_sheet(bgr: np.ndarray, tpl: Optional[Template2025] = None) -> AlignmentResult:
    """Phát hiện, khử nghiêng, đăng ký tọa độ chuẩn và kiểm chứng cấu trúc phiếu THPT 2025."""
    tpl = tpl or get_template()
    res = AlignmentResult(success=False)
    ih, iw = bgr.shape[:2]

    # Bước 1: Ước lượng Homography thô bằng SIFT + RANSAC (bất biến xoay, tỷ lệ, phối cảnh và cắt góc)
    H_coarse, sift_inliers, sift_src, sift_dst = _coarse_sift_homography(bgr, tpl)
    res.sift_inliers = sift_inliers
    if H_coarse is None or sift_inliers < 20 or sift_src is None or sift_dst is None:
        res.errors.append(
            f"Không thể nhận diện phiếu trắc nghiệm THPT 2025 trong ảnh (chỉ khớp {sift_inliers} đặc trưng)"
        )
        return res

    res.rotation_deg = _estimate_rotation_deg(H_coarse)
    if abs(res.rotation_deg) > 12.0:
        res.warnings.append(f"Phiếu bị xoay/nghiêng {res.rotation_deg:.1f}° (đã tự động căn chỉnh)")

    # Chiếu ảnh thô sang khung chuẩn kèm mặt nạ vùng hợp lệ (valid_mask)
    ones_mask = np.full((ih, iw), 255, dtype=np.uint8)
    warped_coarse = cv2.warpPerspective(
        bgr, H_coarse, (tpl.canon_w, tpl.canon_h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)
    )
    mask_coarse = cv2.warpPerspective(
        ones_mask, H_coarse, (tpl.canon_w, tpl.canon_h), flags=cv2.INTER_NEAREST, borderValue=0
    )

    # Bước 2: Tinh chỉnh Homography kết hợp đồng thời điểm SIFT và 58 vạch định vị
    src_fids, dst_fids, _ = _detect_fiducials_on_warped(warped_coarse, mask_coarse, tpl)
    H_final = H_coarse
    active_tpl = tpl
    used_square_markers = False

    if len(src_fids) >= 8:
        H_inv = np.linalg.inv(H_coarse)
        fid_src_orig = cv2.perspectiveTransform(src_fids.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        all_src = np.vstack([sift_src, fid_src_orig])
        all_dst = np.vstack([sift_dst, dst_fids])

        cv2.setRNGSeed(42)
        H_cand, jmask = cv2.findHomography(
            all_src.reshape(-1, 1, 2), all_dst.reshape(-1, 1, 2), cv2.RANSAC, 5.5, maxIters=2500
        )
        if H_cand is not None and jmask is not None and _is_valid_homography(H_cand, iw, ih, tpl.canon_w, tpl.canon_h):
            fid_mask = jmask.ravel()[len(sift_src) :] == 1
            fid_inl = int(np.sum(fid_mask))
            if fid_inl >= 8:
                H_final = H_cand
                res.fiducial_inliers = fid_inl
                proj = cv2.perspectiveTransform(fid_src_orig.reshape(-1, 1, 2), H_cand).reshape(-1, 2)
                inl_errs = np.linalg.norm(proj[fid_mask] - dst_fids[fid_mask], axis=1)
                res.fiducial_median_err = float(np.median(inl_errs))

    # Nếu thiếu vạch định vị cạnh phải (< 16), tự động kiểm tra biến thể phiếu ô vuông góc square_marker_2025
    if res.fiducial_inliers < 16:
        sq_tpl = get_template("square_marker_2025")
        H_sq, sq_sift_inl, sq_src, sq_dst = _coarse_sift_homography(bgr, sq_tpl)
        if H_sq is not None and sq_sift_inl >= 20 and sq_src is not None and sq_dst is not None:
            w_sq = cv2.warpPerspective(
                bgr, H_sq, (sq_tpl.canon_w, sq_tpl.canon_h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)
            )
            m_sq = cv2.warpPerspective(
                ones_mask, H_sq, (sq_tpl.canon_w, sq_tpl.canon_h), flags=cv2.INTER_NEAREST, borderValue=0
            )
            sq_fids_src, sq_fids_dst = _detect_square_markers_on_warped(w_sq, m_sq, sq_tpl)
            if len(sq_fids_src) >= 12:
                H_sq_inv = np.linalg.inv(H_sq)
                sq_orig = cv2.perspectiveTransform(sq_fids_src.reshape(-1, 1, 2), H_sq_inv).reshape(-1, 2)
                all_s = np.vstack([sq_src, sq_orig])
                all_d = np.vstack([sq_dst, sq_fids_dst])
                cv2.setRNGSeed(42)
                H_sq_cand, sq_jmask = cv2.findHomography(
                    all_s.reshape(-1, 1, 2), all_d.reshape(-1, 1, 2), cv2.RANSAC, 5.5, maxIters=2500
                )
                if H_sq_cand is not None and sq_jmask is not None and _is_valid_homography(H_sq_cand, iw, ih, sq_tpl.canon_w, sq_tpl.canon_h):
                    f_mask = sq_jmask.ravel()[len(sq_src) :] == 1
                    f_inl = int(np.sum(f_mask))
                    if f_inl >= 12:
                        active_tpl = sq_tpl
                        H_final = H_sq_cand
                        used_square_markers = True
                        res.sift_inliers = max(res.sift_inliers, sq_sift_inl)
                        res.fiducial_inliers = f_inl
                        proj = cv2.perspectiveTransform(sq_orig.reshape(-1, 1, 2), H_sq_cand).reshape(-1, 2)
                        res.fiducial_median_err = float(np.median(np.linalg.norm(proj[f_mask] - sq_fids_dst[f_mask], axis=1)))

    # Chiếu ảnh sắc nét đúng 1 lần duy nhất từ ảnh gốc bằng ma trận H_final
    warped_final = cv2.warpPerspective(
        bgr, H_final, (active_tpl.canon_w, active_tpl.canon_h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)
    )
    valid_mask = cv2.warpPerspective(
        ones_mask, H_final, (active_tpl.canon_w, active_tpl.canon_h), flags=cv2.INTER_NEAREST, borderValue=0
    )

    # Bước 3: Kiểm chứng cấu trúc 3 phần THPT 2025 (bỏ qua kiểm tra khe vạch đối với mẫu ô vuông góc)
    if not used_square_markers:
        struct_ok, ncc_p2, ncc_p3, gap_dark, struct_errs = _verify_2025_structure(warped_final, valid_mask, active_tpl)
        res.ncc_p2 = ncc_p2
        res.ncc_p3 = ncc_p3
        res.gap_dark_ratio = gap_dark
        if not struct_ok:
            res.errors.extend(struct_errs)
            res.warped_bgr = warped_final
            res.valid_mask = valid_mask
            return res

    # Bước 4: Kiểm tra tỷ lệ che phủ từng vùng (phát hiện phiếu bị cắt mép một phần)
    for sec, (x0, y0, x1, y1) in active_tpl.section_boxes.items():
        cov = float(np.mean(valid_mask[y0:y1, x0:x1] > 128))
        res.section_coverage[sec] = cov
        if cov < 0.92:
            sec_names = {
                "sbd": "Số báo danh",
                "mdt": "Mã đề thi",
                "p1": "Phần I",
                "p2": "Phần II",
                "p3": "Phần III",
            }
            res.warnings.append(f"Vùng {sec_names[sec]} bị cắt một phần (chỉ còn {cov * 100:.0f}% diện tích)")

    # Bước 5: Nắn cong phi tuyến 2D TPS cho phiếu bị cong/vênh và vi căn chỉnh cục bộ
    if used_square_markers:
        res.template_variant = "square_marker_2025"
        res.section_offsets = {sec: (0.0, 0.0) for sec in active_tpl.section_boxes}
    elif res.fiducial_inliers >= 16:
        res.template_variant = "standard_2025"
        warped_final, valid_mask, fid_after, err_after = _rectify_nonlinear_tps(
            warped_final, valid_mask, active_tpl
        )
        if fid_after is not None and err_after is not None:
            res.fiducial_inliers = max(res.fiducial_inliers, fid_after)
            res.fiducial_median_err = err_after
        res.row_y_offsets = _compute_local_row_offsets(warped_final, valid_mask, active_tpl)
        res.section_offsets = {sec: (0.0, 0.0) for sec in active_tpl.section_boxes}
    else:
        res.template_variant = "standard_2025"
        res.warnings.append(
            f"Không đủ vạch định vị cạnh phải ({res.fiducial_inliers}/58) — sử dụng căn chỉnh cấu trúc cục bộ"
        )
        res.section_offsets = _compute_section_micro_offsets(warped_final, active_tpl, max_shift=26)

    res.success = True
    res.warped_bgr = warped_final
    res.valid_mask = valid_mask
    res.homography = H_final
    return res
