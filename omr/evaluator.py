"""Bộ đánh giá tập dữ liệu tự động và kiểm thử độ bền dưới 10 điều kiện biến dạng ảnh."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np

from .pipeline import OMRPipeline
from .preprocessing import load_image_unicode


def _degrade_rotate(bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    if angle_deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if angle_deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if angle_deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 0.90)
    return cv2.warpAffine(bgr, M, (w, h), borderValue=(225, 225, 225))


def _degrade_perspective(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [w * 0.08, h * 0.05],
        [w * 0.95, h * 0.02],
        [w * 0.90, h * 0.96],
        [w * 0.03, h * 0.92],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(bgr, M, (w, h), borderValue=(180, 175, 165))


def _degrade_partial_crop(bgr: np.ndarray) -> np.ndarray:
    """Cắt bỏ khoảng 7% mép phải/dưới (làm mất vạch định vị cạnh phải và neo cạnh dưới)."""
    h, w = bgr.shape[:2]
    return bgr[int(h * 0.01) : int(h * 0.95), int(w * 0.02) : int(w * 0.94)].copy()


def _degrade_blur(bgr: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(bgr, (9, 9), 2.4)


def _degrade_noise_stains(bgr: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(42)
    noisy = bgr.astype(np.float32) + rng.normal(0, 18.0, bgr.shape)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    # Thêm các đốm nhiễu bụi / vết bẩn tối màu giả lập
    h, w = noisy.shape[:2]
    for _ in range(180):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        rad = int(rng.integers(1, 5))
        cv2.circle(noisy, (cx, cy), rad, (50, 50, 50), -1)
    return noisy


def _degrade_shadow_lighting(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    xx = np.linspace(0.42, 1.08, w, dtype=np.float32)
    yy = np.linspace(1.05, 0.58, h, dtype=np.float32)
    grad = np.outer(yy, xx)[:, :, None]
    out = np.clip(bgr.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    return out


def _degrade_low_contrast(bgr: np.ndarray) -> np.ndarray:
    """Mô phỏng bản in photocopy bị mờ / độ tương phản thấp."""
    out = bgr.astype(np.float32) * 0.45 + 135.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _degrade_crumpled(bgr: np.ndarray) -> np.ndarray:
    """Mô phỏng giấy hơi nhăn bằng biến dạng hình sin mượt kết hợp gợn bóng sáng."""
    h, w = bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    amp = max(3.0, w * 0.0022)
    dx = amp * np.sin(2.0 * np.pi * yy / (h * 0.28) + 0.5)
    dy = amp * np.cos(2.0 * np.pi * xx / (w * 0.32))
    warped = cv2.remap(bgr, xx + dx, yy + dy, interpolation=cv2.INTER_LINEAR, borderValue=(240, 240, 240))
    shade = 0.90 + 0.10 * np.sin(2.0 * np.pi * (xx / (w * 0.25) + yy / (h * 0.35)))
    return np.clip(warped.astype(np.float32) * shade[:, :, None], 0, 255).astype(np.uint8)


DEGRADATION_SUITE: List[Tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
    ("Xoay nghiêng +15°", lambda img: _degrade_rotate(img, 15.0)),
    ("Xoay ngang 90°", lambda img: _degrade_rotate(img, 90.0)),
    ("Xoay ngược 180°", lambda img: _degrade_rotate(img, 180.0)),
    ("Phối cảnh nghiêng (3D Tilt)", _degrade_perspective),
    ("Cắt mất viền định vị (Crop)", _degrade_partial_crop),
    ("Làm mờ (Gaussian Blur)", _degrade_blur),
    ("Nhiễu & vết bẩn (Noise + Specks)", _degrade_noise_stains),
    ("Ánh sáng không đều / Bóng đổ", _degrade_shadow_lighting),
    ("Bản in mờ / Tương phản thấp", _degrade_low_contrast),
    ("Giấy nhăn nhẹ (Crumple Warp)", _degrade_crumpled),
]


def compare_records(ref: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, float]:
    """So khớp hai bản ghi OMR trên toàn bộ SBD, Mã đề, Phần I (40), Phần II (32) và Phần III (6)."""
    p1_match = sum(
        1 for i in range(1, 41) if ref["res"]["fc"][str(i)] == pred["res"]["fc"][str(i)]
    )
    p2_match = sum(
        1 for i in range(1, 33) if ref["res"]["tf"][str(i)] == pred["res"]["tf"][str(i)]
    )
    p3_match = sum(
        1 for i in range(1, 7) if ref["res"]["dg"][str(i)] == pred["res"]["dg"][str(i)]
    )
    sbd_ok = 1.0 if ref["sbd"] == pred["sbd"] else 0.0
    mdt_ok = 1.0 if ref["mdt"] == pred["mdt"] else 0.0
    total_q = 40 + 32 + 6
    total_match = p1_match + p2_match + p3_match
    return {
        "p1_acc": p1_match / 40.0,
        "p2_acc": p2_match / 32.0,
        "p3_acc": p3_match / 6.0,
        "overall_q_acc": total_match / float(total_q),
        "sbd_acc": sbd_ok,
        "mdt_acc": mdt_ok,
    }


def run_stress_benchmark(
    reference_paths: List[Path], pipeline: OMRPipeline | None = None
) -> Dict[str, Any]:
    """Đánh giá độ bền của pipeline OMR dưới các phép biến dạng ảnh mô phỏng thực tế."""
    pipe = pipeline or OMRPipeline()
    baselines: List[Tuple[str, np.ndarray, Dict[str, Any]]] = []
    for p in reference_paths:
        bgr = load_image_unicode(p)
        rep = pipe.process_array(bgr, org_path=str(p))
        if not rep.record["err"]:
            baselines.append((p.name, bgr, rep.record))

    summary: Dict[str, Any] = {
        "num_reference_sheets": len(baselines),
        "conditions": [],
    }

    for cond_name, fn in DEGRADATION_SUITE:
        aligned = 0
        metrics_list: List[Dict[str, float]] = []
        t0 = time.time()
        for fname, bgr, ref_rec in baselines:
            deg = fn(bgr)
            rep = pipe.process_array(deg, org_path=fname)
            if not rep.record["err"]:
                aligned += 1
                metrics_list.append(compare_records(ref_rec, rep.record))
            else:
                metrics_list.append(
                    {"p1_acc": 0.0, "p2_acc": 0.0, "p3_acc": 0.0, "overall_q_acc": 0.0, "sbd_acc": 0.0, "mdt_acc": 0.0}
                )
        dt = time.time() - t0
        n = max(len(baselines), 1)
        summary["conditions"].append(
            {
                "condition": cond_name,
                "align_rate": round(aligned / n * 100.0, 2),
                "p1_acc": round(float(np.mean([m["p1_acc"] for m in metrics_list])) * 100.0, 2),
                "p2_acc": round(float(np.mean([m["p2_acc"] for m in metrics_list])) * 100.0, 2),
                "p3_acc": round(float(np.mean([m["p3_acc"] for m in metrics_list])) * 100.0, 2),
                "overall_acc": round(float(np.mean([m["overall_q_acc"] for m in metrics_list])) * 100.0, 2),
                "sbd_acc": round(float(np.mean([m["sbd_acc"] for m in metrics_list])) * 100.0, 2),
                "mdt_acc": round(float(np.mean([m["mdt_acc"] for m in metrics_list])) * 100.0, 2),
                "avg_sec": round(dt / n, 3),
            }
        )
    return summary
