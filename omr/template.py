"""Hình học mẫu chuẩn phiếu trả lời trắc nghiệm THPT 2025 và bộ nhớ đệm đặc trưng SIFT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .preprocessing import compute_edge_magnitude

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
VARIANT_FILES = {
    "standard_2025": ("geometry_2025.json", "canonical_template_half.png"),
    "square_marker_2025": ("geometry_square_2025.json", "square_template_half.png"),
}

FC_LABELS = ["A", "B", "C", "D"]
TF_LABELS = ["Đúng", "Sai"]
TF_SUB_LABELS = ["a", "b", "c", "d"]
DG_ROW_CHARS = ["-", ",", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]


@dataclass(frozen=True)
class BubbleSpec:
    cx: float
    cy: float
    r: float
    section: str
    item_id: str
    col_idx: int
    row_idx: int
    label: str


class Template2025:
    """Lưu trữ hình học chuẩn 1600x2260, điểm định vị, lưới 572 ô và đặc trưng SIFT mẫu."""

    def __init__(self, variant: str = "standard_2025") -> None:
        if variant not in VARIANT_FILES:
            raise ValueError(f"Unknown template variant: {variant}")
        self.variant = variant
        geom_file, img_file = VARIANT_FILES[variant]

        with open(ASSETS_DIR / geom_file, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.canon_w: int = int(raw["canon_w"])
        self.canon_h: int = int(raw["canon_h"])
        self.corners: np.ndarray = np.array(raw["corners"], dtype=np.float32)

        if "fiducials" in raw:
            self.fid_top: np.ndarray = np.array(raw["fiducials"]["top"], dtype=np.float32)
            self.fid_right: np.ndarray = np.array(raw["fiducials"]["right"], dtype=np.float32)
            self.fid_bottom: np.ndarray = np.array(raw["fiducials"]["bottom"], dtype=np.float32)
            self.all_fiducials: np.ndarray = np.vstack([self.fid_top, self.fid_right, self.fid_bottom])
            self.fid_large: np.ndarray = np.empty((0, 2), dtype=np.float32)
            self.fid_small: np.ndarray = np.empty((0, 2), dtype=np.float32)
        else:
            self.fid_top = np.empty((0, 2), dtype=np.float32)
            self.fid_right = np.empty((0, 2), dtype=np.float32)
            self.fid_bottom = np.empty((0, 2), dtype=np.float32)
            self.fid_large = np.array(raw.get("fiducials_large", []), dtype=np.float32)
            self.fid_small = np.array(raw.get("fiducials_small", []), dtype=np.float32)
            self.all_fiducials = np.vstack([self.fid_large, self.fid_small]) if len(self.fid_large) else np.empty((0, 2), dtype=np.float32)

        self.sbd_grid: Dict = raw["sbd"]
        self.mdt_grid: Dict = raw["mdt"]
        self.p1_grid: Dict = raw["p1"]
        self.p2_grid: Dict = raw["p2"]
        self.p3_grid: Dict = raw["p3"]

        # Đọc ảnh mẫu chuẩn ở tỷ lệ một nửa (800x1130) dưới dạng ảnh xám
        tpl_img_path = ASSETS_DIR / img_file
        tpl_bytes = np.fromfile(str(tpl_img_path), dtype=np.uint8)
        self.template_half: np.ndarray = cv2.imdecode(tpl_bytes, cv2.IMREAD_GRAYSCALE)
        if self.template_half is None:
            raise FileNotFoundError(f"Missing canonical template image at {tpl_img_path}")
        self.sift_scale: float = self.template_half.shape[1] / float(self.canon_w)

        # Ảnh mẫu toàn kích thước và bản đồ cạnh Sobel để kiểm chứng cấu trúc & mốc nắn cong 2D TPS
        self.template_full: np.ndarray = cv2.resize(
            self.template_half, (self.canon_w, self.canon_h), interpolation=cv2.INTER_CUBIC
        )
        self.template_edge: np.ndarray = compute_edge_magnitude(self.template_full)

        # Tính trước đặc trưng SIFT ở hai mật độ (chuẩn và mật độ dày dự phòng)
        self._sift_std = cv2.SIFT_create(nfeatures=2800)
        self.kp_tpl, self.des_tpl = self._sift_std.detectAndCompute(self.template_half, None)

        self._sift_dense = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.025)
        self.kp_tpl_dense, self.des_tpl_dense = self._sift_dense.detectAndCompute(
            self.template_half, None
        )

        # Xây dựng lưới tọa độ ô tròn có cấu trúc cho cả 5 vùng trên phiếu
        self.sbd_bubbles = self._build_sbd_bubbles()
        self.mdt_bubbles = self._build_mdt_bubbles()
        self.p1_bubbles = self._build_p1_bubbles()
        self.p2_bubbles = self._build_p2_bubbles()
        self.p3_bubbles = self._build_p3_bubbles()

        # Khung bao từng vùng theo hệ tọa độ chuẩn (x0, y0, x1, y1)
        if variant == "square_marker_2025":
            self.section_boxes: Dict[str, Tuple[int, int, int, int]] = {
                "sbd": (1160, 215, 1365, 655),
                "mdt": (1395, 215, 1505, 655),
                "p1": (115, 795, 1480, 1190),
                "p2": (115, 1265, 1480, 1490),
                "p3": (115, 1595, 1480, 2125),
            }
        else:
            self.section_boxes = {
                "sbd": (1140, 270, 1335, 700),
                "mdt": (1370, 270, 1480, 700),
                "p1": (125, 780, 1455, 1195),
                "p2": (125, 1270, 1455, 1495),
                "p3": (125, 1585, 1455, 2095),
            }

    def _build_sbd_bubbles(self) -> List[List[BubbleSpec]]:
        """6 cột x 10 hàng (chữ số 0..9)."""
        xs, ys, r = self.sbd_grid["xs"], self.sbd_grid["ys"], float(self.sbd_grid["r"])
        cols = []
        for c, x in enumerate(xs):
            col_list = []
            for row, y in enumerate(ys):
                col_list.append(BubbleSpec(x, y, r, "sbd", f"sbd_{c}", c, row, str(row)))
            cols.append(col_list)
        return cols

    def _build_mdt_bubbles(self) -> List[List[BubbleSpec]]:
        """3 cột x 10 hàng (chữ số 0..9)."""
        xs, ys, r = self.mdt_grid["xs"], self.mdt_grid["ys"], float(self.mdt_grid["r"])
        cols = []
        for c, x in enumerate(xs):
            col_list = []
            for row, y in enumerate(ys):
                col_list.append(BubbleSpec(x, y, r, "mdt", f"mdt_{c}", c, row, str(row)))
            cols.append(col_list)
        return cols

    def _build_p1_bubbles(self) -> Dict[str, List[BubbleSpec]]:
        """40 câu hỏi ('1'..'40'), mỗi câu gồm 4 phương án A, B, C, D (chỉ số 0..3)."""
        xs, ys, r = self.p1_grid["xs"], self.p1_grid["ys"], float(self.p1_grid["r"])
        questions: Dict[str, List[BubbleSpec]] = {}
        for block in range(4):
            for row in range(10):
                q_num = block * 10 + row + 1
                q_key = str(q_num)
                opts = []
                for opt_idx in range(4):
                    x = xs[block * 4 + opt_idx]
                    y = ys[row]
                    opts.append(BubbleSpec(x, y, r, "p1", q_key, opt_idx, row, FC_LABELS[opt_idx]))
                questions[q_key] = opts
        return questions

    def _build_p2_bubbles(self) -> Dict[str, List[BubbleSpec]]:
        """32 ý con ('1'..'32' tương ứng Câu 1a..8d), mỗi ý gồm 2 ô Đúng (0), Sai (1)."""
        xs, ys, r = self.p2_grid["xs"], self.p2_grid["ys"], float(self.p2_grid["r"])
        items: Dict[str, List[BubbleSpec]] = {}
        for q_idx in range(8):  # Câu 1..8
            for sub_idx in range(4):  # Ý a..d
                item_num = q_idx * 4 + sub_idx + 1
                item_key = str(item_num)
                opts = []
                for opt_idx in range(2):
                    x = xs[q_idx * 2 + opt_idx]
                    y = ys[sub_idx]
                    opts.append(BubbleSpec(x, y, r, "p2", item_key, opt_idx, sub_idx, TF_LABELS[opt_idx]))
                items[item_key] = opts
        return items

    def _build_p3_bubbles(self) -> Dict[str, List[List[BubbleSpec]]]:
        """6 câu hỏi ('1'..'6'), mỗi câu gồm 4 cột.

        Các hàng hợp lệ theo từng cột:
          - cột 0: '-', '0'..'9'  (chỉ số hàng 0, 2..11 -> 11 ô)
          - cột 1: ',', '0'..'9'  (chỉ số hàng 1, 2..11 -> 11 ô)
          - cột 2: ',', '0'..'9'  (chỉ số hàng 1, 2..11 -> 11 ô)
          - cột 3: '0'..'9'       (chỉ số hàng 2..11    -> 10 ô)
        Tổng mỗi câu = 43 ô; 6 x 43 = 258 ô.
        """
        xs, ys, r = self.p3_grid["xs"], self.p3_grid["ys"], float(self.p3_grid["r"])
        valid_rows_for_col = {
            0: [0] + list(range(2, 12)),
            1: [1] + list(range(2, 12)),
            2: [1] + list(range(2, 12)),
            3: list(range(2, 12)),
        }
        questions: Dict[str, List[List[BubbleSpec]]] = {}
        for q_idx in range(6):
            q_key = str(q_idx + 1)
            q_cols = []
            for c in range(4):
                x = xs[q_idx * 4 + c]
                col_bubbles = []
                for row_idx in valid_rows_for_col[c]:
                    y = ys[row_idx]
                    ch = DG_ROW_CHARS[row_idx]
                    col_bubbles.append(BubbleSpec(x, y, r, "p3", f"{q_key}_{c}", c, row_idx, ch))
                q_cols.append(col_bubbles)
            questions[q_key] = q_cols
        return questions


_TEMPLATE_CACHE: Dict[str, Template2025] = {}


def get_template(variant: str = "standard_2025") -> Template2025:
    """Trả về thể hiện dùng chung (singleton) đã lưu đệm của Template2025 theo biến thể yêu cầu."""
    key = variant if variant in VARIANT_FILES else "standard_2025"
    if key not in _TEMPLATE_CACHE:
        _TEMPLATE_CACHE[key] = Template2025(key)
    return _TEMPLATE_CACHE[key]
