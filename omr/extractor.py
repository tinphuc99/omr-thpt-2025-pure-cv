"""Chấm điểm độ đậm ô tô thích ứng và trích xuất đáp án cho phiếu trắc nghiệm THPT 2025."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .alignment import AlignmentResult
from .preprocessing import prepare_scoring_image
from .template import BubbleSpec, DG_ROW_CHARS, FC_LABELS, TF_LABELS, Template2025, get_template


@dataclass
class BubbleMeasurement:
    spec: BubbleSpec
    cx: float
    cy: float
    r: float
    visible: bool
    mean_dark: float
    p60_dark: float
    fill_ratio: float
    raw_score: float
    p20_dark: float = 0.0
    delta_score: float = 0.0
    status: str = "empty"  # Trạng thái ô: empty | filled | ambiguous | cropped


@dataclass
class ExtractionResult:
    sbd: str = ""
    mdt: str = ""
    fc: Dict[str, List[int]] = field(default_factory=dict)
    tf: Dict[str, List[int]] = field(default_factory=dict)
    dg: Dict[str, str] = field(default_factory=dict)
    dg_notes: Dict[str, str] = field(default_factory=dict)
    measurements: List[BubbleMeasurement] = field(default_factory=list)
    multi_mark_items: List[str] = field(default_factory=list)
    ambiguous_items: List[str] = field(default_factory=list)
    unreadable_items: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    adaptive_threshold: float = 0.0
    is_pink_form: bool = False
    sbd_has_inner_digits: bool = False
    scoring_gray: Optional[np.ndarray] = None
    enhanced_gray: Optional[np.ndarray] = None


def _make_disk_mask(radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """Trả về mảng độ lệch tọa độ nguyên (dy, dx) nằm trong đĩa tròn bán kính cho trước."""
    ir = int(np.ceil(radius))
    yy, xx = np.mgrid[-ir : ir + 1, -ir : ir + 1]
    mask = (xx * xx + yy * yy) <= (radius * radius)
    return yy[mask], xx[mask]


_INNER_DY, _INNER_DX = _make_disk_mask(7.3)
_INNER_TIGHT_DY, _INNER_TIGHT_DX = _make_disk_mask(6.3)
_RING_DY, _RING_DX = _make_disk_mask(16.5)


def _lookup_row_dy(y: float, row_y_offsets: Dict[int, float]) -> float:
    """Nội suy độ lệch dọc cục bộ từ vạch định vị cạnh phải gần nhất."""
    if not row_y_offsets:
        return 0.0
    nearest_y = min(row_y_offsets.keys(), key=lambda ky: abs(ky - y))
    if abs(nearest_y - y) <= 18.0:
        return float(np.clip(row_y_offsets[nearest_y], -5.5, 5.5))
    return 0.0


def _measure_bubble(
    scoring_gray: np.ndarray,
    valid_mask: np.ndarray,
    spec: BubbleSpec,
    sec_dx: float,
    sec_dy: float,
    row_dy: float,
) -> BubbleMeasurement:
    h, w = scoring_gray.shape
    cx = spec.cx + sec_dx
    cy = spec.cy + (row_dy if abs(row_dy) > 0.01 else sec_dy)
    icx, icy = int(round(cx)), int(round(cy))

    if icx < 10 or icy < 10 or icx >= w - 10 or icy >= h - 10:
        return BubbleMeasurement(spec, cx, cy, spec.r, False, 0.0, 0.0, 0.0, 0.0, 0.0, "cropped")

    # Dùng đĩa lấy mẫu nhỏ hơn cho SBD/Mã đề để tránh dính đường lưới hẹp 29.5px và viền vòng tròn
    dy_off, dx_off = (_INNER_TIGHT_DY, _INNER_TIGHT_DX) if spec.section in ("sbd", "mdt") else (_INNER_DY, _INNER_DX)

    vis = valid_mask[icy + dy_off, icx + dx_off]
    if float(np.mean(vis > 128)) < 0.80:
        return BubbleMeasurement(spec, cx, cy, spec.r, False, 0.0, 0.0, 0.0, 0.0, 0.0, "cropped")

    inner_vals = scoring_gray[icy + dy_off, icx + dx_off].astype(np.float32)
    # Ước lượng độ sáng nền giấy cục bộ: phân vị thứ 90 trong vùng lân cận rộng quanh ô tròn
    y0, y1 = max(0, icy - 19), min(h, icy + 20)
    x0, x1 = max(0, icx - 19), min(w, icx + 20)
    local_paper = float(np.percentile(scoring_gray[y0:y1, x0:x1], 90))
    local_paper = max(local_paper, 180.0)

    darkness = np.clip(local_paper - inner_vals, 0.0, 255.0)
    mean_dark = float(np.mean(darkness))
    p45_dark = float(np.percentile(darkness, 45))
    p20_dark = float(np.percentile(darkness, 20))
    fill_ratio = float(np.mean(darkness > 24.0))

    raw_score = 0.55 * mean_dark + 0.45 * p45_dark
    return BubbleMeasurement(
        spec=spec,
        cx=cx,
        cy=cy,
        r=spec.r,
        visible=True,
        mean_dark=mean_dark,
        p60_dark=p45_dark,
        fill_ratio=fill_ratio,
        raw_score=raw_score,
        p20_dark=p20_dark,
    )


def _baseline_and_deltas_columns(cols: List[List[BubbleMeasurement]]) -> float:
    """Tính nền ô trống theo từng cột bằng phân vị thứ 40 (mỗi cột 10-11 ô luôn có ít nhất 9-10 ô trống)."""
    col_bases = []
    for col in cols:
        vis_scores = [m.raw_score for m in col if m.visible]
        if not vis_scores:
            continue
        base = float(np.percentile(vis_scores, 40))
        col_bases.append(base)
        for m in col:
            if m.visible:
                m.delta_score = max(0.0, m.raw_score - base)
    return float(np.median(col_bases)) if col_bases else 0.0


def _baseline_and_deltas_sbd_mdt(
    sbd_cols: List[List[BubbleMeasurement]], mdt_cols: List[List[BubbleMeasurement]]
) -> float:
    """Khử độc lập cả độ lệch sáng từng cột VÀ độ đậm chữ số in sẵn từng hàng ('8'/'9' so với '1')."""
    all_cols = sbd_cols + mdt_cols
    col_bases: List[float] = []
    col_rel: List[List[float]] = []

    for col in all_cols:
        vis_scores = [m.raw_score for m in col if m.visible]
        c_base = float(np.percentile(vis_scores, 40)) if vis_scores else 0.0
        col_bases.append(c_base)
        col_rel.append([m.raw_score - c_base if m.visible else 0.0 for m in col])

    global_col_base = float(np.median(col_bases)) if col_bases else 0.0

    # Với mỗi hàng chữ số r (0..9), đo độ đậm chênh lệch của chữ số in sẵn so với nền phân vị 40 của cột.
    # Lấy phân vị thứ 25 trên cả 9 cột giúp vẫn bám đúng các ô trống ngay cả khi 5-6 cột cùng tô chung 1 số.
    row_digit_bias: List[float] = []
    for r in range(10):
        r_vals = [col_rel[c][r] for c in range(len(all_cols)) if r < len(all_cols[c]) and all_cols[c][r].visible]
        if r_vals:
            bias = float(np.percentile(r_vals, 25))
            row_digit_bias.append(float(np.clip(bias, -5.0, 45.0)))
        else:
            row_digit_bias.append(0.0)

    for c_idx, col in enumerate(all_cols):
        for r, m in enumerate(col):
            if m.visible:
                m.delta_score = max(0.0, col_rel[c_idx][r] - max(0.0, row_digit_bias[r]))

    return global_col_base


def extract_answers(
    alignment: AlignmentResult,
    tpl: Optional[Template2025] = None,
) -> ExtractionResult:
    """Trích xuất SBD, Mã đề, Phần I (fc), Phần II (tf) và Phần III (dg) từ phiếu đã căn chỉnh."""
    tpl = get_template(alignment.template_variant) if alignment.template_variant in ("standard_2025", "square_marker_2025") else (tpl or get_template())
    out = ExtractionResult(
        fc={str(i): [] for i in range(1, 41)},
        tf={str(i): [] for i in range(1, 33)},
        dg={str(i): "" for i in range(1, 7)},
    )

    if not alignment.success or alignment.warped_bgr is None or alignment.valid_mask is None:
        out.errors.extend(alignment.errors or ["Phiếu chưa được căn chỉnh thành công"])
        return out

    scoring_gray, enhanced_gray, is_pink = prepare_scoring_image(alignment.warped_bgr)
    out.scoring_gray = scoring_gray
    out.enhanced_gray = enhanced_gray
    out.is_pink_form = is_pink

    sec_offs = alignment.section_offsets
    row_offs = alignment.row_y_offsets

    def measure_group(specs: List[BubbleSpec], sec: str) -> List[BubbleMeasurement]:
        dx, dy = sec_offs.get(sec, (0.0, 0.0))
        return [
            _measure_bubble(scoring_gray, alignment.valid_mask, sp, dx, dy, _lookup_row_dy(sp.cy, row_offs))
            for sp in specs
        ]

    # 1. Đo độ đậm toàn bộ 572 ô tròn trên phiếu
    sbd_m = [measure_group(col, "sbd") for col in tpl.sbd_bubbles]
    mdt_m = [measure_group(col, "mdt") for col in tpl.mdt_bubbles]
    p1_m = {k: measure_group(specs, "p1") for k, specs in tpl.p1_bubbles.items()}
    p2_m = {k: measure_group(specs, "p2") for k, specs in tpl.p2_bubbles.items()}
    p3_m = {k: [measure_group(col, "p3") for col in cols] for k, cols in tpl.p3_bubbles.items()}

    # 2. Tính mức nền ô trống và độ tối vượt trội (delta_score) cho từng khu vực
    sbd_base = _baseline_and_deltas_sbd_mdt(sbd_m, mdt_m)

    # Phần III: mỗi trong 6*4 = 24 cột có 10-11 ô (luôn có ít nhất 9-10 ô trống)
    p3_all_cols = [col for q_cols in p3_m.values() for col in q_cols]
    p3_base = _baseline_and_deltas_columns(p3_all_cols)

    # Phần I: neo theo phân vị 35 toàn vùng để ngay cả câu tô kín cả 4/4 ô vẫn bị bắt tô nhiều ô!
    p1_vis_all = [m.raw_score for opts in p1_m.values() for m in opts if m.visible]
    p1_base = float(np.percentile(p1_vis_all, 35)) if p1_vis_all else 0.0
    for opts in p1_m.values():
        vis_row = [m.raw_score for m in opts if m.visible]
        row_min = min(vis_row) if vis_row else p1_base
        local_base = min(row_min + 4.0, p1_base + 10.0)
        for m in opts:
            if m.visible:
                m.delta_score = max(0.0, m.raw_score - local_base)

    # Phần II: 32 cặp (Đúng, Sai) — ô nhỏ hơn gần như luôn trống; đồng thời neo theo nền ô trống Phần I/III
    pair_mins = [
        min(m.raw_score for m in opts if m.visible)
        for opts in p2_m.values()
        if any(m.visible for m in opts)
    ]
    p2_base = float(np.percentile(pair_mins, 50)) if pair_mins else p1_base
    empty_circle_ref = float(np.median([b for b in [p1_base, p2_base, p3_base] if b >= 0]))
    for opts in p2_m.values():
        vis_row = [m.raw_score for m in opts if m.visible]
        row_min = min(vis_row) if vis_row else p2_base
        local_base = min(row_min + 4.0, empty_circle_ref + 10.0)
        for m in opts:
            if m.visible:
                m.delta_score = max(0.0, m.raw_score - local_base)

    # Xác định ô SBD/Mã đề có in chữ số tối bên trong hay không (phiếu đen trắng so với phiếu bỏ số / in hồng)
    out.sbd_has_inner_digits = (sbd_base - empty_circle_ref) > 8.0

    # Gom toàn bộ kết quả đo ô để tính ngưỡng thích ứng và vẽ đánh dấu trực quan
    all_m: List[BubbleMeasurement] = []
    for col in sbd_m:
        all_m.extend(col)
    for col in mdt_m:
        all_m.extend(col)
    for opts in p1_m.values():
        all_m.extend(opts)
    for opts in p2_m.values():
        all_m.extend(opts)
    for q_cols in p3_m.values():
        for col in q_cols:
            all_m.extend(col)
    out.measurements = all_m

    # 3. Tính ngưỡng tô thích ứng theo tương phản riêng của từng phiếu từ các ô đã tô rõ
    # và dải nhiễu ô trống (xử lý tốt cả bút mực đen đậm lẫn bản scan mờ tương phản thấp).
    empty_sec_m = [m for m in all_m if m.spec.section in ("p1", "p2", "p3")]
    # Ước lượng trần nhiễu ô trống từ độ tối cao thứ 2 của từng câu Phần I (gần như luôn là ô trống)
    p1_second_deltas = []
    for opts in p1_m.values():
        ds = sorted([m.delta_score for m in opts if m.visible], reverse=True)
        if len(ds) >= 2:
            p1_second_deltas.append(ds[1])
    empty_noise = float(np.percentile(p1_second_deltas, 85)) if p1_second_deltas else 8.0
    dynamic_floor = float(np.clip(max(13.5, empty_noise * 2.1), 13.5, 22.0))

    strong_deltas = [
        m.delta_score
        for m in empty_sec_m
        if m.visible and m.delta_score > 16.0 and m.mean_dark > 15.0 and m.p60_dark > 5.0
    ]
    if len(strong_deltas) >= 6:
        typical_fill = float(np.percentile(strong_deltas, 65))
        base_thresh = float(np.clip(0.27 * typical_fill, dynamic_floor, 38.0))
    else:
        # Phiếu trắng hoặc gần trắng -> đặt ngưỡng thận trọng để tránh báo tô nhầm
        base_thresh = max(28.0, dynamic_floor + 8.0)
    out.adaptive_threshold = base_thresh

    def classify_group(
        bubbles: List[BubbleMeasurement],
        thresh: float,
        min_p45: float = 5.0,
        allow_relative_prune: bool = True,
        single_winner_rescue: bool = False,
        min_rescue_delta: float = 11.5,
        min_rescue_gap: float = 8.0,
        min_rescue_ratio: float = 2.0,
        reject_printed_digit: bool = False,
    ) -> Tuple[List[int], List[int], bool]:
        """Phân loại nhóm ô của một câu/cột thành (chỉ số ô tô, chỉ số ô mờ, có bị cắt hay không)."""
        has_cropped = any(not m.visible for m in bubbles)

        def is_printed_digit_artifact(m: BubbleMeasurement) -> bool:
            if not reject_printed_digit:
                return False
            # Các chữ số in sẵn trong ô SBD/Mã đề ('0','4','6','8','9') luôn để lại khoảng nền giấy trắng
            # (p20_dark thấp kèm độ chênh p45_dark - p20_dark lớn), còn ô tô thật phủ tối đều lõi.
            return (
                m.delta_score < 48.0
                and m.p20_dark < 0.52 * max(m.p60_dark, 1.0)
                and (m.p60_dark - m.p20_dark) >= 45.0
            )

        vis = [(i, m) for i, m in enumerate(bubbles) if m.visible and not is_printed_digit_artifact(m)]
        if not vis:
            return [], [], has_cropped

        # Lượt chính: chọn các ô vượt ngưỡng thích ứng và có lõi tô đặc đều
        candidates = []
        ambiguous = []
        for i, m in vis:
            is_solid = (m.p60_dark >= min_p45) or (m.mean_dark >= thresh + 8.0 and m.fill_ratio >= 0.28)
            if m.delta_score >= thresh and is_solid:
                candidates.append((i, m))
            elif m.delta_score >= 0.72 * thresh and m.delta_score >= 12.0 and m.mean_dark >= 14.0:
                ambiguous.append((i, m))

        # Cứu ô tô chì nhạt nổi trội duy nhất (single_winner_rescue):
        # nếu chưa có ô nào vượt ngưỡng chính, nhận ô đứng đầu nếu vượt xa ô đứng thứ 2 rõ rệt.
        if single_winner_rescue and not candidates and len(vis) >= 2:
            ranked = sorted(vis, key=lambda x: -x[1].delta_score)
            top_i, top_m = ranked[0]
            sec_d = ranked[1][1].delta_score
            is_solid = (top_m.p60_dark >= min_p45) or (top_m.fill_ratio >= 0.28)
            if (
                top_m.delta_score >= max(min_rescue_delta, 0.45 * thresh)
                and (top_m.delta_score - sec_d) >= min_rescue_gap
                and top_m.delta_score >= min_rescue_ratio * max(sec_d, 1.0)
                and is_solid
            ):
                candidates.append((top_i, top_m))
                ambiguous = [(i, m) for i, m in ambiguous if i != top_i]

        # Lọc tương đối lượt 2: hạ bậc vết tẩy mờ khi trong cùng câu/cột đã có ô tô thật đậm rõ
        filled_idx: List[int] = []
        amb_idx: List[int] = [i for i, _ in ambiguous]
        if candidates:
            max_d = max(m.delta_score for _, m in candidates)
            for i, m in candidates:
                if allow_relative_prune and max_d > 75.0 and m.delta_score < 0.36 * max_d and m.p60_dark < 0.32 * max_d:
                    m.status = "ambiguous"
                    amb_idx.append(i)
                else:
                    m.status = "filled"
                    filled_idx.append(i)
            if reject_printed_digit and max_d > 60.0:
                amb_idx = [i for i in amb_idx if bubbles[i].delta_score >= 0.42 * max_d]

        for i in amb_idx:
            if bubbles[i].status == "empty":
                bubbles[i].status = "ambiguous"

        return filled_idx, amb_idx, has_cropped

    # Ngưỡng thích ứng riêng cho vùng SBD/Mã đề (ô đen trắng in chữ số có phương sai ô trống cao hơn,
    # nên dùng 0.50*mức điển hình chặn trong [28, 36]; phiếu tô chì nhạt được cứu qua single_winner_rescue).
    if out.sbd_has_inner_digits:
        sbd_all_m = [m for m in all_m if m.spec.section in ("sbd", "mdt") and m.visible]
        sbd_strong = [m.delta_score for m in sbd_all_m if m.delta_score > 24.0]
        if len(sbd_strong) >= 2:
            sbd_typ = float(np.percentile(sbd_strong, 60))
            sbd_thresh = float(np.clip(0.50 * sbd_typ, 28.0, 36.0))
        else:
            sbd_thresh = 28.0
        sbd_min_p45 = 10.0
    else:
        sbd_thresh = base_thresh
        sbd_min_p45 = 5.0

    # 4. Trích xuất Số báo danh (6 cột)
    sbd_chars: List[str] = []
    for c, col in enumerate(sbd_m):
        filled, amb, cropped = classify_group(
            col,
            sbd_thresh,
            min_p45=sbd_min_p45,
            single_winner_rescue=True,
            min_rescue_gap=7.2,
            reject_printed_digit=out.sbd_has_inner_digits,
        )
        if cropped:
            out.unreadable_items.append(f"SBD cột {c + 1} (bị cắt)")
        if len(filled) == 1:
            sbd_chars.append(str(filled[0]))
        elif len(filled) > 1:
            # Chọn ô đậm nhất để ghép chuỗi hiển thị, đồng thời gắn cờ cảnh báo tô nhiều ô rõ ràng
            best_i = max(filled, key=lambda idx: col[idx].delta_score)
            sbd_chars.append(str(best_i))
            out.multi_mark_items.append(f"SBD cột {c + 1} (tô {len(filled)} ô: {','.join(str(i) for i in filled)})")
        else:
            sbd_chars.append("")
        if amb:
            lbls = ",".join(str(i) for i in amb)
            note = f"tô mờ: {lbls}" if not filled else f"tô mờ/tẩy chưa sạch: {lbls}"
            out.ambiguous_items.append(f"SBD cột {c + 1} ({note})")
    out.sbd = "".join(sbd_chars)
    if 0 < len(out.sbd) < 6:
        out.warnings.append(f"Số báo danh chưa tô đủ 6 chữ số (đọc được: '{out.sbd}')")

    # 5. Trích xuất Mã đề thi (3 cột)
    mdt_chars: List[str] = []
    for c, col in enumerate(mdt_m):
        filled, amb, cropped = classify_group(
            col,
            sbd_thresh,
            min_p45=sbd_min_p45,
            single_winner_rescue=True,
            min_rescue_gap=7.2,
            reject_printed_digit=out.sbd_has_inner_digits,
        )
        if cropped:
            out.unreadable_items.append(f"Mã đề cột {c + 1} (bị cắt)")
        if len(filled) == 1:
            mdt_chars.append(str(filled[0]))
        elif len(filled) > 1:
            best_i = max(filled, key=lambda idx: col[idx].delta_score)
            mdt_chars.append(str(best_i))
            out.multi_mark_items.append(f"Mã đề cột {c + 1} (tô {len(filled)} ô: {','.join(str(i) for i in filled)})")
        else:
            mdt_chars.append("")
        if amb:
            lbls = ",".join(str(i) for i in amb)
            note = f"tô mờ: {lbls}" if not filled else f"tô mờ/tẩy chưa sạch: {lbls}"
            out.ambiguous_items.append(f"Mã đề cột {c + 1} ({note})")
    out.mdt = "".join(mdt_chars)
    if 0 < len(out.mdt) < 3:
        out.warnings.append(f"Mã đề thi chưa tô đủ 3 chữ số (đọc được: '{out.mdt}')")

    # 6. Trích xuất PHẦN I — Nhiều lựa chọn (fc: "1".."40", 0=A, 1=B, 2=C, 3=D)
    for q_num in range(1, 41):
        qk = str(q_num)
        opts = p1_m[qk]
        filled, amb, cropped = classify_group(
            opts, base_thresh, min_p45=7.0,
            single_winner_rescue=True,
            min_rescue_delta=max(18.0, 0.78 * base_thresh),
            min_rescue_gap=14.0,
            min_rescue_ratio=2.4,
        )
        out.fc[qk] = filled
        if cropped:
            out.unreadable_items.append(f"Phần I Câu {q_num} (bị cắt)")
        if len(filled) > 1:
            lbls = "/".join(FC_LABELS[i] for i in filled)
            out.multi_mark_items.append(f"Phần I Câu {q_num} (tô nhiều ô: {lbls})")
        if amb:
            lbls = "/".join(FC_LABELS[i] for i in amb)
            note = f"tô mờ: {lbls}" if not filled else f"tô mờ/vết bẩn: {lbls}"
            out.ambiguous_items.append(f"Phần I Câu {q_num} ({note})")

    # 7. Trích xuất PHẦN II — Đúng Sai (tf: "1".."32", 0=Đúng, 1=Sai)
    sub_letters = ["a", "b", "c", "d"]
    for item_num in range(1, 33):
        ik = str(item_num)
        opts = p2_m[ik]
        q_idx = (item_num - 1) // 4 + 1
        sub_lbl = sub_letters[(item_num - 1) % 4]
        filled, amb, cropped = classify_group(opts, base_thresh, min_p45=8.0)
        out.tf[ik] = filled
        if cropped:
            out.unreadable_items.append(f"Phần II Câu {q_idx}{sub_lbl} (bị cắt)")
        if len(filled) > 1:
            out.multi_mark_items.append(f"Phần II Câu {q_idx}{sub_lbl} (tô cả Đúng và Sai)")
        if amb:
            lbls = "/".join(TF_LABELS[i] for i in amb)
            note = f"tô mờ: {lbls}" if not filled else f"tô mờ/vết bẩn: {lbls}"
            out.ambiguous_items.append(f"Phần II Câu {q_idx}{sub_lbl} ({note})")

    # 8. Trích xuất PHẦN III — Trả lời ngắn (dg: "1".."6")
    for q_num in range(1, 7):
        qk = str(q_num)
        q_cols = p3_m[qk]
        col_chars: List[str] = []
        has_multi_q = False
        has_amb_q = False
        has_minus_check = False
        for c, col in enumerate(q_cols):
            filled, amb, cropped = classify_group(
                col, base_thresh, min_p45=7.0,
                single_winner_rescue=True,
                min_rescue_delta=max(17.0, 0.75 * base_thresh),
                min_rescue_gap=12.0,
                min_rescue_ratio=2.4,
            )
            if cropped:
                out.unreadable_items.append(f"Phần III Câu {q_num} cột {c + 1} (bị cắt)")
            if len(filled) == 1:
                col_chars.append(col[filled[0]].spec.label)
            elif len(filled) > 1:
                has_multi_q = True
                best_i = max(filled, key=lambda idx: col[idx].delta_score)
                col_chars.append(col[best_i].spec.label)
                lbls_list = [col[i].spec.label for i in filled]
                lbls = "/".join(lbls_list)
                if c == 0 and "-" in lbls_list:
                    has_minus_check = True
                    out.multi_mark_items.append(f"Phần III Câu {q_num} cột 1 (tô nhiều ô: {lbls} — Cần kiểm tra dấu âm)")
                else:
                    out.multi_mark_items.append(f"Phần III Câu {q_num} cột {c + 1} (tô nhiều ô: {lbls} — Tô nhiều ô, cần kiểm tra)")
            if amb:
                has_amb_q = True
                lbls_list = [col[i].spec.label for i in amb]
                lbls = "/".join(lbls_list)
                if c == 0 and "-" in lbls_list:
                    has_minus_check = True
                    out.ambiguous_items.append(f"Phần III Câu {q_num} cột 1 (tô mờ: {lbls} — Cần kiểm tra dấu âm)")
                else:
                    note = f"tô mờ: {lbls}" if not filled else f"tô mờ/vết bẩn: {lbls}"
                    out.ambiguous_items.append(f"Phần III Câu {q_num} cột {c + 1} ({note})")
        out.dg[qk] = "".join(col_chars)
        if has_minus_check:
            out.dg_notes[qk] = "Cần kiểm tra dấu âm"
        elif has_multi_q:
            out.dg_notes[qk] = "Tô nhiều ô, cần kiểm tra"
        elif has_amb_q:
            out.dg_notes[qk] = "Tô mờ, cần kiểm tra"

    # Tổng hợp các chuỗi cảnh báo tóm tắt cho bản ghi đầu ra
    if out.multi_mark_items:
        out.warnings.append(
            f"Phát hiện tô nhiều ô ({len(out.multi_mark_items)} vị trí): "
            + "; ".join(out.multi_mark_items[:8])
            + (" ..." if len(out.multi_mark_items) > 8 else "")
        )
    if out.ambiguous_items:
        out.warnings.append(
            f"Phát hiện ô tô mờ/khó xác định ({len(out.ambiguous_items)} vị trí): "
            + "; ".join(out.ambiguous_items[:6])
            + (" ..." if len(out.ambiguous_items) > 6 else "")
        )
    if out.unreadable_items:
        out.warnings.append(
            f"Không thể xác định do bị cắt/hỏng ({len(out.unreadable_items)} vị trí): "
            + "; ".join(out.unreadable_items[:6])
            + (" ..." if len(out.unreadable_items) > 6 else "")
        )

    return out
