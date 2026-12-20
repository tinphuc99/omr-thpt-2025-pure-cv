"""Bộ vẽ đánh dấu trực quan kết quả chấm lên ảnh phiếu trắc nghiệm THPT 2025."""

from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np

from .alignment import AlignmentResult
from .extractor import ExtractionResult
from .template import FC_LABELS


def render_annotated_sheet(
    alignment: AlignmentResult, extraction: ExtractionResult
) -> np.ndarray:
    """Vẽ đánh dấu màu cho các ô tô, ký hiệu cảnh báo và thanh tóm tắt lên phiếu đã căn chỉnh."""
    if alignment.warped_bgr is None:
        # Trả về ảnh thông báo lỗi rõ ràng nếu bước căn chỉnh phiếu hoàn toàn thất bại
        canvas = np.full((900, 1200, 3), 248, dtype=np.uint8)
        cv2.rectangle(canvas, (30, 30), (1170, 870), (60, 60, 210), 4)
        cv2.putText(
            canvas, "KHONG THE NHAN DIEN PHIEU THPT 2025", (110, 420),
            cv2.FONT_HERSHEY_SIMPLEX, 1.35, (40, 40, 200), 3, cv2.LINE_AA
        )
        y = 490
        for err in (alignment.errors + extraction.errors)[:4]:
            cv2.putText(
                canvas, err[:85], (80, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (50, 50, 50), 2, cv2.LINE_AA
            )
            y += 45
        return canvas

    vis = alignment.warped_bgr.copy()
    overlay = vis.copy()

    # Đếm số ô đã tô theo từng câu/cột để nhận biết vị trí thuộc nhóm tô nhiều ô
    filled_per_item: Dict[str, int] = {}
    for m in extraction.measurements:
        if m.status == "filled":
            key = f"{m.spec.section}:{m.spec.item_id}"
            filled_per_item[key] = filled_per_item.get(key, 0) + 1

    # Vẽ lớp đánh dấu cho mọi ô không trống
    for m in extraction.measurements:
        cx, cy, r = int(round(m.cx)), int(round(m.cy)), int(round(m.r))
        key = f"{m.spec.section}:{m.spec.item_id}"
        if m.status == "filled":
            is_multi = filled_per_item.get(key, 0) > 1
            if is_multi:
                # Tô nổi màu cam cho câu/cột tô nhiều ô
                cv2.circle(overlay, (cx, cy), r + 2, (0, 125, 255), -1)
                cv2.circle(vis, (cx, cy), r + 3, (0, 80, 240), 3, cv2.LINE_AA)
            else:
                # Tô nổi màu xanh lá cho đáp án hợp lệ
                cv2.circle(overlay, (cx, cy), r + 1, (60, 200, 70), -1)
                cv2.circle(vis, (cx, cy), r + 2, (20, 145, 35), 3, cv2.LINE_AA)
        elif m.status == "ambiguous":
            # Khoanh vòng màu vàng kèm dấu ? cho ô tô mờ / chưa chắc chắn
            cv2.circle(vis, (cx, cy), r + 2, (0, 190, 235), 2, cv2.LINE_AA)
            cv2.putText(
                vis, "?", (cx + r - 2, cy - r + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 210), 2, cv2.LINE_AA
            )
        elif m.status == "cropped":
            # Vẽ dấu X màu đỏ cho ô bị cắt ngoài khung ảnh
            cv2.line(vis, (cx - 6, cy - 6), (cx + 6, cy + 6), (30, 30, 220), 2)
            cv2.line(vis, (cx - 6, cy + 6), (cx + 6, cy - 6), (30, 30, 220), 2)

    # Trộn lớp tô bán trong suốt (30%) lên ảnh phiếu gốc
    cv2.addWeighted(overlay, 0.30, vis, 0.70, 0, vis)

    # Vẽ các ô hiển thị kết quả Số báo danh (6 ô) và Mã đề thi (3 ô) ở khoảng trống phía trên
    # tiêu đề "7. Số báo danh" / "8. Mã đề thi" để KHÔNG che mất chữ số thí sinh viết tay trong ô.
    sbd_mdt_y0, sbd_mdt_y1 = (
        (104, 134) if alignment.template_variant == "square_marker_2025" else (120, 152)
    )
    for sec_name, n_cols in (("sbd", 6), ("mdt", 3)):
        sec_ms = [m for m in extraction.measurements if m.spec.section == sec_name]
        if not sec_ms:
            continue
        by_col: Dict[int, List] = {c: [] for c in range(n_cols)}
        for m in sec_ms:
            if 0 <= m.spec.col_idx < n_cols:
                by_col[m.spec.col_idx].append(m)

        # Tính tâm ngang chuẩn của từng cột và nửa độ rộng ô từ lưới đo thực tế
        col_xs = [
            float(np.mean([m.cx for m in by_col[c]]))
            for c in range(n_cols)
            if by_col[c]
        ]
        if len(col_xs) != n_cols:
            continue
        step = float(np.median(np.diff(col_xs))) if n_cols > 1 else 30.0
        half_w = max(12, int(round(step * 0.50)))

        # Vẽ từng ô chữ số căn thẳng đúng cột tô tương ứng
        for c in range(n_cols):
            col_m = by_col[c]
            cx_c = int(round(col_xs[c]))
            x0, x1 = cx_c - half_w, cx_c + half_w
            filled_m = [m for m in col_m if m.status == "filled"]
            amb_m = [m for m in col_m if m.status == "ambiguous"]
            has_crop = any(m.status == "cropped" for m in col_m)

            if len(filled_m) == 1 and not amb_m:
                ch = str(filled_m[0].spec.row_idx)
                bg_col, bd_col, txt_col = (235, 252, 235), (25, 145, 40), (15, 110, 25)
            elif len(filled_m) > 1:
                best_m = max(filled_m, key=lambda item: item.delta_score)
                ch = str(best_m.spec.row_idx)
                bg_col, bd_col, txt_col = (222, 240, 255), (0, 100, 240), (0, 70, 200)
            elif len(filled_m) == 1 and amb_m:
                ch = str(filled_m[0].spec.row_idx)
                bg_col, bd_col, txt_col = (228, 248, 255), (0, 165, 230), (0, 115, 190)
            elif has_crop:
                ch = "X"
                bg_col, bd_col, txt_col = (235, 235, 255), (30, 30, 220), (30, 30, 220)
            elif amb_m:
                ch = "?"
                bg_col, bd_col, txt_col = (228, 248, 255), (0, 165, 230), (0, 115, 190)
            else:
                ch = "-"
                bg_col, bd_col, txt_col = (245, 247, 250), (160, 170, 180), (130, 140, 150)

            cv2.rectangle(vis, (x0, sbd_mdt_y0), (x1, sbd_mdt_y1), bg_col, -1)
            cv2.rectangle(vis, (x0, sbd_mdt_y0), (x1, sbd_mdt_y1), bd_col, 2)
            (tw_c, th_c), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            tx_c = cx_c - tw_c // 2
            ty_c = (sbd_mdt_y0 + sbd_mdt_y1 + th_c) // 2
            cv2.putText(
                vis, ch, (tx_c, ty_c),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, txt_col, 2, cv2.LINE_AA
            )

    # Vẽ kết quả Phần III (hoặc khung cảnh báo cam) ở khoảng trống bên phải chữ "Câu 1..6",
    # phía trên khung chữ viết tay (y=1565..1597) để KHÔNG che mất ô thí sinh điền.
    p3_panel_bounds = (
        [(140, 360), (360, 582), (582, 800), (800, 1018), (1018, 1236), (1236, 1455)]
        if alignment.template_variant == "square_marker_2025"
        else [(126, 348), (348, 569), (569, 790), (790, 1011), (1011, 1232), (1232, 1453)]
    )
    p3_y0, p3_y1 = 1565, 1597
    for q_idx in range(6):
        qk = str(q_idx + 1)
        val = extraction.dg.get(qk, "")
        note = extraction.dg_notes.get(qk, "")
        if not note and not val:
            continue

        pl, pr = p3_panel_bounds[q_idx]
        # Chừa trống vùng chữ "Câu k" ở bên trái (~98 px) và mép phải khung câu (~6 px)
        slot_left = pl + 100
        slot_right = pr - 6
        max_w = max(80, slot_right - slot_left)

        if note:
            if "dấu âm" in note:
                lbl = f"KT dau am:{val}" if val else "KT dau am"
            elif "nhiều ô" in note:
                lbl = f"KT nhieu:{val}" if val else "KT nhieu o"
            else:
                lbl = f"KT mo:{val}" if val else "KT to mo"
            bg_col, bd_col, txt_col = (222, 240, 255), (0, 100, 240), (0, 70, 200)
            scale_txt, thick_txt = 0.44, 1
        else:
            lbl = val
            bg_col, bd_col, txt_col = (235, 252, 235), (25, 145, 40), (15, 110, 25)
            scale_txt, thick_txt = 0.68, 2

        (tw_p3, th_p3), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, scale_txt, thick_txt)
        while scale_txt > 0.34 and (tw_p3 + 10) > max_w:
            scale_txt -= 0.03
            (tw_p3, th_p3), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, scale_txt, thick_txt)

        box_w = min(max_w, max(64, tw_p3 + 12))
        bx1 = slot_right
        bx0 = bx1 - box_w
        cv2.rectangle(vis, (bx0, p3_y0), (bx1, p3_y1), bg_col, -1)
        cv2.rectangle(vis, (bx0, p3_y0), (bx1, p3_y1), bd_col, 2)
        tx = bx0 + (box_w - tw_p3) // 2
        ty = (p3_y0 + p3_y1 + th_p3) // 2
        cv2.putText(
            vis, lbl, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, scale_txt, txt_col, thick_txt, cv2.LINE_AA
        )

    # Vẽ thanh tóm tắt trạng thái và đếm vị trí cảnh báo ở mép trên cùng (y=0..74)
    fc_count = sum(1 for v in extraction.fc.values() if len(v) > 0)
    tf_count = sum(1 for v in extraction.tf.values() if len(v) > 0)
    dg_count = sum(1 for v in extraction.dg.values() if v != "")

    n_multi = len(extraction.multi_mark_items)
    n_amb = len(extraction.ambiguous_items)
    n_crop = len(extraction.unreadable_items)
    n_pos = n_multi + n_amb + n_crop
    n_sheet_warn = len(alignment.warnings) + max(
        0,
        len(extraction.warnings)
        - (1 if n_multi else 0)
        - (1 if n_amb else 0)
        - (1 if n_crop else 0),
    )
    has_any_warn = (n_pos > 0) or (n_sheet_warn > 0)

    bar_color = (30, 125, 50) if not has_any_warn else (20, 125, 215)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 74), bar_color, -1)

    header_left = (
        f"SBD: {extraction.sbd or '------'}  |  "
        f"MDT: {extraction.mdt or '---'}  |  "
        f"P.I: {fc_count}/40  |  P.II: {tf_count}/32  |  P.III: {dg_count}/6"
    )
    (lw, _), _ = cv2.getTextSize(header_left, cv2.FONT_HERSHEY_SIMPLEX, 0.84, 2)
    cv2.putText(
        vis, header_left, (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX, 0.84, (255, 255, 255), 2, cv2.LINE_AA
    )

    fid_total = 31 if alignment.template_variant == "square_marker_2025" else 58
    if not has_any_warn:
        status_right = f"OK (Fid: {alignment.fiducial_inliers}/{fid_total})"
    elif n_pos > 0:
        parts = []
        if n_multi:
            parts.append(f"{n_multi} nhieu o")
        if n_amb:
            parts.append(f"{n_amb} mo")
        if n_crop:
            parts.append(f"{n_crop} cat")
        status_right = f"CB {n_pos} vi tri ({', '.join(parts)})"
    else:
        status_right = f"CB phieu: {n_sheet_warn}"

    right_scale = 0.72
    (tw, _), _ = cv2.getTextSize(status_right, cv2.FONT_HERSHEY_SIMPLEX, right_scale, 2)
    while right_scale > 0.48 and (vis.shape[1] - tw - 24) < (24 + lw + 20):
        right_scale -= 0.06
        (tw, _), _ = cv2.getTextSize(status_right, cv2.FONT_HERSHEY_SIMPLEX, right_scale, 2)
    cv2.putText(
        vis, status_right, (vis.shape[1] - tw - 24, 48),
        cv2.FONT_HERSHEY_SIMPLEX, right_scale, (255, 255, 255), 2, cv2.LINE_AA
    )

    # Khung chú giải màu sắc ở góc dưới bên phải
    cv2.rectangle(vis, (1120, 2198), (1580, 2248), (245, 245, 245), -1)
    cv2.rectangle(vis, (1120, 2198), (1580, 2248), (180, 180, 180), 1)
    cv2.circle(vis, (1145, 2223), 9, (20, 145, 35), -1)
    cv2.putText(vis, "Hop le", (1162, 2229), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.circle(vis, (1275, 2223), 9, (0, 100, 250), -1)
    cv2.putText(vis, "Nhieu o", (1292, 2229), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.circle(vis, (1420, 2223), 9, (0, 190, 235), 2)
    cv2.putText(vis, "To mo", (1438, 2229), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 2, cv2.LINE_AA)

    return vis
