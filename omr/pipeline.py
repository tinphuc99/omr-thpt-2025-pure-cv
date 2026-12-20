"""Pipeline chấm phiếu OMR khép kín cùng các bộ xuất tệp output.json, CSV và TXT."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .alignment import AlignmentResult, align_sheet
from .extractor import ExtractionResult, extract_answers
from .preprocessing import ImageQualityReport, assess_image_quality, load_image_unicode, save_image_unicode
from .template import FC_LABELS, TF_LABELS, TF_SUB_LABELS, Template2025, get_template
from .visualizer import render_annotated_sheet


@dataclass
class ProcessReport:
    record: Dict[str, Any]
    quality: Optional[ImageQualityReport]
    alignment: Optional[AlignmentResult]
    extraction: Optional[ExtractionResult]
    annotated_image: Optional[np.ndarray]


def _empty_res_dict() -> Dict[str, Any]:
    return {
        "fc": {str(i): [] for i in range(1, 41)},
        "tf": {str(i): [] for i in range(1, 33)},
        "dg": {str(i): "" for i in range(1, 7)},
    }


class OMRPipeline:
    """Bộ xử lý OMR tự động mức cao cho phiếu trả lời trắc nghiệm THPT 2025."""

    def __init__(self, template: Optional[Template2025] = None) -> None:
        self.template = template or get_template()

    def process_array(
        self,
        bgr: np.ndarray,
        org_path: str = "",
        out_path: str = "",
        save_annotated: bool = False,
    ) -> ProcessReport:
        quality = assess_image_quality(bgr)
        alignment = align_sheet(bgr, self.template)

        warnings: List[str] = []
        errors: List[str] = []

        if not alignment.success:
            errors.extend(alignment.errors)
            warnings.extend(quality.warnings)
            extraction = ExtractionResult(
                fc={str(i): [] for i in range(1, 41)},
                tf={str(i): [] for i in range(1, 33)},
                dg={str(i): "" for i in range(1, 7)},
                errors=list(errors),
            )
            annotated = render_annotated_sheet(alignment, extraction)
            if save_annotated and out_path:
                save_image_unicode(out_path, annotated)
            record = {
                "org": org_path,
                "out": out_path,
                "warn": " | ".join(warnings),
                "err": errors,
                "res": _empty_res_dict(),
                "sbd": "",
                "mdt": "",
            }
            return ProcessReport(record, quality, alignment, extraction, annotated)

        extraction = extract_answers(alignment, self.template)
        warnings.extend(quality.warnings)
        warnings.extend(alignment.warnings)
        warnings.extend(extraction.warnings)
        errors.extend(extraction.errors)

        annotated = render_annotated_sheet(alignment, extraction)
        if save_annotated and out_path:
            save_image_unicode(out_path, annotated)

        record = {
            "org": org_path,
            "out": out_path,
            "warn": " | ".join(warnings),
            "err": errors,
            "res": {
                "fc": extraction.fc,
                "tf": extraction.tf,
                "dg": extraction.dg,
            },
            "sbd": extraction.sbd,
            "mdt": extraction.mdt,
        }
        return ProcessReport(record, quality, alignment, extraction, annotated)

    def process_file(
        self,
        image_path: str | Path,
        output_dir: Optional[str | Path] = None,
        save_annotated: bool = True,
    ) -> ProcessReport:
        p = Path(image_path)
        out_path = ""
        if output_dir is not None and save_annotated:
            out_dir_p = Path(output_dir)
            out_dir_p.mkdir(parents=True, exist_ok=True)
            out_path = str(out_dir_p / f"graded_{p.stem}.jpg")

        try:
            bgr = load_image_unicode(p)
        except Exception as exc:
            err_msg = str(exc)
            record = {
                "org": str(p),
                "out": "",
                "warn": "",
                "err": [err_msg],
                "res": _empty_res_dict(),
                "sbd": "",
                "mdt": "",
            }
            return ProcessReport(record, None, None, None, None)

        return self.process_array(
            bgr,
            org_path=str(p),
            out_path=out_path,
            save_annotated=save_annotated and bool(out_path),
        )


def export_results_json(records: List[Dict[str, Any]], path: str | Path) -> Path:
    """Xuất danh sách kết quả tuân thủ đúng định dạng chuẩn output.json."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return p


def _format_fc(vals: List[int]) -> str:
    if not vals:
        return ""
    return "/".join(FC_LABELS[i] for i in vals if 0 <= i < 4)


def _format_tf(vals: List[int]) -> str:
    if not vals:
        return ""
    return "/".join(TF_LABELS[i] for i in vals if 0 <= i < 2)


def export_results_csv(
    records: List[Dict[str, Any]],
    path: str | Path,
) -> Path:
    """Xuất bảng dữ liệu CSV dễ đọc (mã hóa UTF-8 có BOM tương thích Excel)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    headers = ["file", "sbd", "mdt", "status", "warn", "err"]
    headers += [f"PI_{i}" for i in range(1, 41)]
    for q in range(1, 9):
        for sub in TF_SUB_LABELS:
            headers.append(f"PII_{q}{sub}")
    headers += [f"PIII_{i}" for i in range(1, 7)]

    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for rec in records:
            res = rec.get("res", {})
            fc = res.get("fc", {})
            tf = res.get("tf", {})
            dg = res.get("dg", {})
            status = "LOI" if rec.get("err") else ("CANH BAO" if rec.get("warn") else "OK")
            row: List[Any] = [
                Path(rec.get("org", "")).name,
                rec.get("sbd", ""),
                rec.get("mdt", ""),
                status,
                rec.get("warn", ""),
                " | ".join(rec.get("err", [])),
            ]
            row += [_format_fc(fc.get(str(i), [])) for i in range(1, 41)]
            row += [_format_tf(tf.get(str(i), [])) for i in range(1, 33)]
            row += [dg.get(str(i), "") for i in range(1, 7)]
            writer.writerow(row)
    return p


def format_record_txt(rec: Dict[str, Any]) -> str:
    """Định dạng kết quả một phiếu thành báo cáo văn bản tiếng Việt rõ ràng, dễ đọc."""
    lines: List[str] = []
    fname = Path(rec.get("org", "")).name or "Khong ro ten file"
    lines.append("=" * 72)
    lines.append(f"PHIẾU TRẢ LỜI TRẮC NGHIỆM THPT 2025 — {fname}")
    lines.append("=" * 72)
    lines.append(f"Số báo danh (SBD): {rec.get('sbd') or '(Trống)'}")
    lines.append(f"Mã đề thi (MDT)  : {rec.get('mdt') or '(Trống)'}")
    if rec.get("err"):
        lines.append(f"LỖI              : {' | '.join(rec['err'])}")
    if rec.get("warn"):
        lines.append(f"CẢNH BÁO         : {rec['warn']}")

    res = rec.get("res", {})
    fc = res.get("fc", {})
    tf = res.get("tf", {})
    dg = res.get("dg", {})

    lines.append("\n[PHẦN I — TRẮC NGHIỆM NHIỀU LỰA CHỌN (40 câu)]")
    for row in range(10):
        parts = []
        for col in range(4):
            q = col * 10 + row + 1
            ans = _format_fc(fc.get(str(q), [])) or "-"
            parts.append(f"Câu {q:2d}: {ans:<6s}")
        lines.append("  " + "  |  ".join(parts))

    lines.append("\n[PHẦN II — TRẮC NGHIỆM ĐÚNG / SAI (8 câu x 4 ý)]")
    for q in range(1, 9):
        sub_strs = []
        for s_idx, sub in enumerate(TF_SUB_LABELS):
            item_k = str((q - 1) * 4 + s_idx + 1)
            ans = _format_tf(tf.get(item_k, [])) or "-"
            sub_strs.append(f"{sub}) {ans:<8s}")
        lines.append(f"  Câu {q}: " + "  ".join(sub_strs))

    lines.append("\n[PHẦN III — TRẢ LỜI NGẮN (6 câu)]")
    p3_parts = [f"Câu {q}: {dg.get(str(q), '') or '(Trống)':<8s}" for q in range(1, 7)]
    lines.append("  " + " | ".join(p3_parts[:3]))
    lines.append("  " + " | ".join(p3_parts[3:]))
    lines.append("")
    return "\n".join(lines)


def export_results_txt(
    records: List[Dict[str, Any]],
    path: str | Path,
) -> Path:
    """Xuất báo cáo văn bản tiếng Việt dễ đọc cho một hoặc nhiều phiếu."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(format_record_txt(r) for r in records)
    p.write_text(text, encoding="utf-8")
    return p
