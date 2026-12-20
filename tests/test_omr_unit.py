"""Bộ kiểm thử đơn vị và kiểm thử tích hợp tự động cho hệ thống OMR THPT 2025."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from omr.pipeline import (
    OMRPipeline,
    export_results_csv,
    export_results_json,
    export_results_txt,
)
from omr.preprocessing import load_image_unicode
from omr.template import get_template

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "PhieuQG-20261201T122202Z-1-001" / "PhieuQG"


def test_schema_and_clean_sheet(pipe: OMRPipeline, tmp_dir: Path) -> None:
    rep = pipe.process_file(DATASET / "PhieuQG.0143.jpg", output_dir=tmp_dir, save_annotated=True)
    rec = rep.record
    assert set(rec.keys()) == {"org", "out", "warn", "err", "res", "sbd", "mdt"}
    assert set(rec["res"].keys()) == {"fc", "tf", "dg"}
    assert len(rec["res"]["fc"]) == 40
    assert len(rec["res"]["tf"]) == 32
    assert len(rec["res"]["dg"]) == 6
    assert rec["err"] == []
    assert rec["sbd"] == "224"
    assert rec["mdt"] == "004"
    assert rec["res"]["dg"]["1"] == "252"
    assert rec["res"]["dg"]["3"] == "300"
    assert rec["res"]["dg"]["5"] == "20"
    assert rec["res"]["dg"]["6"] == "-3"
    assert Path(rec["out"]).exists()
    print("[PASS] test_schema_and_clean_sheet")


def test_multi_mark_warning_detection(pipe: OMRPipeline) -> None:
    """Tô giả lập hai ô trong cùng một câu hỏi và xác nhận hệ thống phát cảnh báo tô nhiều ô."""
    tpl = get_template()
    # Bắt đầu từ ảnh phiếu mẫu trắng chưa tô
    bgr = load_image_unicode(DATASET / "PhieuQG.0019.jpg")
    al = pipe.process_array(bgr).alignment
    assert al is not None and al.warped_bgr is not None
    sheet = al.warped_bgr.copy()

    # Tô đậm bằng bút chì giả lập ở Phần I Câu 1 (A & C -> tô nhiều ô!), Câu 2 (B -> hợp lệ)
    for sp in [tpl.p1_bubbles["1"][0], tpl.p1_bubbles["1"][2], tpl.p1_bubbles["2"][1]]:
        cv2.circle(sheet, (int(sp.cx), int(sp.cy)), 10, (35, 35, 35), -1)
    # Tô cả Đúng và Sai ở Phần II Câu 1a -> tô nhiều ô!
    for sp in tpl.p2_bubbles["1"]:
        cv2.circle(sheet, (int(sp.cx), int(sp.cy)), 10, (35, 35, 35), -1)

    rep = pipe.process_array(sheet)
    rec = rep.record
    assert rec["res"]["fc"]["1"] == [0, 2], f"Expected [0, 2], got {rec['res']['fc']['1']}"
    assert rec["res"]["fc"]["2"] == [1], f"Expected [1], got {rec['res']['fc']['2']}"
    assert rec["res"]["tf"]["1"] == [0, 1], f"Expected [0, 1], got {rec['res']['tf']['1']}"
    assert "tô nhiều ô" in rec["warn"].lower(), f"Missing multi-mark warning: {rec['warn']}"
    print("[PASS] test_multi_mark_warning_detection")


def test_rotation_invariance(pipe: OMRPipeline) -> None:
    bgr = load_image_unicode(DATASET / "PhieuQG.0143.jpg")
    ref = pipe.process_array(bgr).record
    for rot_name, code in [("90°", cv2.ROTATE_90_CLOCKWISE), ("180°", cv2.ROTATE_180), ("270°", cv2.ROTATE_90_COUNTERCLOCKWISE)]:
        rot_img = cv2.rotate(bgr, code)
        pred = pipe.process_array(rot_img).record
        assert pred["err"] == [], f"Failed on {rot_name}: {pred['err']}"
        assert pred["sbd"] == ref["sbd"] and pred["mdt"] == ref["mdt"]
        assert pred["res"] == ref["res"], f"Mismatch on {rot_name}"
    print("[PASS] test_rotation_invariance (90°, 180°, 270°)")


def test_invalid_sheet_rejection(pipe: OMRPipeline) -> None:
    for bad_name in ["PhieuQG.0050.jpg", "PhieuQG.0094.jpg", "PhieuQG.0137.jpg"]:
        rep = pipe.process_file(DATASET / bad_name, save_annotated=False)
        assert len(rep.record["err"]) > 0, f"Expected error for invalid sheet {bad_name}"
    print("[PASS] test_invalid_sheet_rejection")


def test_exporters(pipe: OMRPipeline, tmp_dir: Path) -> None:
    rep = pipe.process_file(DATASET / "PhieuQG.0112.jpg", output_dir=tmp_dir, save_annotated=True)
    recs = [rep.record]
    jp = export_results_json(recs, tmp_dir / "output.json")
    cp = export_results_csv(recs, tmp_dir / "results.csv")
    tp = export_results_txt(recs, tmp_dir / "report.txt")
    parsed = json.loads(jp.read_text(encoding="utf-8"))
    assert isinstance(parsed, list) and len(parsed) == 1
    assert parsed[0]["sbd"] == "100001" and parsed[0]["mdt"] == "101"
    assert "100001" in cp.read_text(encoding="utf-8-sig")
    assert "100001" in tp.read_text(encoding="utf-8")
    print("[PASS] test_exporters (JSON, CSV, TXT)")


def test_square_marker_and_light_pencil(pipe: OMRPipeline) -> None:
    rep52 = pipe.process_file(DATASET / "PhieuQG.0052.jpg", save_annotated=False)
    assert rep52.alignment is not None and rep52.alignment.template_variant == "square_marker_2025"
    assert rep52.record["sbd"] == "000123", f"Expected 000123, got {rep52.record['sbd']}"
    assert rep52.record["mdt"] == "101", f"Expected 101, got {rep52.record['mdt']}"

    rep53 = pipe.process_file(DATASET / "PhieuQG.0053.jpg", save_annotated=False)
    assert rep53.alignment is not None and rep53.alignment.template_variant == "square_marker_2025"
    assert rep53.record["sbd"] == "" and rep53.record["mdt"] == ""
    assert sum(len(v) for v in rep53.record["res"]["fc"].values()) == 0

    rep110 = pipe.process_file(DATASET / "PhieuQG.0110.jpg", save_annotated=False)
    assert rep110.record["sbd"] == "012345", f"Expected 012345, got {rep110.record['sbd']}"
    assert rep110.record["mdt"] == "123", f"Expected 123, got {rep110.record['mdt']}"
    print("[PASS] test_square_marker_and_light_pencil")


def test_curved_sheet_and_determinism(pipe: OMRPipeline) -> None:
    p23 = DATASET / "PhieuQG.0023.jpg"
    r1 = pipe.process_file(p23, save_annotated=False).record
    r2 = pipe.process_file(p23, save_annotated=False).record
    assert r1["sbd"] == "001" and r1["mdt"] == "102"
    assert r1["res"]["dg"] == {"1": "-100", "2": "12,3", "3": "1396", "4": "21,7", "5": "1120", "6": "1234"}, r1["res"]["dg"]
    assert sum(len(v) for v in r1["res"]["fc"].values()) == 40
    assert sum(len(v) for v in r1["res"]["tf"].values()) == 32
    assert r1["res"] == r2["res"] and r1["sbd"] == r2["sbd"] and r1["mdt"] == r2["mdt"]
    print("[PASS] test_curved_sheet_and_determinism (PhieuQG.0023)")


def test_printed_digit_and_p3_alert_fixes(pipe: OMRPipeline) -> None:
    rep8 = pipe.process_file(DATASET / "PhieuQG.0008.jpg", save_annotated=False)
    ex8 = rep8.extraction
    assert ex8 is not None
    assert rep8.record["sbd"] == "000001" and rep8.record["mdt"] == "001"
    sbd_mdt_nonempty8 = [m for m in ex8.measurements if m.spec.section in ("sbd", "mdt") and m.status != "empty"]
    assert len(sbd_mdt_nonempty8) == 9, f"Unexpected false SBD/MDT bubbles on 0008: {sbd_mdt_nonempty8}"
    assert ex8.dg_notes.get("1") == "Tô nhiều ô, cần kiểm tra"
    assert len(ex8.multi_mark_items) == 1 and len(ex8.ambiguous_items) == 1

    rep100 = pipe.process_file(DATASET / "PhieuQG.0100.jpg", save_annotated=False)
    ex100 = rep100.extraction
    assert ex100 is not None
    assert rep100.record["sbd"] == "250206" and rep100.record["mdt"] == "002"
    sbd_mdt_nonempty100 = [m for m in ex100.measurements if m.spec.section in ("sbd", "mdt") and m.status != "empty"]
    assert len(sbd_mdt_nonempty100) == 9, f"Unexpected false SBD/MDT bubbles on 0100: {sbd_mdt_nonempty100}"
    assert ex100.dg_notes.get("3") == "Cần kiểm tra dấu âm"
    assert len(ex100.multi_mark_items) == 1 and len(ex100.ambiguous_items) == 0
    print("[PASS] test_printed_digit_and_p3_alert_fixes (0008 & 0100)")


def main() -> None:
    pipe = OMRPipeline()
    tmp_dir = ROOT / "outputs" / "unit_test_tmp"
    test_schema_and_clean_sheet(pipe, tmp_dir)
    test_multi_mark_warning_detection(pipe)
    test_rotation_invariance(pipe)
    test_invalid_sheet_rejection(pipe)
    test_exporters(pipe, tmp_dir)
    test_square_marker_and_light_pencil(pipe)
    test_curved_sheet_and_determinism(pipe)
    test_printed_digit_and_p3_alert_fixes(pipe)
    print("\nALL 8 UNIT/INTEGRATION TEST SUITES PASSED!")


if __name__ == "__main__":
    main()
