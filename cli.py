"""Giao diện dòng lệnh (CLI) cho hệ thống chấm phiếu trắc nghiệm THPT 2025 tự động."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

from omr.evaluator import run_stress_benchmark
from omr.pipeline import (
    OMRPipeline,
    export_results_csv,
    export_results_json,
    export_results_txt,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Không tìm thấy đường dẫn: {target}")


def cmd_grade(args: argparse.Namespace) -> int:
    images = collect_images(Path(args.input))
    if not images:
        print("Không tìm thấy file ảnh hợp lệ nào.")
        return 1

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "graded_images"
    pipe = OMRPipeline()
    records = []
    t0 = time.time()

    for idx, img_path in enumerate(images, 1):
        rep = pipe.process_file(img_path, output_dir=img_dir, save_annotated=not args.no_images)
        rec = rep.record
        records.append(rec)
        status = "LOI" if rec["err"] else ("CANH BAO" if rec["warn"] else "OK")
        fc_n = sum(1 for v in rec["res"]["fc"].values() if v)
        tf_n = sum(1 for v in rec["res"]["tf"].values() if v)
        dg_n = sum(1 for v in rec["res"]["dg"].values() if v)
        print(
            f"[{idx:3d}/{len(images)}] {img_path.name:28s} | {status:8s} | "
            f"SBD={rec['sbd'] or '-':6s} MDT={rec['mdt'] or '-':3s} | "
            f"PI={fc_n:2d}/40 PII={tf_n:2d}/32 PIII={dg_n}/6"
        )

    json_path = Path(args.json) if args.json else out_dir / "output.json"
    export_results_json(records, json_path)
    export_results_csv(records, args.csv or (out_dir / "results.csv"))
    export_results_txt(records, args.txt or (out_dir / "report.txt"))

    dt = time.time() - t0
    ok_n = sum(1 for r in records if not r["err"])
    print(f"\nHoàn tất {len(images)} ảnh trong {dt:.1f}s ({dt / len(images):.2f}s/ảnh). Hợp lệ: {ok_n}/{len(images)}")
    print(f"  JSON : {json_path}")
    print(f"  CSV  : {args.csv or (out_dir / 'results.csv')}")
    print(f"  TXT  : {args.txt or (out_dir / 'report.txt')}")
    if not args.no_images:
        print(f"  Ảnh  : {img_dir}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = OMRPipeline()

    # 1. Chạy đánh giá toàn bộ tập dữ liệu ảnh thực tế
    images = collect_images(dataset_dir)
    t0 = time.time()
    records = []
    fid_counts = []
    for img_path in images:
        rep = pipe.process_file(img_path, output_dir=out_dir / "graded_images", save_annotated=args.save_images)
        records.append(rep.record)
        if rep.alignment and rep.alignment.success:
            fid_counts.append(rep.alignment.fiducial_inliers)
    dt = time.time() - t0

    export_results_json(records, out_dir / "dataset_output.json")
    export_results_csv(records, out_dir / "dataset_results.csv")

    ok_recs = [r for r in records if not r["err"]]
    err_recs = [r for r in records if r["err"]]
    warn_recs = [r for r in ok_recs if r["warn"]]

    print(f"\n=== ĐÁNH GIÁ TẬP DỮ LIỆU ({len(images)} ảnh, {dt:.1f}s = {dt/len(images):.2f}s/ảnh) ===")
    print(f"  Nhận diện thành công : {len(ok_recs)}/{len(images)}")
    print(f"  Bị loại / Báo lỗi    : {len(err_recs)}/{len(images)}")
    for r in err_recs:
        print(f"    - {Path(r['org']).name}: {r['err'][0]}")
    print(f"  Có cảnh báo          : {len(warn_recs)}/{len(ok_recs)}")
    if fid_counts:
        import numpy as np
        print(f"  Vạch định vị khớp TB : {np.mean(fid_counts):.1f}/58 (trung vị {np.median(fid_counts):.0f}/58)")

    # 2. Chạy kiểm thử độ bền trên 5 phiếu chuẩn thuộc nhiều dạng khác nhau
    ref_names = [
        "PhieuQG.0100.jpg",
        "PhieuQG.0112.jpg",
        "PhieuQG.0121.jpg",
        "PhieuQG.0143.jpg",
        "PhieuQG.0149.BMP",
    ]
    ref_paths = [dataset_dir / n for n in ref_names if (dataset_dir / n).exists()]
    if not ref_paths:
        ref_paths = images[:5]

    print(f"\n=== KIỂM THỬ ĐỘ BỀN TRONG CÁC ĐIỀU KIỆN ẢNH ({len(ref_paths)} phiếu chuẩn x 10 điều kiện) ===")
    stress = run_stress_benchmark(ref_paths, pipe)
    for row in stress["conditions"]:
        print(
            f"  {row['condition']:34s} | Align={row['align_rate']:5.1f}% | "
            f"PI={row['p1_acc']:5.1f}% PII={row['p2_acc']:5.1f}% PIII={row['p3_acc']:5.1f}% | "
            f"Tổng={row['overall_acc']:5.1f}% | SBD={row['sbd_acc']:5.1f}% MDT={row['mdt_acc']:5.1f}%"
        )

    summary = {
        "dataset_total": len(images),
        "dataset_ok": len(ok_recs),
        "dataset_err": [{"file": Path(r["org"]).name, "err": r["err"]} for r in err_recs],
        "dataset_warn_count": len(warn_recs),
        "avg_sec_per_image": round(dt / max(len(images), 1), 3),
        "stress_benchmark": stress,
    }
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nĐã lưu báo cáo benchmark tại: {out_dir / 'benchmark_summary.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Hệ thống chấm phiếu trắc nghiệm THPT 2025 tự động")
    sub = parser.add_subparsers(dest="command", required=True)

    p_grade = sub.add_parser("grade", help="Chấm 1 ảnh hoặc 1 thư mục phiếu trắc nghiệm")
    p_grade.add_argument("input", help="Đường dẫn file ảnh hoặc thư mục chứa ảnh")
    p_grade.add_argument("--out-dir", default="outputs", help="Thư mục lưu kết quả")
    p_grade.add_argument("--json", default="", help="Đường dẫn file JSON xuất ra")
    p_grade.add_argument("--csv", default="", help="Đường dẫn file CSV xuất ra")
    p_grade.add_argument("--txt", default="", help="Đường dẫn file TXT xuất ra")
    p_grade.add_argument("--no-images", action="store_true", help="Không lưu ảnh đã chấm")
    p_grade.set_defaults(func=cmd_grade)

    p_eval = sub.add_parser("eval", help="Chạy kiểm thử toàn tập dữ liệu và đánh giá độ bền")
    p_eval.add_argument(
        "--dataset",
        default=r"PhieuQG-20261201T122202Z-1-001\PhieuQG",
        help="Thư mục tập ảnh kiểm thử",
    )
    p_eval.add_argument("--out-dir", default="outputs/benchmark", help="Thư mục lưu báo cáo")
    p_eval.add_argument("--save-images", action="store_true", help="Lưu ảnh đã chấm cho toàn tập")
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
