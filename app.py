"""Ứng dụng giao diện Desktop Tkinter hỗ trợ chấm đơn lẻ và chấm hàng loạt phiếu trắc nghiệm THPT 2025 (Thuần CV)."""

from __future__ import annotations

import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from omr.pipeline import (
    OMRPipeline,
    export_results_csv,
    export_results_json,
    export_results_txt,
)
from omr.preprocessing import load_image_unicode, save_image_unicode
from omr.template import FC_LABELS, TF_LABELS, TF_SUB_LABELS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class OMRDesktopApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("HỆ THỐNG CHẤM PHIẾU TRẮC NGHIỆM THPT")
        self.root.geometry("1280x800")
        self.root.minsize(980, 660)

        self.pipeline = OMRPipeline()
        self.items: List[Dict[str, Any]] = []
        self.active_idx: int = 0
        self.view_mode = tk.StringVar(value="graded")
        self.filter_mode = tk.StringVar(value="all")
        self.status_text = tk.StringVar(value="Sẵn sàng. Chọn ảnh phiếu lẻ hoặc chọn thư mục để chấm hàng loạt.")
        self.batch_stats_text = tk.StringVar(value="")
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._worker_queue: queue.Queue[tuple] = queue.Queue()
        self._cancel_event = threading.Event()
        self._is_busy = False
        self._batch_start_t: float = 0.0
        self._batch_total: int = 0

        self._build_ui()
        self.root.after(80, self._poll_queue)

    def _build_ui(self) -> None:
        # Thanh công cụ phía trên (chọn lẻ, chấm hàng loạt theo thư mục, dừng, lưu kết quả)
        bar = ttk.Frame(self.root, padding=(10, 8))
        bar.pack(fill=tk.X)

        self.btn_files = ttk.Button(bar, text="Chọn ảnh phiếu...", command=self._on_pick_files)
        self.btn_files.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_folder = ttk.Button(bar, text="Chấm hàng loạt (Thư mục)...", command=self._on_pick_folder)
        self.btn_folder.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_stop = ttk.Button(bar, text="Dừng", command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        self.btn_save_batch = ttk.Button(
            bar, text="Lưu trọn bộ hàng loạt...", command=self._on_export_batch_all, state=tk.DISABLED
        )
        self.btn_save_batch.pack(side=tk.LEFT, padx=(6, 6))

        self.btn_save_json = ttk.Button(
            bar, text="Lưu JSON", command=lambda: self._on_export("json"), state=tk.DISABLED
        )
        self.btn_save_json.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_save_csv = ttk.Button(
            bar, text="Lưu CSV", command=lambda: self._on_export("csv"), state=tk.DISABLED
        )
        self.btn_save_csv.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_save_txt = ttk.Button(
            bar, text="Lưu TXT", command=lambda: self._on_export("txt"), state=tk.DISABLED
        )
        self.btn_save_txt.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_save_img = ttk.Button(
            bar, text="Lưu ảnh đang xem", command=self._on_save_image, state=tk.DISABLED
        )
        self.btn_save_img.pack(side=tk.LEFT)

        ttk.Separator(self.root, orient=tk.HORIZONTAL).pack(fill=tk.X)

        # Khu vực chia đôi chính (trái: xem ảnh, phải: danh sách hàng loạt + chi tiết)
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        # Khung bên trái: Xem trước ảnh phiếu
        left = ttk.Frame(paned, padding=4)
        paned.add(left, weight=5)

        view_ctrl = ttk.Frame(left)
        view_ctrl.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(view_ctrl, text="Hiển thị:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(
            view_ctrl, text="Ảnh đã chấm (đánh dấu)", variable=self.view_mode, value="graded", command=self._refresh_image
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(
            view_ctrl, text="Ảnh gốc", variable=self.view_mode, value="original", command=self._refresh_image
        ).pack(side=tk.LEFT)

        self.btn_next = ttk.Button(view_ctrl, text="Sau ▶", width=7, command=lambda: self._step_item(1), state=tk.DISABLED)
        self.btn_next.pack(side=tk.RIGHT, padx=(4, 0))
        self.btn_prev = ttk.Button(view_ctrl, text="◀ Trước", width=8, command=lambda: self._step_item(-1), state=tk.DISABLED)
        self.btn_prev.pack(side=tk.RIGHT)

        self.img_label = ttk.Label(left, text="Chưa có hình ảnh", anchor=tk.CENTER, relief=tk.SUNKEN)
        self.img_label.pack(fill=tk.BOTH, expand=True)
        self.img_label.bind("<Configure>", lambda _e: self._refresh_image())

        # Khung bên phải: Bảng danh sách hàng loạt + Tóm tắt + Các tab chi tiết
        right = ttk.Frame(paned, padding=4)
        paned.add(right, weight=6)

        # Bảng danh sách phiếu hàng loạt (tự hiện khi chấm từ 2 ảnh trở lên)
        self.batch_frame = ttk.LabelFrame(right, text="Danh sách chấm hàng loạt", padding=6)

        batch_top = ttk.Frame(self.batch_frame)
        batch_top.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(batch_top, textvariable=self.batch_stats_text, font=("Segoe UI", 9, "bold"), foreground="#1e3a8a").pack(
            side=tk.LEFT
        )

        flt_bar = ttk.Frame(self.batch_frame)
        flt_bar.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(flt_bar, text="Lọc:").pack(side=tk.LEFT, padx=(0, 6))
        for val, lbl in [
            ("all", "Tất cả"),
            ("ok", "Hợp lệ (OK)"),
            ("warn", "Có cảnh báo"),
            ("err", "Bị lỗi"),
        ]:
            ttk.Radiobutton(
                flt_bar, text=lbl, variable=self.filter_mode, value=val, command=self._refresh_batch_tree
            ).pack(side=tk.LEFT, padx=(0, 10))

        tree_wrap = ttk.Frame(self.batch_frame)
        tree_wrap.pack(fill=tk.X, expand=False)
        cols = ("idx", "file", "sbd", "mdt", "p1", "p2", "p3", "status")
        self.tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", height=6)
        headings = [
            ("idx", "#", 38),
            ("file", "Tên tệp", 175),
            ("sbd", "SBD", 72),
            ("mdt", "Mã đề", 56),
            ("p1", "P.I", 52),
            ("p2", "P.II", 52),
            ("p3", "P.III", 46),
            ("status", "Trạng thái", 110),
        ]
        for cid, title, width in headings:
            self.tree.heading(cid, text=title)
            self.tree.column(cid, width=width, anchor=tk.CENTER if cid != "file" else tk.W)

        tree_ys = ttk.Scrollbar(tree_wrap, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_ys.set)
        self.tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tree_ys.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # Hộp thông tin tóm tắt & cảnh báo của phiếu đang xem
        self.summary_frame = ttk.LabelFrame(right, text="Thông tin phiếu đang xem", padding=8)
        self.summary_frame.pack(fill=tk.X, pady=(0, 6))
        summary = self.summary_frame

        self.lbl_summary = ttk.Label(
            summary,
            text="SBD: —   |   Mã đề: —   |   Phần I: —   |   Phần II: —   |   Phần III: —",
            font=("Segoe UI", 10, "bold"),
        )
        self.lbl_summary.pack(anchor=tk.W)

        self.lbl_diag = ttk.Label(summary, text="", foreground="#444444")
        self.lbl_diag.pack(anchor=tk.W, pady=(3, 0))

        self.txt_alerts = tk.Text(summary, height=3, wrap=tk.WORD, bg="#fffbeb", fg="#7c2d12", relief=tk.FLAT, font=("Segoe UI", 9))
        self.txt_alerts.pack(fill=tk.X, pady=(6, 0))
        self.txt_alerts.configure(state=tk.DISABLED)

        # Các tab hiển thị chi tiết đáp án và JSON
        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.txt_p1 = self._make_tab_text("Phần I (Nhiều lựa chọn)")
        self.txt_p2 = self._make_tab_text("Phần II (Đúng / Sai)")
        self.txt_p3 = self._make_tab_text("Phần III (Trả lời ngắn)")
        self.txt_json = self._make_tab_text("JSON (phiếu đang xem)")

        # Thanh trạng thái & thanh tiến độ chấm hàng loạt ở phía dưới cùng
        status_bar = ttk.Frame(self.root, padding=(10, 5))
        status_bar.pack(fill=tk.X)
        ttk.Label(status_bar, textvariable=self.status_text).pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(status_bar, orient=tk.HORIZONTAL, length=240, mode="determinate")
        self.progress.pack(side=tk.RIGHT, padx=(10, 0))

    def _make_tab_text(self, title: str) -> tk.Text:
        frame = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(frame, text=title)
        txt = tk.Text(frame, wrap=tk.NONE, font=("Consolas", 10), bg="#ffffff", relief=tk.FLAT)
        ys = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=txt.yview)
        xs = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=txt.xview)
        txt.configure(yscrollcommand=ys.set, xscrollcommand=xs.set, state=tk.DISABLED)
        txt.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return txt

    def _set_busy(self, busy: bool) -> None:
        self._is_busy = busy
        state_in = tk.DISABLED if busy else tk.NORMAL
        self.btn_files.configure(state=state_in)
        self.btn_folder.configure(state=state_in)
        self.btn_stop.configure(state=tk.NORMAL if busy else tk.DISABLED)
        has_items = (not busy) and (len(self.items) > 0)
        for btn in (self.btn_save_batch, self.btn_save_json, self.btn_save_csv, self.btn_save_txt, self.btn_save_img):
            btn.configure(state=tk.NORMAL if has_items else tk.DISABLED)
        nav_state = tk.NORMAL if (len(self.items) > 1 and not busy) else tk.DISABLED
        self.btn_prev.configure(state=nav_state)
        self.btn_next.configure(state=nav_state)

    def _on_pick_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Chọn 1 hoặc nhiều ảnh phiếu trả lời trắc nghiệm",
            filetypes=[("Hình ảnh phiếu", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("Tất cả", "*.*")],
        )
        if paths:
            self._start_grading([Path(p) for p in paths])

    def _on_pick_folder(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục chứa phiếu trả lời trắc nghiệm để chấm hàng loạt")
        if not folder:
            return
        folder_p = Path(folder)
        paths = sorted(p for p in folder_p.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            messagebox.showwarning(
                "Không có ảnh hợp lệ",
                f"Thư mục đã chọn không chứa tệp ảnh nào (.jpg, .png, .bmp...):\n{folder}",
            )
            return
        self._start_grading(paths)

    def _on_stop(self) -> None:
        if self._is_busy:
            self._cancel_event.set()
            self.status_text.set("Đang dừng sau khi hoàn tất phiếu hiện tại...")

    @staticmethod
    def _encode_jpg_bytes(bgr: Optional[np.ndarray]) -> Optional[bytes]:
        if bgr is None:
            return None
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return buf.tobytes() if ok else None

    @staticmethod
    def _decode_jpg_bytes(data: Optional[bytes]) -> Optional[np.ndarray]:
        if not data:
            return None
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def _start_grading(self, paths: List[Path]) -> None:
        if self._is_busy:
            return
        self._cancel_event.clear()
        self.items = []
        self.active_idx = 0
        self.filter_mode.set("all")
        self._batch_start_t = time.time()
        self._batch_total = len(paths)
        self.progress.configure(maximum=max(1, len(paths)), value=0)
        self._refresh_batch_tree()
        self._set_busy(True)
        self.status_text.set(f"Đang bắt đầu chấm {len(paths)} phiếu...")

        def worker() -> None:
            for i, p in enumerate(paths, 1):
                if self._cancel_event.is_set():
                    break
                self._worker_queue.put(("progress", i, len(paths), p.name))
                try:
                    orig_bgr = load_image_unicode(p)
                except Exception as exc:
                    rep_rec = {
                        "org": str(p),
                        "out": "",
                        "warn": "",
                        "err": [str(exc)],
                        "res": {
                            "fc": {str(q): [] for q in range(1, 41)},
                            "tf": {str(q): [] for q in range(1, 33)},
                            "dg": {str(q): "" for q in range(1, 7)},
                        },
                        "sbd": "",
                        "mdt": "",
                    }
                    self._worker_queue.put((
                        "item",
                        {
                            "filename": p.name,
                            "org_path": str(p),
                            "record": rep_rec,
                            "graded_jpg": None,
                            "meta": {},
                        },
                    ))
                    continue

                rep = self.pipeline.process_array(orig_bgr, org_path=str(p), save_annotated=False)
                al = rep.alignment
                ex = rep.extraction
                item_dict = {
                    "filename": p.name,
                    "org_path": str(p),
                    "record": rep.record,
                    "graded_jpg": self._encode_jpg_bytes(rep.annotated_image),
                    "meta": {
                        "variant": al.template_variant if al else "unknown",
                        "sift": al.sift_inliers if al else 0,
                        "fid": al.fiducial_inliers if al else 0,
                        "rot": round(al.rotation_deg, 1) if al else 0.0,
                        "thresh": round(ex.adaptive_threshold, 1) if ex else 0.0,
                        "dg_notes": dict(ex.dg_notes) if ex else {},
                        "n_pos_warn": (
                            len(ex.multi_mark_items) + len(ex.ambiguous_items) + len(ex.unreadable_items)
                        )
                        if ex
                        else 0,
                    },
                }
                self._worker_queue.put(("item", item_dict))
            self._worker_queue.put(("done", self._cancel_event.is_set()))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        got_item = False
        try:
            while True:
                msg = self._worker_queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, i, total, name = msg
                    dt = time.time() - self._batch_start_t
                    self.status_text.set(f"Đang chấm [{i}/{total}]: {name}  ({dt:.1f}s)")
                elif kind == "item":
                    _, item_dict = msg
                    self.items.append(item_dict)
                    self.progress.configure(value=len(self.items))
                    got_item = True
                elif kind == "done":
                    _, was_cancelled = msg
                    self._on_grading_done(was_cancelled)
        except queue.Empty:
            pass

        if got_item:
            self._update_batch_stats()
            self._refresh_batch_tree()
            if len(self.items) == 1:
                self.active_idx = 0
                self._refresh_active_details()

        self.root.after(80, self._poll_queue)

    def _update_batch_stats(self) -> None:
        total = len(self.items)
        err_n = sum(1 for it in self.items if it["record"]["err"])
        ok_recs = [it for it in self.items if not it["record"]["err"]]
        warn_n = sum(1 for it in ok_recs if it["record"]["warn"])
        clean_n = len(ok_recs) - warn_n
        dt = time.time() - self._batch_start_t if self._batch_start_t > 0 else 0.0
        self.batch_stats_text.set(
            f"Đã chấm: {total}/{self._batch_total}  |  OK: {clean_n}  |  Cảnh báo: {warn_n}  |  Lỗi: {err_n}  |  {dt:.1f}s"
        )

    def _on_grading_done(self, was_cancelled: bool) -> None:
        self._set_busy(False)
        self._update_batch_stats()
        self._refresh_batch_tree()
        if self.items:
            if self.active_idx >= len(self.items):
                self.active_idx = 0
            self._refresh_active_details()

        dt = time.time() - self._batch_start_t
        ok_n = sum(1 for it in self.items if not it["record"]["err"])
        err_n = len(self.items) - ok_n
        avg_s = dt / max(len(self.items), 1)
        prefix = "Đã dừng theo yêu cầu" if was_cancelled else "Hoàn tất chấm hàng loạt"
        self.status_text.set(
            f"{prefix}: {len(self.items)}/{self._batch_total} phiếu (Hợp lệ: {ok_n}, Lỗi: {err_n}) trong {dt:.1f}s ({avg_s:.2f}s/ảnh)."
        )

    def _item_matches_filter(self, it: Dict[str, Any]) -> bool:
        mode = self.filter_mode.get()
        rec = it["record"]
        if mode == "all":
            return True
        if mode == "err":
            return bool(rec["err"])
        if mode == "warn":
            return (not rec["err"]) and bool(rec["warn"])
        if mode == "ok":
            return (not rec["err"]) and (not rec["warn"])
        return True

    def _refresh_batch_tree(self) -> None:
        for row in self.tree.get_children():
            self.tree.delete(row)

        if self._batch_total > 1 or len(self.items) > 1:
            if not self.batch_frame.winfo_ismapped():
                self.batch_frame.pack(fill=tk.X, pady=(0, 6), before=self.summary_frame)
        else:
            if self.batch_frame.winfo_ismapped():
                self.batch_frame.pack_forget()

        shown_ids: List[str] = []
        for idx, it in enumerate(self.items):
            if not self._item_matches_filter(it):
                continue
            rec = it["record"]
            res = rec["res"]
            p1_n = sum(1 for v in res["fc"].values() if v)
            p2_n = sum(1 for v in res["tf"].values() if v)
            p3_n = sum(1 for v in res["dg"].values() if v)
            n_pos = it.get("meta", {}).get("n_pos_warn", 0)
            st = (
                "LỖI"
                if rec["err"]
                else (
                    f"CB ({n_pos} vị trí)"
                    if n_pos
                    else ("CẢNH BÁO" if rec["warn"] else "OK")
                )
            )
            iid = str(idx)
            shown_ids.append(iid)
            self.tree.insert(
                "",
                tk.END,
                iid=iid,
                values=(
                    idx + 1,
                    it["filename"],
                    rec["sbd"] or "—",
                    rec["mdt"] or "—",
                    f"{p1_n}/40",
                    f"{p2_n}/32",
                    f"{p3_n}/6",
                    st,
                ),
            )

        if str(self.active_idx) in shown_ids:
            self.tree.selection_set(str(self.active_idx))
            self.tree.see(str(self.active_idx))
        elif shown_ids:
            self.active_idx = int(shown_ids[0])
            self.tree.selection_set(shown_ids[0])
            self._refresh_active_details()

    def _step_item(self, delta: int) -> None:
        children = list(self.tree.get_children())
        if not children:
            return
        cur = str(self.active_idx)
        pos = children.index(cur) if cur in children else 0
        nxt = max(0, min(len(children) - 1, pos + delta))
        nxt_iid = children[nxt]
        self.active_idx = int(nxt_iid)
        self.tree.selection_set(nxt_iid)
        self.tree.see(nxt_iid)
        self._refresh_active_details()

    def _on_tree_select(self, _event: Any) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if idx != self.active_idx:
            self.active_idx = idx
            self._refresh_active_details()

    def _refresh_active_details(self) -> None:
        if not self.items or self.active_idx >= len(self.items):
            return
        it = self.items[self.active_idx]
        rec = it["record"]
        res = rec["res"]

        p1_n = sum(1 for v in res["fc"].values() if v)
        p2_n = sum(1 for v in res["tf"].values() if v)
        p3_n = sum(1 for v in res["dg"].values() if v)
        self.lbl_summary.configure(
            text=f"[{self.active_idx + 1}/{len(self.items)}] {it['filename']}   |   SBD: {rec['sbd'] or 'Trống'}   |   Mã đề: {rec['mdt'] or 'Trống'}   |   P.I: {p1_n}/40   P.II: {p2_n}/32   P.III: {p3_n}/6"
        )

        meta = it.get("meta") or {}
        if meta:
            fid_max = 31 if meta.get("variant") == "square_marker_2025" else 58
            self.lbl_diag.configure(
                text=f"Mẫu: {meta.get('variant')} | SIFT: {meta.get('sift')} | Định vị: {meta.get('fid')}/{fid_max} | Góc xoay: {meta.get('rot')}° | Ngưỡng tô: {meta.get('thresh')}"
            )
        else:
            self.lbl_diag.configure(text="")

        # Hộp hiển thị lỗi và cảnh báo
        alert_lines: List[str] = []
        for e in rec.get("err", []):
            alert_lines.append(f"[LỖI] {e}")
        if rec.get("warn"):
            for w in rec["warn"].split(" | "):
                alert_lines.append(f"[CẢNH BÁO] {w}")

        self.txt_alerts.configure(state=tk.NORMAL)
        self.txt_alerts.delete("1.0", tk.END)
        if alert_lines:
            self.txt_alerts.configure(bg="#fef2f2" if rec.get("err") else "#fffbeb")
            self.txt_alerts.insert("1.0", "\n".join(alert_lines))
        else:
            self.txt_alerts.configure(bg="#ecfdf5")
            self.txt_alerts.insert("1.0", "Không phát hiện lỗi hay cảnh báo nào.")
        self.txt_alerts.configure(state=tk.DISABLED)

        # Tab Phần I (40 câu nhiều lựa chọn)
        p1_lines: List[str] = []
        for row in range(10):
            cells = []
            for col in range(4):
                q = col * 10 + row + 1
                vals = res["fc"].get(str(q), [])
                ans = "/".join(FC_LABELS[i] for i in vals if 0 <= i < 4) or "-"
                cells.append(f"Câu {q:2d}: {ans:<10s}")
            p1_lines.append("  |  ".join(cells))
        self._set_text(self.txt_p1, "\n".join(p1_lines))

        # Tab Phần II (8 câu Đúng / Sai)
        p2_lines: List[str] = []
        for q in range(1, 9):
            subs = []
            for s_idx, sub in enumerate(TF_SUB_LABELS):
                ik = str((q - 1) * 4 + s_idx + 1)
                vals = res["tf"].get(ik, [])
                ans = "/".join(TF_LABELS[i] for i in vals if 0 <= i < 2) or "-"
                subs.append(f"{sub}) {ans:<14s}")
            p2_lines.append(f"Câu {q}:   " + "  ".join(subs))
        self._set_text(self.txt_p2, "\n".join(p2_lines))

        # Tab Phần III (6 câu trả lời ngắn)
        dg_notes = it.get("meta", {}).get("dg_notes") or {}
        p3_lines: List[str] = []
        for q in range(1, 7):
            qk = str(q)
            val = res["dg"].get(qk, "") or "(Chưa tô)"
            note = dg_notes.get(qk, "")
            warn_str = f"   [! {note}]" if note else ""
            p3_lines.append(f"Câu {q}:  {val:<12s}{warn_str}")
        self._set_text(self.txt_p3, "\n".join(p3_lines))

        # Tab JSON: hiển thị bản ghi của phiếu đang xem để mượt kể cả khi chấm hàng trăm phiếu
        json_header = f"// Đang xem phiếu {self.active_idx + 1}/{len(self.items)} (bấm 'Lưu JSON' hoặc 'Lưu trọn bộ hàng loạt' để xuất tất cả {len(self.items)} phiếu)\n"
        self._set_text(self.txt_json, json_header + json.dumps(rec, ensure_ascii=False, indent=2))
        self._refresh_image()

    @staticmethod
    def _set_text(widget: tk.Text, content: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert("1.0", content)
        widget.configure(state=tk.DISABLED)

    def _load_active_bgr(self) -> Optional[np.ndarray]:
        if not self.items or self.active_idx >= len(self.items):
            return None
        it = self.items[self.active_idx]
        if self.view_mode.get() == "graded":
            return self._decode_jpg_bytes(it.get("graded_jpg"))
        try:
            return load_image_unicode(it["org_path"])
        except Exception:
            return None

    def _refresh_image(self) -> None:
        if not self.items:
            return
        bgr = self._load_active_bgr()
        if bgr is None:
            self.img_label.configure(image="", text="Không có hình ảnh để hiển thị")
            self._photo_ref = None
            return

        cw = max(self.img_label.winfo_width() - 12, 320)
        ch = max(self.img_label.winfo_height() - 12, 420)
        ih, iw = bgr.shape[:2]
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))

        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        self.img_label.configure(image=self._photo_ref, text="")

    def _on_export_batch_all(self) -> None:
        """Xuất trọn bộ kết quả hàng loạt: output.json, results.csv, report.txt và tất cả ảnh đã chấm."""
        if not self.items:
            return
        out_dir_str = filedialog.askdirectory(title="Chọn thư mục lưu trọn bộ kết quả chấm hàng loạt")
        if not out_dir_str:
            return
        out_dir = Path(out_dir_str)
        img_dir = out_dir / "graded_images"
        img_dir.mkdir(parents=True, exist_ok=True)

        export_recs: List[Dict[str, Any]] = []
        saved_imgs = 0
        for it in self.items:
            rec_copy = dict(it["record"])
            jpg_bytes = it.get("graded_jpg")
            if jpg_bytes:
                img_out = img_dir / f"graded_{Path(it['filename']).stem}.jpg"
                img_out.write_bytes(jpg_bytes)
                rec_copy["out"] = str(img_out)
                saved_imgs += 1
            export_recs.append(rec_copy)

        json_p = out_dir / "output.json"
        csv_p = out_dir / "results.csv"
        txt_p = out_dir / "report.txt"
        export_results_json(export_recs, json_p)
        export_results_csv(export_recs, csv_p)
        export_results_txt(export_recs, txt_p)

        messagebox.showinfo(
            "Lưu trọn bộ thành công",
            f"Đã xuất kết quả cho {len(export_recs)} phiếu tại:\n{out_dir}\n\n"
            f"- JSON: output.json\n"
            f"- CSV : results.csv\n"
            f"- TXT : report.txt\n"
            f"- Ảnh đã chấm: graded_images/ ({saved_imgs} ảnh)",
        )

    def _on_export(self, fmt: str) -> None:
        if not self.items:
            return
        exts = {
            "json": ("output.json", [("JSON files", "*.json")]),
            "csv": ("results.csv", [("CSV files", "*.csv")]),
            "txt": ("report.txt", [("Text files", "*.txt")]),
        }
        default_name, ftypes = exts[fmt]
        save_path = filedialog.asksaveasfilename(
            title=f"Lưu kết quả {fmt.upper()} ({len(self.items)} phiếu)",
            initialfile=default_name,
            filetypes=ftypes,
        )
        if not save_path:
            return
        recs = [it["record"] for it in self.items]
        if fmt == "json":
            export_results_json(recs, save_path)
        elif fmt == "csv":
            export_results_csv(recs, save_path)
        else:
            export_results_txt(recs, save_path)
        messagebox.showinfo("Thành công", f"Đã lưu kết quả ({len(recs)} phiếu) tại:\n{save_path}")

    def _on_save_image(self) -> None:
        if not self.items:
            return
        it = self.items[self.active_idx]
        bgr = self._decode_jpg_bytes(it.get("graded_jpg"))
        if bgr is None:
            messagebox.showwarning("Thông báo", "Phiếu này không có ảnh đã chấm.")
            return
        default_name = f"graded_{Path(it['filename']).stem}.jpg"
        save_path = filedialog.asksaveasfilename(
            title="Lưu ảnh đã chấm",
            initialfile=default_name,
            filetypes=[("JPEG image", "*.jpg"), ("PNG image", "*.png")],
        )
        if not save_path:
            return
        save_image_unicode(save_path, bgr)
        messagebox.showinfo("Thành công", f"Đã lưu ảnh đã chấm tại:\n{save_path}")


def main() -> None:
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    OMRDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
