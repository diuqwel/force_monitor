"""Desktop CSV monitor. Run: python app.py [--demo]."""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import re
import tempfile
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "force_monitor_mpl"))
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from core import (Calibration, DataError, FileMonitor, Settings, build_calibration,
                  calibration_groups, candidate_files, classify_measurement, collect_points, export_calibration,
                  export_measurement_pairs, group_measurements,
                  export_series, fingerprint, input_label, load_fit, read_series, resolve_calibration_group,
                  read_force_references, series_settings, swap_calibration_sources, write_json)
from plots import comparison_figure, linear_figure, reference_figure, signal_figure, surface_figure
from phase import build_pair, export_direction, export_pair
from viewer import SignalViewer, analysis_figures, correction_figures
from sharing import ShareControls
from plot_style import focus_axes
from diagnostic_view import DiagnosticPane


FIELDS = [
    ("phase_period_s", "順・反転の位相平均周期 [s]"),
    ("phase_trigger_column", "位相基準のCSV列番号（CH8は12列目）"),
    ("phase_threshold_v", "位相基準の立ち上がり閾値 [V]"),
    ("phase_offset_deg", "出力位相への移動角 [deg]"),
    ("phase_start_s", "位置補正の計算開始 [s]"),
    ("phase_end_s", "位置補正の計算終了 [s]: 0=末尾"),
    ("mirror_drag_sign", "位置補正時の反転側抗力の符号: +1 / -1"),
    ("mirror_lift_sign", "位置補正時の反転側揚力の符号: +1 / -1"),
    ("normal_filename_template", "順位置のファイル名: force{cp}.CSV"),
    ("mirror_filename_template", "鏡像反転位置のファイル名: force2{cp}.CSV"),
    ("repeat_marker", "繰返しの記号: {cp}を_CP番号に展開"),
    ("normal_calibration_group", "順位置の既定校正グループ名"),
    ("mirror_calibration_group", "鏡像反転位置の既定校正グループ名"),
    ("sample_rate_hz", "電圧データのサンプリング周波数 [Hz]"),
    ("strain_header_rows", "電圧CSV: ヘッダー行数"),
    ("force_header_rows", "力CSV: ヘッダー行数"),
    ("drag_column", "抗力側電圧 VD の列番号（1始まり）"),
    ("lift_column", "揚力側電圧 VL の列番号（1始まり）"),
    ("force_column", "力CSVの力の列番号（1始まり）"),
    ("calibration_samples", "校正の平均に使う先頭点数"),
    ("encoding", "文字コード: auto / cp932 / utf-8-sig"),
    ("force_scale_to_n", "力CSVのNへの換算倍率（Nなら1）"),
    ("settle_seconds", "書込完了とみなす無更新時間 [s]"),
    ("poll_seconds", "監視間隔 [s]"),
    ("fft_window", "FFT窓: hann / rectangular"),
    ("fft_points", "FFT最新点数: 0=指定区間の全点"),
    ("fft_start_s", "FFT区間の開始時刻 [s]"),
    ("fft_end_s", "FFT区間の終了時刻 [s]: 0=末尾"),
    ("max_frequency_hz", "グラフの周波数上限 [Hz]: 0=Nyquist"),
    ("auto_threshold_percent", "自動1次元切替: 加力点NRMSEの閾値 [%]"),
    ("measurement_location", "本測定の力の位置: model / gauge"),
    ("gauge_arm_mm", "ゲージまでの腕長 [mm]"),
    ("model_arm_mm", "模型中心までの腕長 [mm]"),
    ("rho_kg_m3", "密度 [kg/m³]"),
    ("velocity_m_s", "基準速度 [m/s]"),
    ("chord_m", "コード長 [m]"),
    ("span_m", "スパン長 [m]"),
]
METHODS = {"行列校正": "matrix", "1次元校正": "linear", "自動（閾値で1次元へ）": "auto"}


def natural_sort_key(name):
    return tuple((1, int(part)) if part.isdecimal() else (0, part.casefold())
                 for part in re.split(r"(\d+)", name))


def file_display_key(path):
    # Compare the folder before the filename, including a stable tie-breaker.
    return (tuple(natural_sort_key(part) for part in path.parent.parts),
            str(path.parent), natural_sort_key(path.stem), path.name.casefold(), path.name)


def analyze(root, mode, settings, stable, pending):
    result = dict(calibrations={}, series={}, states={}, errors=[], warnings=[])
    if mode == "calibration":
        for name, folder in calibration_groups(root).items():
            references = {}
            try:
                references = read_force_references(folder, settings, stable)
                points, warnings = collect_points(folder, settings, stable, force_references=references)
                cal = build_calibration(name, points, settings, warnings, force_references=references)
                result["calibrations"][name] = cal
                result["warnings"] += [name + ": " + x for x in cal.messages]
            except (OSError, ValueError) as error:
                # A malformed pair blocks this group's fit, rather than silently removing a point.
                result["errors"].append(f"{name}: {error}")
                result["calibrations"][name] = Calibration(name, [], {}, None, [str(error)], references)
    paths = candidate_files(root, mode, settings=settings)
    if mode == "measurement":
        for repeat, pair in group_measurements(paths, settings).items():
            if len(pair) < 2:
                missing = "鏡像反転位置" if "normal" in pair else "順位置"
                result["warnings"].append(f"{repeat}: {missing}のCSV待ち（既存の測定は個別表示）")
    for path in paths:
        if mode == "calibration" and path.stem.lower().endswith("f"):
            continue
        if path in pending and not settings.preview_growing:
            continue
        try:
            result["series"][path] = read_series(path, settings, allow_partial=path in pending)
            result["states"][path] = "プレビュー（書込中の可能性）" if path in pending else "安定"
        except (OSError, ValueError) as error:
            result["errors"].append(str(error))
    return result


class PlotPane:
    def __init__(self, notebook, title, app=None, names=(), renderer=None):
        self.app, self.renderer, self.names = app, renderer, list(names)
        self.frame = ttk.Frame(notebook)
        notebook.add(self.frame, text=title)
        controls = ttk.Frame(self.frame, padding=4)
        controls.pack(fill="x")
        self.group = tk.StringVar()
        if renderer:
            ttk.Label(controls, text="校正データ").pack(side="left")
            self.group_combo = ttk.Combobox(controls, textvariable=self.group, width=18, state="readonly")
            self.group_combo.pack(side="left", padx=4)
            self.group_combo.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Label(controls, text="表示する図").pack(side="left")
        self.focus = tk.StringVar(value=self.names[0] if self.names else "全体")
        self.focus_combo = ttk.Combobox(controls, textvariable=self.focus, width=24, state="readonly")
        self.focus_combo.pack(side="left", padx=4)
        self.focus_combo.bind("<<ComboboxSelected>>", lambda _: self.apply_focus())
        self.positions = []
        self.figure = Figure(figsize=(10, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, self.frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill="x")
        self.share=ShareControls(self.frame,lambda:self.figure,
            lambda:dict(title=title,calibration_group=self.group.get(),selected=self.focus.get(),axes=[dict(title=ax.get_title(),x=ax.get_xlim(),y=ax.get_ylim()) for ax in self.figure.axes if ax.get_visible()]),
            lambda:Path(app.output.get() or Path.cwd())/"shared_graphs" if app else Path.cwd()/"shared_graphs",
            app.status.set if app else lambda value:None,before=self.canvas.get_tk_widget(),canvas=self.canvas)

    def refresh(self):
        names = sorted(self.app.calibrations)
        self.group_combo.configure(values=names)
        if self.group.get() not in names:
            self.group.set(names[0] if names else "")
        cal = self.app.calibrations.get(self.group.get())
        if cal:
            self.renderer(cal, self.figure)
        else:
            self.figure.clear()
            self.figure.text(.5, .5, "Select calibration mode and a Drag/Lift folder", ha="center")
        self.redraw()

    def redraw(self):
        self.axis_names = self.names[:len(self.figure.axes)]
        if len(self.axis_names) < len(self.figure.axes):
            self.axis_names += [ax.get_title() or ax.get_ylabel() for ax in self.figure.axes[len(self.axis_names):]]
        if not self.figure.axes:
            self.focus_combo.configure(values=[])
            self.canvas.draw_idle()
            return
        self.positions = [ax.get_position().frozen() for ax in self.figure.axes]
        values = ["全体"] + self.axis_names
        self.focus_combo.configure(values=values)
        if self.focus.get() not in values:
            self.focus.set(values[1] if len(values)>1 else "全体")
        self.apply_focus()

    def apply_focus(self):
        selected = None if self.focus.get() == "全体" else self.axis_names.index(self.focus.get())
        for i, ax in enumerate(self.figure.axes):
            ax.set_visible(selected is None or i == selected)
            if selected is None and i < len(self.positions):
                ax.set_position(self.positions[i])
            elif i == selected:
                focus_axes(ax)
        self.canvas.draw_idle()


class App:
    def __init__(self, root, initial_folder=None):
        self.root = root
        self.root.title("力計測 CSVモニター | 校正・時系列・FFT")
        self.root.geometry("1390x920")
        self.settings = Settings()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.save_future = None
        self.job_revision = 0
        self.export_iterator = None
        self.export_after_id = None
        self.monitor = FileMonitor()
        self.stable_before = set()
        self.dirty = True
        self.refresh_until = 0.0
        self.running = False
        self.series = {}
        self.states = {}
        self.calibrations = {}
        self.external = {}
        self.generation = 0
        self.saved_keys = set()
        self.path_by_item = {}
        self.folder_by_item = {}
        self.mode = tk.StringVar(value="校正測定")
        self.folder = tk.StringVar(value=str(initial_folder or ""))
        self.output = tk.StringVar(value=str(Path(initial_folder) / "python_force_results") if initial_folder else "")
        self.method = tk.StringVar(value="行列校正")
        self.main_model = tk.StringVar(value="自動（命名設定で位置を判定）")
        self.normal_assignment = tk.StringVar(value="既定")
        self.mirror_assignment = tk.StringVar(value="既定")
        self.psd = tk.BooleanVar(value=False)
        self.auto_save = tk.BooleanVar(value=False)
        self.save_fft = tk.BooleanVar(value=True)
        self.summary = tk.StringVar(value="フォルダを選び、設定のサンプリング周波数とCSV列を確認してください。")
        self.status = tk.StringVar(value="待機")
        self.diagnostic_status = tk.StringVar(value="干渉・基準電圧：校正CSVを読み込んでください")
        self.config_path = Path(__file__).resolve().parent / "last_settings.json"
        if self.config_path.is_file():
            try:
                restored=Settings(**json.loads(self.config_path.read_text(encoding="utf-8")))
                restored.validate()
                self.settings=restored
                self.method.set(next(label for label,value in METHODS.items() if value==restored.model_method))
            except (OSError,ValueError,TypeError) as error:
                self.status.set("保存した設定を読み込めないため初期値を使用します: "+str(error))
        self.restore_assignments()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(250, self.tick)

    def _build_ui(self):
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="モード").grid(row=0, column=0, padx=4)
        combo = ttk.Combobox(bar, textvariable=self.mode, values=["校正測定", "本測定"], width=12, state="readonly")
        combo.grid(row=0, column=1)
        combo.bind("<<ComboboxSelected>>", lambda _: self.reset())
        ttk.Button(bar, text="入力フォルダ", command=self.choose_folder).grid(row=0, column=2, padx=4)
        ttk.Entry(bar, textvariable=self.folder).grid(row=0, column=3, sticky="ew")
        ttk.Button(bar, text="監視開始", command=self.start).grid(row=0, column=4, padx=4)
        ttk.Button(bar, text="停止", command=self.stop).grid(row=0, column=5)
        ttk.Button(bar, text="再読込", command=self.reload).grid(row=0, column=6, padx=4)
        ttk.Button(bar, text="設定", command=self.settings_dialog).grid(row=0, column=7)
        ttk.Button(bar, text="CH設定", command=self.channel_dialog).grid(row=0, column=8, padx=4)
        ttk.Label(bar, text="校正方式").grid(row=1, column=0, padx=4, pady=5)
        combo = ttk.Combobox(bar, textvariable=self.method, values=list(METHODS), width=26, state="readonly")
        combo.grid(row=1, column=1, columnspan=2, sticky="w")
        combo.bind("<<ComboboxSelected>>", lambda _: self.change_method())
        line = ttk.Frame(bar)
        line.grid(row=1, column=3, columnspan=5, sticky="ew")
        ttk.Label(line, text="本測定の適用校正").pack(side="left")
        self.model_combo = ttk.Combobox(line, textvariable=self.main_model, width=30, state="readonly")
        self.model_combo.pack(side="left", padx=4)
        self.model_combo.bind("<<ComboboxSelected>>", lambda _: self.model_changed())
        ttk.Button(line, text="校正DAT/JSONを登録", command=self.import_calibration).pack(side="left", padx=4)
        ttk.Label(bar, text="出力先").grid(row=2, column=0)
        ttk.Entry(bar, textvariable=self.output).grid(row=2, column=1, columnspan=3, sticky="ew")
        ttk.Button(bar, text="選択", command=self.choose_output).grid(row=2, column=4)
        ttk.Button(bar, text="選択データを保存", command=lambda: self.save(False)).grid(row=2, column=5, columnspan=2, padx=4)
        ttk.Button(bar, text="全安定データを保存", command=lambda: self.save(True)).grid(row=2, column=7)
        opts = ttk.Frame(bar)
        opts.grid(row=3, column=0, columnspan=8, sticky="w", pady=3)
        ttk.Checkbutton(opts, text="FFTのCSVも保存", variable=self.save_fft).pack(side="left")
        ttk.Checkbutton(opts, text="安定CSVを自動保存（グラフを含む）", variable=self.auto_save).pack(side="left", padx=10)
        ttk.Checkbutton(opts, text="PSD表示", variable=self.psd, command=self.draw_signal).pack(side="left", padx=10)
        ttk.Button(opts, text="設定を保存", command=self.save_settings).pack(side="left", padx=5)
        ttk.Button(opts, text="設定を読込", command=self.load_settings).pack(side="left")
        assignments = ttk.Frame(bar)
        assignments.grid(row=4, column=0, columnspan=8, sticky="ew", pady=3)
        ttk.Label(assignments, text="位置別の校正　順位置").pack(side="left")
        self.normal_combo = ttk.Combobox(assignments, textvariable=self.normal_assignment, state="readonly", width=28)
        self.normal_combo.pack(side="left", padx=5)
        ttk.Label(assignments, text="鏡像反転位置").pack(side="left")
        self.mirror_combo = ttk.Combobox(assignments, textvariable=self.mirror_assignment, state="readonly", width=28)
        self.mirror_combo.pack(side="left", padx=5)
        ttk.Button(assignments,text="校正を入れ替え",command=self.swap_assignments).pack(side="left",padx=4)
        ttk.Button(assignments,text="基本割当",command=self.default_assignments).pack(side="left")
        for combo in (self.normal_combo, self.mirror_combo):
            combo.bind("<<ComboboxSelected>>", lambda _: self.assignment_changed())
        bar.columnconfigure(3, weight=1)
        ttk.Label(self.root, textvariable=self.summary, padding=(10, 3), wraplength=1340).pack(fill="x")
        ttk.Label(self.root, textvariable=self.diagnostic_status, foreground="#a34d00",
                  padding=(10, 2), wraplength=1340).pack(fill="x")
        paned = ttk.Panedwindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=7)
        left = ttk.Frame(paned, width=275)
        right = ttk.Frame(paned)
        paned.add(left, weight=1)
        paned.add(right, weight=5)
        ttk.Label(left, text="電圧CSV（フォルダ別・数字順）").pack(anchor="w")
        self.files = ttk.Treeview(left, columns=("n", "state"), selectmode="browse", height=12)
        self.files.heading("#0", text="CSV")
        self.files.heading("n", text="点数")
        self.files.heading("state", text="状態")
        self.files.column("#0", width=155)
        self.files.column("n", width=55, stretch=False)
        self.files.column("state", width=100)
        scroll = ttk.Scrollbar(left, orient="vertical", command=self.files.yview)
        self.files.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.files.pack(fill="both", expand=True)
        self.files.bind("<<TreeviewSelect>>", lambda _: self.file_selected())
        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill="both", expand=True)
        self.signal_pane = SignalViewer(self.notebook, self)
        self.diagnostic_pane = DiagnosticPane(self.notebook, self)
        self.surface_pane = PlotPane(self.notebook, "校正平面（回転可能）", self,
            ("抗力の校正面", "揚力の校正面"), surface_figure)
        self.comparison_pane = PlotPane(self.notebook, "適合・残差比較", self,
            ("抗力の適合", "揚力の適合", "抗力残差", "揚力残差"), comparison_figure)
        self.linear_pane = PlotPane(self.notebook, "1次元校正・ばらつき", self,
            ("抗力の1次元校正", "揚力の1次元校正"), linear_figure)
        self.reference_pane = PlotPane(self.notebook, "加力CSV", self, ("加力の時系列",))
        metrics_frame = ttk.Frame(self.notebook)
        self.notebook.add(metrics_frame, text="校正式・数値・ログ")
        self.details = tk.Text(metrics_frame, font=("TkFixedFont", 10), wrap="none")
        self.details.pack(fill="both", expand=True)
        pairing_frame = ttk.Frame(self.notebook)
        self.notebook.add(pairing_frame, text="測定の対応表")
        self.pairing_details = tk.Text(pairing_frame, font=("TkFixedFont", 10), wrap="none")
        self.pairing_details.pack(fill="both", expand=True)
        ttk.Label(self.root, textvariable=self.status, relief="sunken", anchor="w", padding=5).pack(fill="x")

    def choose_folder(self):
        selected = filedialog.askdirectory(initialdir=self.folder.get() or None)
        if selected:
            self.folder.set(selected)
            self.output.set(str(Path(selected) / "python_force_results"))
            self.reset()
            self.reload()

    def choose_output(self):
        selected = filedialog.askdirectory(initialdir=self.output.get() or None)
        if selected:
            self.output.set(selected)

    @property
    def mode_key(self):
        return "calibration" if self.mode.get() == "校正測定" else "measurement"

    def reset(self):
        self.generation += 1
        self.monitor = FileMonitor()
        self.stable_before = set()
        self.series = {}
        self.states = {}
        self.files.delete(*self.files.get_children())
        self.path_by_item = {}
        self.folder_by_item = {}
        self.dirty = True
        self.saved_keys.clear()
        self.status.set("入力を切り替えました。監視開始または再読込で更新します。")

    def start(self):
        try:
            self.settings.validate()
            if not Path(self.folder.get()).is_dir():
                raise DataError("入力フォルダを選択してください")
            self.running = True
            self.dirty = True
            self.status.set("監視中。CSVが追加・更新されると再計算します。")
        except ValueError as error:
            messagebox.showerror("設定", str(error))

    def stop(self):
        self.running = False
        self.status.set("監視を停止しました")

    def reload(self):
        self.dirty = True
        self.refresh_until = time.monotonic() + self.settings.settle_seconds + 3 * self.settings.poll_seconds
        self.scan()

    def change_method(self):
        self.settings.model_method = METHODS[self.method.get()]
        self.generation += 1
        # Rebuild the displayed fits immediately; do not use a stale active model.
        self.calibrations = {name: build_calibration(name, cal.points, self.settings,
                              [m for m in cal.messages if "待ち" in m], force_references=cal.force_references) for name, cal in self.calibrations.items()}
        self.refresh_models()
        self.draw()
        self.dirty = True

    def tick(self):
        try:
            if self.future is not None and self.future.done():
                future, revision = self.future, self.job_revision
                self.future = None
                if revision == self.generation:
                    self.accept(future.result())
                else:
                    self.dirty = True
            if self.save_future is not None and self.save_future.done():
                future = self.save_future
                self.save_future = None
                try:
                    paths = future.result()
                    self.status.set(f"保存しました: {len(paths)}件 / {self.output.get()}")
                except Exception as error:
                    self.status.set("保存エラー: " + str(error))
                    self.saved_keys.clear()
            if self.running or self.dirty or time.monotonic() < self.refresh_until:
                self.scan()
            if (self.running or time.monotonic() < self.refresh_until) and hasattr(self, "diagnostic_pane"):
                self.diagnostic_pane.poll_force_references()
            if self.auto_save.get() and self.running and self.future is None and self.save_future is None:
                self.save(True, automatic=True)
        except Exception as error:
            self.status.set("エラー: " + str(error))
        self.root.after(max(200, int(self.settings.poll_seconds * 1000)), self.tick)

    def scan(self):
        if self.future is not None:
            return
        if not self.folder.get() or not Path(self.folder.get()).is_dir():
            self.dirty = False
            return
        try:
            files = candidate_files(self.folder.get(), self.mode_key, self.output.get() or None, self.settings)
            changed, stable, pending, deleted = self.monitor.poll(files, self.settings.settle_seconds)
            if changed or deleted or stable != self.stable_before:
                self.dirty = True
            self.stable_before = stable
            if self.dirty:
                self.settings.validate()
                self.job_revision = self.generation
                self.future = self.executor.submit(analyze, Path(self.folder.get()), self.mode_key,
                                                   Settings(**asdict(self.settings)), set(stable), set(pending))
                self.dirty = False
                self.status.set(f"読込中: {len(files)} CSV / 安定 {len(stable)} / 書込完了待ち {len(pending)}")
        except (OSError, ValueError) as error:
            self.dirty = False
            self.status.set(str(error))

    def accept(self, result):
        self.series = result["series"]
        self.states = result["states"]
        if self.mode_key == "calibration":
            self.calibrations = result["calibrations"]
        self.refresh_models()
        self.refresh_file_list()
        self.messages = result["errors"] + result["warnings"]
        self.draw()
        error_count = len(result["errors"])
        self.status.set(f"{'監視中' if self.running else '読込完了'} | 電圧CSV {len(self.series)}件 | エラー {error_count}件 | "
                        + (self.messages[0] if self.messages else "最新データを表示中"))

    def refresh_file_list(self):
        previous = self.selected_path()
        selection = self.files.selection()
        old_folders = getattr(self, "folder_by_item", {})
        previous_folder = old_folders.get(selection[0]) if selection else None
        opened = {folder: bool(self.files.item(item, "open"))
                  for item, folder in old_folders.items()}
        scroll = self.files.yview()[0]
        self.files.delete(*self.files.get_children())
        self.path_by_item = {}
        self.folder_by_item = {}
        folders = {}
        selected = None
        root = Path(self.folder.get()).resolve()
        for path in sorted(self.series, key=file_display_key):
            folder = path.parent
            if folder not in folders:
                try:
                    relative = folder.relative_to(root)
                    label = str(relative) if relative.parts else folder.name
                except ValueError:
                    label = str(folder)
                parent = self.files.insert("", "end", text=label,
                                           open=opened.get(folder, True), values=("", ""))
                folders[folder] = parent
                self.folder_by_item[parent] = folder
            item = self.files.insert(folders[folder], "end", text=path.name,
                                     values=(len(self.series[path].values), self.states[path]))
            self.path_by_item[item] = path
            if path == previous:
                selected = item
        if selected is None and previous_folder in folders:
            selected = folders[previous_folder]
        retained = selected is not None
        if not selected and self.path_by_item:
            selected = next(iter(self.path_by_item))
        if selected:
            self.files.selection_set(selected)
            self.files.focus(selected)
        if retained:
            self.files.yview_moveto(scroll)
        elif selected:
            self.files.see(selected)

    def refresh_models(self):
        names = sorted(self.calibrations)
        models = ["自動（命名設定で位置を判定）"] + names + sorted(self.external)
        self.model_combo.configure(values=models)
        if self.main_model.get() not in models:
            self.main_model.set(models[0])
        configured=[self.settings.normal_calibration_group,self.settings.mirror_calibration_group]
        files=["外部: "+str(Path(path).resolve()) for path in (self.settings.normal_calibration_file,self.settings.mirror_calibration_file) if path]
        values=list(dict.fromkeys(["既定","calib","calib2"]+configured+names+sorted(self.external)+files))
        for combo, variable in ((self.normal_combo, self.normal_assignment), (self.mirror_combo, self.mirror_assignment)):
            combo.configure(values=values)
            if variable.get() not in values:variable.set("既定")

    def restore_assignments(self):
        for role in ("normal","mirror"):
            variable=getattr(self,role+"_assignment",None)
            if variable is None:continue
            filename=getattr(self.settings,role+"_calibration_file")
            if filename:
                label="外部: "+str(Path(filename).resolve())
                try:
                    self.external[label]=load_fit(filename)
                except (OSError,ValueError,KeyError) as error:
                    self.status.set("保存した校正ファイルを読み込めません: "+str(error))
                variable.set(label)
            else:variable.set(getattr(self.settings,role+"_calibration_group"))

    def assignment_preferences(self):
        data=asdict(self.settings)
        for role in ("normal","mirror"):
            choice=getattr(self,role+"_assignment").get()
            if choice=="既定":continue
            if choice in self.external or choice.startswith("外部: "):
                data[role+"_calibration_file"]=choice.removeprefix("外部: ")
            else:
                data[role+"_calibration_group"]=choice
                data[role+"_calibration_file"]=""
        candidate=Settings(**data);candidate.validate()
        return candidate

    def assignment_changed(self):
        self.settings=self.assignment_preferences()
        self.main_model.set("自動（命名設定で位置を判定）")
        self.save_settings()
        self.model_changed()

    def swap_assignments(self):
        self.settings=swap_calibration_sources(self.assignment_preferences())
        self.restore_assignments();self.refresh_models()
        self.main_model.set("自動（命名設定で位置を判定）")
        self.save_settings();self.model_changed()

    def default_assignments(self):
        self.settings=replace(self.settings,normal_calibration_group="calib",mirror_calibration_group="calib2",
                              normal_calibration_file="",mirror_calibration_file="")
        self.restore_assignments();self.refresh_models()
        self.main_model.set("自動（命名設定で位置を判定）")
        self.save_settings();self.model_changed()

    def model_changed(self):
        self.generation += 1
        self.draw_signal()
        self.draw_pairs()
        if hasattr(self, "diagnostic_pane"):
            self.diagnostic_pane.refresh()

    def selected_path(self):
        selection = self.files.selection()
        return self.path_by_item.get(selection[0]) if selection else None

    def file_selected(self):
        if self.selected_path() is not None:
            self.draw_signal()
            if hasattr(self, "diagnostic_pane"):
                self.diagnostic_pane.follow_selected()

    def active_fit(self, path):
        settings=getattr(self,"settings",Settings())
        def compatible(fit,name):
            columns=getattr(fit,"voltage_columns",None)
            if columns and tuple(columns)!=(settings.drag_column,settings.lift_column):
                return None,"校正式の入力CHが現在の設定と異なります"
            basis = getattr(fit, "force_basis", None)
            expected = "csv_value"
            if basis is not None and basis != expected:
                return None,"校正式の力の基準が異なります。力CSVをそのまま使って再計算してください"
            return fit,name
        if self.mode_key == "calibration":
            for name, cal in self.calibrations.items():
                if path.parent.parent.name == name:
                    return compatible(cal.active, name)
            return None, "未校正"
        selected = self.main_model.get()
        if selected.startswith("自動"):
            naming = classify_measurement(path, settings)
            name = getattr(settings, naming.orientation + "_calibration_group") if naming else None
            filename=getattr(settings,naming.orientation+"_calibration_file") if naming else ""
            assignment = getattr(self, naming.orientation + "_assignment", None) if naming else None
            if assignment and assignment.get() != "既定":
                chosen = assignment.get()
                if chosen in self.external:
                    return compatible(self.external[chosen], chosen)
                if chosen.startswith("外部: "):return None,"位置別の校正ファイルを読み込めません"
                name=chosen;filename=""
            if filename:
                label="外部: "+str(Path(filename).resolve())
                return compatible(self.external[label],label) if label in self.external else (None,"位置別の校正ファイルを読み込めません")
            if name:
                matching = resolve_calibration_group(self.calibrations,name)
                if matching:
                    cal = self.calibrations[matching]
                    # Automatic assignment is confined to the same experiment tree.
                    if cal.points:
                        calibration_parent = cal.points[0].strain.path.resolve().parent.parent.parent
                        measurement_parent = path.resolve().parent
                        if measurement_parent == calibration_parent or measurement_parent.parent == calibration_parent:
                            return compatible(cal.active, matching)
            return None, "適用校正を選択してください"
        if selected in self.external:
            return compatible(self.external[selected], selected)
        cal = self.calibrations.get(selected)
        return compatible(cal.active, selected) if cal else (None, "未校正")

    def fit_origin(self, name):
        calibration = self.calibrations.get(name)
        if calibration and calibration.points:
            return str(calibration.points[0].strain.path.resolve().parent.parent)
        return name

    def correction_pair(self, path, settings=None):
        settings = settings or self.settings
        if self.mode_key != "measurement":
            raise DataError("位置補正の比較は本測定モードで表示します")
        naming = classify_measurement(path, settings)
        pair = group_measurements(self.series, settings).get(naming.repeat_id, {}) if naming else {}
        if not all(key in pair for key in ("normal", "mirror")):
            raise DataError("同じCP番号の順位置・反転位置のCSVが揃っていません")
        for source in pair.values():
            if self.states.get(source) != "安定":
                raise DataError("位置補正は両CSVの書込完了後に表示します")
        normal, mirror = pair["normal"], pair["mirror"]
        return build_pair(self.series[normal], self.active_fit(normal)[0], self.series[mirror], self.active_fit(mirror)[0], settings)

    def draw(self):
        self.draw_signal()
        self.draw_pairs()
        if hasattr(self, "diagnostic_pane"):
            self.diagnostic_pane.refresh()
        for pane in (self.surface_pane, self.comparison_pane, self.linear_pane):
            pane.refresh()
        lines = ["校正の力はすべてゲージ位置 [N]。残差は予測値 − 加力値。", "適合誤差は校正に使った点での評価です。独立検証ではありません。", ""]
        for name, calibration in self.calibrations.items():
            lines += [f"[{name}] 使用方式: {calibration.selected or '未成立'} / 校正点 {len(calibration.points)}"]
            for method, fit in calibration.fits.items():
                lines += [f"  {method}: 条件数 {fit.condition:.6g}"]
                for c, axis in enumerate(("Drag", "Lift")):
                    k = fit.matrix[c]
                    lines.append(f"    {axis} = {k[0]:.12g} VD + {k[1]:.12g} VL + {k[2]:.12g} [N]")
                    for scope, stat in fit.stats.get(axis, {}).items():
                        r2 = '-' if stat['r2'] is None else f"{stat['r2']:.6g}"
                        nr = '-' if stat['nrmse_percent'] is None else f"{stat['nrmse_percent']:.5g}%"
                        lines.append(f"      {scope:8s} n={stat['n']:3d} RMSE={stat['rmse']:.6g} N  max={stat['max_abs']:.6g} N  R²={r2}  NRMSE={nr}")
            lines += ["  " + m for m in calibration.messages] + [""]
        lines += ["--- 読込・監視ログ ---"] + getattr(self, "messages", [])
        self.details.delete("1.0", "end")
        self.details.insert("end", "\n".join(lines))

    def draw_pairs(self):
        lines = [f"順位置: {self.settings.normal_filename_template}",
                 f"鏡像反転位置: {self.settings.mirror_filename_template}",
                 f"繰返し記号: {self.settings.repeat_marker} / CPなしはbase、CP番号が同じ2測定を対応づけます。",
                 "対応表はファイルの組合せです。時刻同期・平均・符号反転は行いません。", ""]
        if self.mode_key == "measurement":
            for repeat, pair in group_measurements(self.series, self.settings).items():
                lines.append(f"[{repeat}] {'両位置のファイルあり' if len(pair)==2 else '片側のファイル待ち'}")
                for orientation, label in (("normal", "順位置"), ("mirror", "鏡像反転位置")):
                    path = pair.get(orientation)
                    if path is None:
                        lines.append(f"  {label}: 待ち")
                        continue
                    fit, model = self.active_fit(path)
                    lines.append(f"  {label}: {path.name} / {len(self.series[path].values)}点 / {self.states.get(path,'')}")
                    lines.append(f"    校正: {self.fit_origin(model)} / {fit.method if fit else '未適用'}")
                lines.append("")
        else:
            lines.append("本測定モードで位置・CP番号ごとの対応を表示します。")
        self.pairing_details.delete("1.0", "end")
        self.pairing_details.insert("end", "\n".join(lines))

    def draw_signal(self):
        path = self.selected_path()
        if path is None or path not in self.series:
            self.signal_pane.clear()
            return
        fit, name = self.active_fit(path)
        gauge = self.mode_key == "calibration"
        series = self.series[path]
        pair, pair_error = None, ""
        if not gauge:
            try:
                pair = self.correction_pair(path)
            except DataError as error:
                pair_error = str(error)
        self.signal_pane.update(series, fit, self.settings, gauge, pair, pair_error)
        if gauge:
            group_name = path.parent.parent.name
            point = next((p for p in self.calibrations.get(group_name, Calibration('', [], {}, None, [])).points
                          if p.strain.path.resolve() == path.resolve()), None)
            if point:
                reference_figure(point, self.reference_pane.figure)
            else:
                self.reference_pane.figure.clear()
                self.reference_pane.figure.text(0.5, 0.5, "Waiting for a stable force CSV pair", ha="center")
        else:
            self.reference_pane.figure.clear()
            self.reference_pane.figure.text(0.5, 0.5, "Force logger view is available in calibration mode", ha="center")
        self.reference_pane.redraw()
        effective = series_settings(series, self.settings)
        rate_source = "CSVヘッダー" if self.settings.use_header_sample_rate and series.logger_metadata.get("sample_rate_hz") else "設定値"
        self.summary.set(f"{path.name} | {len(series.values)}点 | fs={effective.sample_rate_hz:g} Hz（{rate_source}） | "
                         f"抗力入力={input_label(series,'drag')} / 揚力入力={input_label(series,'lift')} | "
                         f"適用校正: {self.fit_origin(name)} / {fit.method if fit else '未適用'} | "
                         f"力の位置: {'ゲージ（腕長補正なし）' if gauge else self.settings.measurement_location} | "
                         f"VD平均={series.values[:,0].mean():.6g} V / VL平均={series.values[:,1].mean():.6g} V | {self.states.get(path,'')}")

    def import_calibration(self):
        path = filedialog.askopenfilename(filetypes=[("校正ファイル", "*.dat *.json"), ("すべて", "*")])
        if not path:
            return
        try:
            fit = load_fit(path)
            label = "外部: " + str(Path(path).resolve())
            self.external[label] = fit
            self.refresh_models()
            self.model_changed()
            self.status.set("校正を登録しました。順位置・鏡像反転位置それぞれの適用先を選択してください。")
        except Exception as error:
            messagebox.showerror("校正読込", str(error))

    def settings_dialog(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("CSV・FFT・校正の設定")
        dialog.geometry("760x810")
        canvas = tk.Canvas(dialog, highlightthickness=0)
        scrollbar = ttk.Scrollbar(dialog, orient="vertical", command=canvas.yview)
        body = ttk.Frame(canvas, padding=12)
        body.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        variables = {}
        for i, (name, label) in enumerate(FIELDS):
            ttk.Label(body, text=label).grid(row=i, column=0, sticky="w", padx=5, pady=4)
            variable = tk.StringVar(value=str(getattr(self.settings, name)))
            ttk.Entry(body, textvariable=variable, width=22).grid(row=i, column=1, padx=8)
            variables[name] = variable
        remove_mean = tk.BooleanVar(value=self.settings.remove_mean)
        preview = tk.BooleanVar(value=self.settings.preview_growing)
        header_rate = tk.BooleanVar(value=self.settings.use_header_sample_rate)
        ttk.Checkbutton(body, text="FFT前に区間平均を除去する（時系列と保存電圧は変更しない）", variable=remove_mean).grid(row=len(FIELDS), column=0, columnspan=2, sticky="w", pady=5)
        ttk.Checkbutton(body, text="書込中のCSVも波形プレビューする（校正式は安定CSVで算出）", variable=preview).grid(row=len(FIELDS)+1, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Checkbutton(body, text="測定間隔がCSVヘッダーにある場合はファイル別に優先する", variable=header_rate).grid(row=len(FIELDS)+2, column=0, columnspan=2, sticky="w", pady=5)
        def apply():
            try:
                data = asdict(self.settings)
                for name, variable in variables.items():
                    data[name] = type(getattr(self.settings, name))(variable.get())
                data.update(remove_mean=remove_mean.get(), preview_growing=preview.get(), use_header_sample_rate=header_rate.get())
                candidate = Settings(**data)
                candidate.validate()
                self.apply_settings(candidate)
                dialog.destroy()
            except ValueError as error:
                messagebox.showerror("設定", str(error), parent=dialog)
        ttk.Button(body, text="設定を適用", command=apply).grid(row=len(FIELDS)+3, column=0, columnspan=2, pady=10)

    def apply_settings(self, candidate):
        candidate.validate()
        fields=("drag_column","lift_column","strain_header_rows","force_header_rows","force_column","calibration_samples","force_scale_to_n")
        changed=any(getattr(self.settings,k)!=getattr(candidate,k) for k in fields)
        self.settings=candidate
        if changed:
            self.settings=replace(candidate,normal_calibration_file="",mirror_calibration_file="")
            self.calibrations={}
            self.external={}
            self.mode.set("校正測定")
            folder=Path(self.folder.get())
            for parent in (folder,folder.parent):
                if parent.is_dir() and calibration_groups(parent):
                    self.folder.set(str(parent))
                    break
            self.refresh_models()
        else:
            self.calibrations={name:build_calibration(name,cal.points,candidate,force_references=cal.force_references) for name,cal in self.calibrations.items()}
        self.restore_assignments()
        self.method.set(next(label for label,value in METHODS.items() if value==candidate.model_method))
        self.reset()
        self.reload()
        if changed:self.status.set("入力CH等を変更しました。新しい設定で校正を再計算します。校正後に本測定へ切り替えてください。")

    def channel_dialog(self):
        path=self.selected_path()
        series=self.series.get(path) if path else None
        if series is None:
            messagebox.showinfo("CH設定","先にCSVを読み込んでください。列番号は「設定」からも変更できます。")
            return
        layout={int(ch):int(column) for ch,column in series.logger_metadata.get("channel_layout",{}).items()}
        if not layout:
            messagebox.showinfo("CH設定","このCSVではCH見出しが取得できません。「設定」のCSV列番号を指定してください。")
            return
        dialog=tk.Toplevel(self.root)
        dialog.title("抗力・揚力の入力CH")
        body=ttk.Frame(dialog,padding=14);body.pack(fill="both",expand=True)
        ttk.Label(body,text=f"参照CSV: {path.name}").grid(row=0,column=0,columnspan=3,sticky="w",pady=5)
        labels={f"CH{ch}（CSV {column}列目）":column for ch,column in sorted(layout.items())}
        variables={}
        for i,(role,title,column) in enumerate((("drag_column","抗力に使うCH",self.settings.drag_column),
                                               ("lift_column","揚力に使うCH",self.settings.lift_column),
                                               ("phase_trigger_column","位相基準に使うCH",self.settings.phase_trigger_column)),1):
            ttk.Label(body,text=title).grid(row=i,column=0,sticky="w",padx=6,pady=8)
            variable=tk.StringVar(value=next((label for label,col in labels.items() if col==column),""))
            ttk.Combobox(body,textvariable=variable,values=list(labels),state="readonly",width=29).grid(row=i,column=1,columnspan=2)
            variables[role]=variable
        def swap():
            drag,lift=variables["drag_column"].get(),variables["lift_column"].get()
            variables["drag_column"].set(lift);variables["lift_column"].set(drag)
        ttk.Button(body,text="抗力と揚力を入れ替え",command=swap).grid(row=4,column=0,columnspan=3,pady=8)
        ttk.Label(body,text="変更は校正と本測定の両方に適用します。\n抗力・揚力のCH変更後は以前の校正式を解除し、校正モードで再計算します。",wraplength=440).grid(row=5,column=0,columnspan=3,pady=8)
        def apply():
            try:
                if any(v.get() not in labels for v in variables.values()):raise ValueError("各用途のCHを選択してください")
                candidate=replace(self.settings,**{key:labels[v.get()] for key,v in variables.items()})
                self.apply_settings(candidate)
                self.save_settings()
                dialog.destroy()
            except ValueError as error:messagebox.showerror("CH設定",str(error),parent=dialog)
        ttk.Button(body,text="適用して再読込",command=apply).grid(row=6,column=0,columnspan=3,pady=10)

    def save_settings(self):
        try:
            self.settings.validate()
            write_json(self.config_path, asdict(self.settings))
            self.status.set("設定を保存しました")
        except Exception as error:
            messagebox.showerror("設定保存", str(error))

    def load_settings(self):
        path = filedialog.askopenfilename(initialdir=Path(__file__).parent, filetypes=[("設定JSON", "*.json")])
        if path:
            try:
                settings = Settings(**json.loads(Path(path).read_text(encoding="utf-8")))
                settings.validate()
                self.apply_settings(settings)
            except Exception as error:
                messagebox.showerror("設定読込", str(error))

    def save(self, all_files, automatic=False):
        if self.save_future is not None:
            if not automatic:
                self.status.set("保存処理中です")
            return
        if not self.output.get():
            if not automatic:
                messagebox.showerror("保存", "出力先を選択してください")
            return
        output = Path(self.output.get()).resolve()
        source_root = Path(self.folder.get()).resolve()
        if output == source_root or output in source_root.parents:
            if not automatic:
                messagebox.showerror("保存", "入力フォルダと別の出力先または専用の子フォルダを指定してください")
            return
        if self.future is not None or self.dirty:
            if not automatic:
                self.status.set("再計算の完了後に保存してください")
            return
        paths = list(self.series) if all_files else [self.selected_path()]
        settings = Settings(**asdict(self.settings))
        gauge = self.mode_key == "calibration"
        tasks, keys = [], []
        for path in paths:
            if path is None or path not in self.series:
                continue
            series = self.series[path]
            if self.states.get(path) != "安定":
                continue
            fit, name = self.active_fit(path)
            fit_key = tuple(fit.matrix.ravel()) if fit else ()
            key = (str(path), series.sha256, fit_key, json.dumps(asdict(settings), sort_keys=True), self.save_fft.get())
            if automatic and key in self.saved_keys:
                continue
            try:
                relative = path.relative_to(source_root)
            except ValueError:
                relative = Path(path.name)
            tasks.append((series, fit, output / self.mode_key / "signals" / relative.parent / path.stem, gauge, self.fit_origin(name)))
            keys.append(key)
        calibrations = list(self.calibrations.values()) if gauge else []
        if automatic and not tasks:
            return
        if not tasks and not calibrations:
            if not automatic:
                self.status.set("保存できる安定データがありません。書込完了を待って再読込してください。")
            return
        self.saved_keys.update(keys)
        save_fft = self.save_fft.get()
        pair_paths_snapshot = list(self.series) if not gauge else []
        pair_models = {p: self.fit_origin(self.active_fit(p)[1]) for p in pair_paths_snapshot}
        pair_counts = {p: len(self.series[p].values) for p in pair_paths_snapshot}
        pair_states = dict(self.states)
        corrections = {}
        if not gauge:
            for series, *_ in tasks:
                try:
                    pair = self.correction_pair(series.path, settings)
                    corrections[pair.repeat] = pair
                except DataError:
                    pass
        def export_job():
            saved = []
            for calibration in calibrations:
                if not calibration.active:
                    continue
                for point in calibration.points:
                    if fingerprint(point.strain.path) != point.strain.signature or fingerprint(point.force.path) != point.force.signature:
                        raise DataError("校正元CSVが更新されました。再読込後に保存してください")
                directory = output / "calibration" / "fits" / calibration.name
                export_calibration(calibration, directory, settings)
                # Plot rendering is run on the main thread below; this job handles CSV/JSON I/O.
                saved.append(str(directory))
            for series, fit, directory, is_gauge, name in tasks:
                if fingerprint(series.path) != series.signature:
                    raise DataError(f"{series.path.name}が更新されました。再読込後に保存してください")
                export_series(series, fit, directory, settings, is_gauge, name, save_fft)
                if not is_gauge:export_direction(series,fit,settings,directory)
                saved.append(str(directory))
            if not gauge:
                export_measurement_pairs(pair_paths_snapshot, output / "measurement", settings, pair_models, pair_counts, pair_states)
                for repeat, pair in corrections.items():
                    for direction in (pair.normal, pair.mirror):
                        if fingerprint(direction.series.path) != direction.series.signature:
                            raise DataError("補正元CSVが変更されました。再読込してください")
                    export_pair(pair, output / "measurement" / "corrections" / repeat)
            return saved
        def figure_jobs():
            for cal in calibrations:
                if not cal.active:
                    continue
                directory = output / "calibration" / "fits" / cal.name
                for name, function in (("calibration_planes", surface_figure), ("calibration_residuals", comparison_figure), ("calibration_linear", linear_figure)):
                    yield directory, name, lambda cal=cal, function=function: function(cal)
            for series, fit, directory, is_gauge, name in tasks:
                yield directory, "timeseries_fft", lambda series=series, fit=fit, is_gauge=is_gauge: signal_figure(series, fit, settings, is_gauge)
                for filename,fig in analysis_figures(series,fit,settings,is_gauge):
                    yield directory,filename,lambda fig=fig:fig
            for repeat, pair in corrections.items():
                for key,fig in correction_figures(pair):
                    yield output / "measurement" / "corrections" / repeat, key, lambda fig=fig:fig
        # Render one figure per event-loop iteration to keep long exports responsive.
        completion = Future()
        self.save_future = completion
        jobs = iter(figure_jobs())
        self.export_iterator = jobs
        def next_figure():
            if completion.cancelled():
                return
            try:
                directory, name, render = next(jobs)
                directory.mkdir(parents=True, exist_ok=True)
                fig = render()
                fig.savefig(directory / (name + ".png"), dpi=140)
                fig.savefig(directory / (name + ".svg"))
                fig.clear()
                self.export_after_id = self.root.after(10, next_figure)
            except StopIteration:
                self.export_iterator = None
                future = self.executor.submit(export_job)
                def finish(saved):
                    try:
                        completion.set_result(saved.result())
                    except Exception as error:
                        completion.set_exception(error)
                future.add_done_callback(finish)
            except Exception as error:
                self.export_iterator = None
                completion.set_exception(error)
        self.status.set("グラフ・CSV・校正式を保存中です…")
        self.export_after_id = self.root.after(10, next_figure)

    def close(self):
        self.running = False
        if self.export_after_id:
            self.root.after_cancel(self.export_after_id)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="CSV folder monitor for force calibration and FFT")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    if args.demo:
        from demo import generate_demo
        folder = Path(__file__).resolve().parent / "demo_data"
        generate_demo(folder)
    root = tk.Tk()
    app = App(root, folder)
    if folder:
        app.start()
    root.mainloop()


if __name__ == "__main__":
    main()
