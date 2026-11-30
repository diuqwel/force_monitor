"""A single-plot live view of cross-talk, fixed BAL references and zero returns."""
from dataclasses import asdict
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from core import DataError, FileMonitor, force_reference_paths, read_force_references, resolve_calibration_group
from diagnostics import (Limits, RESPONSES, SessionStore, calibration_alerts, calibration_folder,
                         comparison_alerts, curve_values, export_diagnostics, reference_status,
                         require_calibration_channels, response_data, voltage_stability)
from plot_style import layout_figure, outside_legend
from sharing import ShareControls


SPECIAL_VIEWS = ("選択CSVの安定性", "基準状態の復帰履歴", "校正後の抗力残差", "校正後の揚力残差")


def draw_response(figure, entries, response, residual=False, quadratic=False):
    """Shared headless-renderable plot. Entries: (label, calibration, valid reference)."""
    figure.clear()
    ax = figure.add_subplot()
    if not entries:
        ax.text(.5, .5, "Waiting for calibration points / compatible input channels.", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        layout_figure(figure)
        return
    aligned = bool(entries) and all(reference is not None for _, _, reference in entries)
    if len(entries) > 1 and not aligned and not residual:
        ax.text(.5, .5, "Register a stable reference for each position before comparing delta voltage.",
                ha="center", va="center", wrap=True, transform=ax.transAxes)
        ax.set_axis_off()
        layout_figure(figure)
        return
    for i, (label, calibration, reference) in enumerate(entries):
        data = response_data(calibration, response, reference if aligned else None)
        color = ("#2575ad", "#dc7a20")[i % 2]
        fit = data["linear"]
        if not len(data["x"]):
            continue
        values = fit["residual"] if residual and fit else data["y"]
        if residual and fit is None:
            continue
        ax.errorbar(data["x"], values * 1000, yerr=np.nan_to_num(data["sd"]) * 1000,
                    fmt="o", color=color, ms=4, capsize=2, label=label + " mean +/- within-CSV SD")
        for name, x, y in zip(data["names"], data["x"], values):
            ax.annotate(name, (x, y * 1000), fontsize=7, xytext=(3, 4), textcoords="offset points")
        if fit and not residual:
            x = np.linspace(data["x"].min(), data["x"].max(), 160)
            ax.plot(x, curve_values(fit, x) * 1000, color=color, label=label + " linear")
            if quadratic and data["quadratic"]:
                ax.plot(x, curve_values(data["quadratic"], x) * 1000, "--", color=color,
                        label=label + " quadratic (diagnostic only)")
    if residual:
        ax.axhline(0, color="black", lw=.7)
    label = RESPONSES[response][2]
    ax.set(xlabel=f"Calibration {RESPONSES[response][0]} force [N, gauge]",
           ylabel="Linear residual [mV]" if residual else "Voltage change from fixed reference [mV]" if aligned else "Raw voltage [mV]",
           title=label + (" | linear residual" if residual else " | fixed session reference" if aligned else " | reference not registered"))
    ax.grid(alpha=.25)
    if ax.get_legend_handles_labels()[0]:
        outside_legend(ax, fontsize=8)
    layout_figure(figure)


class DiagnosticPane:
    def __init__(self, notebook, app):
        self.app = app
        self.problem = ""
        self.force_reference_monitor = FileMonitor()
        self.force_reference_stable = set()
        self.force_reference_context = None
        try:
            self.store = SessionStore(Path(__file__).resolve().parent / "calibration_sessions.json")
        except (OSError, DataError) as error:
            self.store = SessionStore()
            self.problem = str(error) + "（今回の登録は終了時に失われます）"
        self.frame = ttk.Frame(notebook)
        notebook.add(self.frame, text="干渉・基準電圧")
        self.group = tk.StringVar()
        self.normal = tk.StringVar()
        self.mirror = tk.StringVar()
        self.view = tk.StringVar(value="揚力→抗力の干渉")
        self.compare = tk.BooleanVar(value=False)
        self.residual = tk.BooleanVar(value=False)
        self.quadratic = tk.BooleanVar(value=False)
        self.unloaded = tk.BooleanVar(value=False)
        self.banner = tk.StringVar(value="校正CSVを読み込んでください")
        self.current_snapshot = {}
        row = ttk.Frame(self.frame, padding=4);row.pack(fill="x")
        self.group_combo = self.combo(row, "対象の校正", self.group)
        self.normal_combo = self.combo(row, "比較の順位置", self.normal)
        self.mirror_combo = self.combo(row, "反転位置", self.mirror)
        row = ttk.Frame(self.frame, padding=4);row.pack(fill="x")
        self.combo(row, "図", self.view, list(RESPONSES) + list(SPECIAL_VIEWS), width=23)
        for title, variable in (("順・反転比較", self.compare), ("直線残差", self.residual), ("2次近似も表示", self.quadratic)):
            ttk.Checkbutton(row, text=title, variable=variable, command=self.refresh).pack(side="left", padx=3)
        ttk.Button(row, text="図と数値を保存", command=self.export).pack(side="left", padx=5)
        row = ttk.Frame(self.frame, padding=4);row.pack(fill="x")
        ttk.Button(row, text="0000を選択", command=self.select_zero).pack(side="left")
        ttk.Checkbutton(row, text="基準と同じ状態（翼設置・追加加力なし）", variable=self.unloaded).pack(side="left", padx=5)
        ttk.Button(row, text="基準電圧を登録", command=self.register).pack(side="left", padx=3)
        ttk.Button(row, text="基準状態への復帰を確認", command=self.check_zero).pack(side="left", padx=3)
        ttk.Button(row, text="判定閾値", command=self.configure_limits).pack(side="left", padx=3)
        ttk.Label(self.frame, text="翼の自重とBALの残りを含む安定電圧を、校正組ごとの基準に固定します。0 Vでなくても登録できます。",
                  padding=(5, 1), wraplength=900).pack(anchor="w")
        self.alert_label = ttk.Label(self.frame, textvariable=self.banner, wraplength=900, padding=5)
        self.alert_label.pack(fill="x")
        detail_frame = ttk.Frame(self.frame);detail_frame.pack(fill="x", padx=4)
        self.details = tk.Text(detail_frame, height=4, wrap="word", font=("TkFixedFont", 9))
        detail_scroll = ttk.Scrollbar(detail_frame, orient="vertical", command=self.details.yview)
        self.details.configure(yscrollcommand=detail_scroll.set)
        detail_scroll.pack(side="right", fill="y")
        self.details.pack(side="left", fill="both", expand=True)
        self.figure = Figure(figsize=(10, 4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.share = ShareControls(self.frame, lambda: self.figure, lambda: self.current_snapshot,
            lambda: Path(app.output.get() or Path.cwd()) / "shared_graphs", app.status.set,
            before=self.canvas.get_tk_widget(), canvas=self.canvas)
        toolbar = NavigationToolbar2Tk(self.canvas, self.frame, pack_toolbar=False)
        toolbar.update();toolbar.pack(fill="x")

    def poll_force_references(self):
        folders = {}
        for name, calibration in self.app.calibrations.items():
            try:
                folders[name] = calibration_folder(calibration)
            except DataError:
                continue
        settings = self.app.settings
        context = (tuple(sorted((name, str(folder)) for name, folder in folders.items())),
                   settings.force_column, settings.force_header_rows, settings.calibration_samples,
                   settings.force_scale_to_n, settings.encoding)
        new_context = context != self.force_reference_context
        if new_context:
            self.force_reference_monitor = FileMonitor()
            self.force_reference_stable = set()
            self.force_reference_context = context
        paths = set(path for folder in folders.values() for path in force_reference_paths(folder))
        changed, stable, _, deleted = self.force_reference_monitor.poll(paths, settings.settle_seconds)
        if new_context or changed or deleted or stable != self.force_reference_stable:
            for name, folder in folders.items():
                self.app.calibrations[name].force_references = read_force_references(folder, settings, stable)
            self.force_reference_stable = stable
            self.refresh()

    def combo(self, row, title, variable, values=(), width=16):
        ttk.Label(row, text=title).pack(side="left")
        box = ttk.Combobox(row, textvariable=variable, values=list(values), state="readonly", width=width)
        box.pack(side="left", padx=4)
        box.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        return box

    def selected_series(self):
        path = self.app.selected_path()
        if path is None or path not in self.app.series:
            raise DataError("左の一覧から電圧CSVを選択してください")
        return self.app.series[path], self.app.states.get(path, "")

    def follow_selected(self):
        path = self.app.selected_path()
        series = self.app.series.get(path)
        identity = (path, series.sha256 if series else None)
        if identity != getattr(self, "selected_identity", None):
            self.selected_identity = identity
            self.unloaded.set(False)
            if self.app.mode_key == "calibration" and path is not None and path.parent.parent.name in self.app.calibrations:
                self.group.set(path.parent.parent.name)
            elif self.app.mode_key == "measurement" and path is not None:
                _, name = self.app.active_fit(path)
                if name in self.app.calibrations:
                    self.group.set(name)
        self.refresh()

    def select_zero(self):
        calibration = self.app.calibrations.get(self.group.get())
        if not calibration:
            return
        preferred = RESPONSES.get(self.view.get(), ("Drag",))[0]
        candidates = sorted((p for p in calibration.points if p.prefix == "0000"), key=lambda p: p.axis != preferred)
        for point in candidates:
            item = next((item for item, path in self.app.path_by_item.items() if path == point.strain.path), None)
            if item is not None:
                self.app.files.selection_set(item);self.app.files.focus(item);self.app.files.see(item)
                self.view.set("選択CSVの安定性")
                self.follow_selected()
                return
        messagebox.showinfo("基準電圧CSV", "校正測定モードで対象の0000.CSVを読み込んでください")

    def register(self):
        try:
            if self.app.mode_key != "calibration":
                raise DataError("基準電圧登録はBAL後の校正開始時に行います。本測定中は基準状態への復帰の確認を使ってください")
            cal = self.app.calibrations.get(self.group.get())
            if cal is None:
                raise DataError("対象の校正を選択してください")
            series, state = self.selected_series()
            self.store.register(cal, series, self.app.settings, state, self.unloaded.get())
            self.unloaded.set(False)
            self.app.status.set(f"{cal.name}：新しい測定組の基準電圧を登録しました。本測定中はこの基準電圧を固定して扱います")
            self.refresh()
        except (OSError, ValueError) as error:
            messagebox.showerror("基準電圧登録", str(error))

    def check_zero(self):
        try:
            cal = self.app.calibrations.get(self.group.get())
            if cal is None:
                raise DataError("基準状態の確認を対応付ける校正を選択してください")
            series, state = self.selected_series()
            folder = calibration_folder(cal)
            if self.app.mode_key == "calibration":
                if not series.path.resolve().is_relative_to(folder):
                    raise DataError("選択CSVと対象の校正が一致しません")
            else:
                _, model = self.app.active_fit(series.path)
                if self.app.fit_origin(model) != str(folder):
                    raise DataError("選択した本測定の適用校正と、基準状態の確認の対象が一致しません")
            result = self.store.check(folder, series, self.app.settings, state, self.unloaded.get())
            self.unloaded.set(False)
            self.view.set("基準状態の復帰履歴")
            self.app.status.set("基準状態への復帰：" + ("閾値内" if result["stable"] and result["within_limit"] else "要確認") + "。登録基準電圧は固定したままです")
            self.refresh()
        except (OSError, ValueError) as error:
            messagebox.showerror("基準状態の確認", str(error))

    def configure_limits(self):
        dialog = tk.Toplevel(self.frame);dialog.title("干渉・基準電圧の閾値")
        labels = {"window_s": "安定性を見る末尾の時間 [s]", "std_mv": "電圧の標準偏差上限 [mV]",
                  "drift_mv": "前半・後半の平均差上限 [mV]",
                  "zero_return_mv": "基準状態への復帰の差の上限 [mV]", "residual_mv": "直線残差の確認閾値 [mV]",
                  "force_residual_n": "校正後残差の確認閾値 [N, ゲージ]", "sensitivity_percent": "順・反転の感度差閾値 [%]"}
        variables = {}
        for i, (name, value) in enumerate(asdict(self.store.limits).items()):
            ttk.Label(dialog, text=labels[name]).grid(row=i, column=0, padx=8, pady=4, sticky="w")
            variable = tk.StringVar(value=str(value));variables[name] = variable
            ttk.Entry(dialog, textvariable=variable, width=14).grid(row=i, column=1, padx=8)
        ttk.Label(dialog, text="確認用の操作閾値です。装置の精度仕様・合否保証値ではありません。").grid(row=len(variables), column=0, columnspan=2, padx=8, pady=6)
        def save():
            previous = self.store.limits
            try:
                limits = Limits(**{k: float(v.get()) for k, v in variables.items()});limits.validate()
                self.store.limits = limits;self.store.save()
            except (ValueError, OSError) as error:
                self.store.limits = previous
                messagebox.showerror("閾値", str(error));return
            dialog.destroy();self.refresh()
        ttk.Button(dialog, text="適用して保存", command=save).grid(row=len(variables)+1, column=0, columnspan=2, pady=8)

    def entries(self):
        if self.compare.get() and self.normal.get() == self.mirror.get():
            return []
        names = [("normal", self.normal.get()), ("mirror", self.mirror.get())] if self.compare.get() else [(self.group.get(), self.group.get())]
        entries = []
        for label, name in names:
            cal = self.app.calibrations.get(name)
            if not cal or not cal.points:
                continue
            try:
                require_calibration_channels(cal, self.app.settings)
            except DataError:
                continue
            ref = self.store.active(calibration_folder(cal), self.app.settings)
            valid, _ = reference_status(ref, self.app.settings)
            entries.append((label, cal, ref if valid else None))
        return entries

    def refresh(self):
        names = sorted(self.app.calibrations)
        for combo in (self.group_combo, self.normal_combo, self.mirror_combo):
            combo.configure(values=names)
        for variable, requested in ((self.normal, self.app.settings.normal_calibration_group), (self.mirror, self.app.settings.mirror_calibration_group)):
            if variable.get() not in names:
                variable.set(resolve_calibration_group(self.app.calibrations, requested) or (names[0] if names else ""))
        if self.group.get() not in names:
            self.group.set(self.normal.get())
        entries = self.entries()
        alerts, lines, reference_info = [], [], {}
        missing_zeros = []
        incomplete = []
        for name in dict.fromkeys((self.group.get(), self.normal.get(), self.mirror.get())):
            cal = self.app.calibrations.get(name)
            if not cal:
                continue
            alerts.extend(calibration_alerts(cal, self.store.limits))
            for axis, info in cal.force_references.items():
                if info["status"] == "ready":
                    lines.append(f"[{name}/{axis}] 0000F={info['mean_n']:.6g} N / {info['samples']}点（加力値からは差し引きません）")
                else:
                    lines.append(info["message"])
            if not cal.points:
                incomplete.append(name)
                continue
            if cal.active is None:
                incomplete.append(name)
            try:
                require_calibration_channels(cal, self.app.settings)
            except DataError as error:
                alerts.append(f"{name}：{error}")
                lines.append(f"[{name}] {error}")
                continue
            ref = self.store.active(calibration_folder(cal), self.app.settings)
            valid, note = reference_status(ref, self.app.settings)
            reference_info[name] = dict(reference=ref, valid=valid, status=note)
            if ref and not valid:
                alerts.append(f"{name}：{note}")
            elif not ref:
                missing_zeros.append(name)
            if ref:
                checks = [c for c in self.store.checks if c["reference_id"] == ref["id"]]
                if checks and (not checks[-1]["stable"] or not checks[-1]["within_limit"]):
                    alerts.append(f"{name}：最新の基準状態への復帰が閾値外（差{np.round(checks[-1]['delta_mv'], 3)} mV）")
            lines.append(f"[{name}] {note}" + (f" / VD0={ref['mean'][0]:.6g} V, VL0={ref['mean'][1]:.6g} V / {ref['source']}" if ref else f" / {calibration_folder(cal)}"))
            if self.view.get() in RESPONSES:
                data = response_data(cal, self.view.get(), ref if valid else None)
                fit = data["linear"]
                if fit:
                    r2 = "—" if fit["r2"] is None else f"{fit['r2']:.4g}"
                    loo = "—" if fit["loo_rmse"] is None else f"{fit['loo_rmse'] * 1000:.4g} mV"
                    lines.append(f"  {self.view.get()}：{len(data['x'])}点 / 感度={fit['slope'] * 1000:.5g} mV/N / R²={r2} / 1点除外予測RMSE={loo}")
                    if self.quadratic.get() and data["quadratic"] and data["quadratic"]["loo_rmse"] is not None:
                        lines.append(f"  2次式の1点除外予測RMSE={data['quadratic']['loo_rmse'] * 1000:.4g} mV（校正式には適用しません）")
        normal, mirror = self.app.calibrations.get(self.normal.get()), self.app.calibrations.get(self.mirror.get())
        if normal and mirror and normal is not mirror:
            try:
                require_calibration_channels(normal, self.app.settings)
                require_calibration_channels(mirror, self.app.settings)
                alerts.extend(comparison_alerts(normal, mirror, self.store.limits))
            except DataError:
                pass
        elif self.compare.get():
            alerts.append("順位置・反転位置には異なる2組の校正CSVを指定してください")
        selected_stability = None
        try:
            series, state = self.selected_series()
            selected_stability = voltage_stability(series, self.app.settings, self.store.limits)
            line = f"選択CSV {series.path.name}：{state} / {selected_stability['reason']}"
            if selected_stability["ready"]:
                line += f" / SD={np.round(selected_stability['std_mv'], 3)} mV / 前後半差={np.round(selected_stability['drift_mv'], 3)} mV"
            lines.append(line + "（有負荷中は基準電圧判定に使いません）")
        except DataError as error:
            lines.append(str(error))
        lines.extend("要確認：" + alert for alert in alerts)
        if self.problem:
            lines.append(self.problem)
        prefix = "力：フォースゲージ値をそのまま使用 / "
        if missing_zeros:
            prefix += "基準電圧未登録：" + "・".join(missing_zeros) + " / "
        if incomplete:
            prefix += "校正式待機：" + "・".join(incomplete) + " / "
        within = "データ追加・校正式の成立を待機中" if incomplete else "設定した残差・感度差の閾値内（精度保証ではありません）"
        self.banner.set((prefix + (f"要確認 {len(alerts)}件：{alerts[0]}" if alerts else within)) if names else "校正CSVを読み込むと、主応答と干渉を自動更新します")
        self.alert_label.configure(foreground="#a34d00" if alerts else "#23532e")
        self.app.diagnostic_status.set("干渉・基準電圧：" + self.banner.get())
        self.details.configure(state="normal");self.details.delete("1.0", "end")
        self.details.insert("end", "\n".join(lines));self.details.configure(state="disabled")
        self.current_snapshot = dict(view=self.view.get(), compare=self.compare.get(), references=reference_info,
            force_basis="csv_value", reference_force_subtracted=False,
            force_gauge_reference_readings={name: cal.force_references for name, cal in self.app.calibrations.items()},
            limits=asdict(self.store.limits), alerts=alerts, selected_stability=selected_stability,
            note="Fixed wing-installed voltage reference; voltage subtraction is diagnostic only; calibration force basis is recorded separately")
        if self.view.get() in RESPONSES:
            draw_response(self.figure, entries, self.view.get(), self.residual.get(), self.quadratic.get())
        else:
            self.draw_special(entries)
        self.canvas.draw_idle()

    def draw_special(self, entries):
        self.figure.clear();ax = self.figure.add_subplot()
        view = self.view.get()
        if view == "選択CSVの安定性":
            try:
                series, _ = self.selected_series()
                result = voltage_stability(series, self.app.settings, self.store.limits)
                if not result["ready"]:
                    raise DataError(result["reason"])
                start = result["start_index"]
                time = np.arange(start, len(series.values)) / result["sample_rate_hz"]
                for c, label in enumerate(("VD", "VL")):
                    ax.plot(time, series.values[start:, c] * 1000, lw=.8, label=label + " raw")
                ax.set(xlabel="Time [s]", ylabel="Raw voltage [mV]", title=series.path.name + " | trailing stability window; not automatic zero detection")
            except DataError as error:
                ax.text(.5, .5, str(error), ha="center", transform=ax.transAxes)
        elif view == "基準状態の復帰履歴":
            for i, (label, cal, ref) in enumerate(entries):
                if ref is None:
                    continue
                checks = [c for c in self.store.checks if c["reference_id"] == ref["id"]]
                for c, channel in enumerate(("VD", "VL")):
                    ax.plot(np.arange(1, len(checks) + 1), [check["delta_mv"][c] for check in checks],
                            marker="o", linestyle=("-", "--")[c], label=label + " " + channel)
            for value in (-self.store.limits.zero_return_mv, self.store.limits.zero_return_mv):
                ax.axhline(value, color="gray", linestyle=":")
            ax.set(xlabel="Explicit reference-state check number", ylabel="Change from fixed reference [mV]", title="Wing-installed reference-state returns only; no added load")
        else:
            component = 0 if view == "校正後の抗力残差" else 1
            for i, (label, cal, _) in enumerate(entries):
                if not cal.active:
                    continue
                for axis, marker in (("Drag", "o"), ("Lift", "^")):
                    points = sorted([p for p in cal.points if p.axis == axis], key=lambda p: p.applied[0 if axis == "Drag" else 1])
                    if not points:
                        continue
                    error = cal.active.predict(np.asarray([p.voltage for p in points]))[:, component] - np.asarray([p.applied[component] for p in points])
                    ax.plot([p.applied[0 if axis == "Drag" else 1] for p in points], error,
                            marker=marker, color=("#2575ad", "#dc7a20")[i % 2], linestyle=("-", "--")[axis == "Lift"],
                            label=label + " / " + axis + " loading")
            ax.axhline(0, color="black", lw=.7)
            for value in (-self.store.limits.force_residual_n, self.store.limits.force_residual_n):
                ax.axhline(value, color="gray", linestyle=":")
            ax.set(xlabel="Applied load in loading direction [N, gauge]", ylabel="Predicted - applied [N, gauge]", title=("Drag" if component == 0 else "Lift") + " residual after current calibration (in-sample)")
        ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:
            outside_legend(ax, fontsize=8)
        layout_figure(self.figure)

    def export(self):
        folder = filedialog.askdirectory(initialdir=self.app.output.get() or None)
        if not folder:
            return
        try:
            export_diagnostics(folder, self.app.calibrations, self.store, self.app.settings)
            self.figure.savefig(Path(folder) / "diagnostic_view.png", dpi=180)
            self.figure.savefig(Path(folder) / "diagnostic_view.svg")
            self.app.status.set("干渉・基準電圧の図、校正点CSV、基準電圧と閾値のJSONを保存しました")
        except (ValueError, OSError) as error:
            messagebox.showerror("診断データ保存", str(error))
