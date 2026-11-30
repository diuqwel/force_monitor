"""Selectable single/multiple charts, drag zoom and explicit analysis windows."""
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import SpanSelector
from core import DataError, analysis_voltage, classify_measurement, input_label, series_settings, spectrum, write_json
from phase import build_pair, direction_average, direction_metadata, export_pair, pair_metadata
from sharing import ShareControls
from plot_style import layout_figure, outside_legend


@dataclass
class Graph:
    label: str
    title: str
    kind: str
    xlabel: str
    ylabel: str
    curves: list
    note: str = ""
    fft_interval: tuple | None = None
    provenance: dict | None = None


def _graph_catalog_one(series, fit, settings, gauge=False, pair=None, pair_error="", psd=False):
    s = series_settings(series, settings)
    voltage, processing = analysis_voltage(series, s)
    time = np.arange(len(voltage)) / s.sample_rate_hz
    force = None if fit is None else fit.predict(voltage) * (1 if gauge else s.force_ratio)
    location = "gauge" if gauge else s.measurement_location
    graphs = {}
    def add(key, label, title, kind, ylabel, curves, note=""):
        xlabel = "Time [s]" if kind == "time" else "Time in phase-averaged cycle [s]" if kind == "phase" else "Frequency [Hz]"
        graphs[key] = Graph(label, title, kind, xlabel, ylabel, curves, note)
    for c, key, label in ((0, "vd", "VD"), (1, "vl", "VL")):
        channel=input_label(series,"drag" if c==0 else "lift",True)
        add(key + "_time", f"校正前：{label} 時系列", label + f" ({channel}) before calibration", "time", "Voltage [V]", [(time, voltage[:,c], label+" / "+channel)])
    add("raw_time", "校正前：VD・VL 時系列", "Before calibration", "time", "Voltage [V]",
        [(time, voltage[:,0], "VD"), (time, voltage[:,1], "VL")])
    for c, key, label in ((0, "drag", "抗力"), (1, "lift", "揚力")):
        curves = [(time, force[:,c], "Drag" if c == 0 else "Lift")] if force is not None else []
        add(key + "_time", f"校正後：{label} 時系列", ("Drag" if c == 0 else "Lift") + f" after calibration ({location})", "time", "Force [N]", curves,
            "" if fit else "校正式を選択してください")
    if series.trigger is not None and np.all(np.isfinite(series.trigger)):
        add("trigger_time", "位相基準：CH8等のトリガー", "Phase trigger", "time", "Trigger [V]", [(time, series.trigger, "Trigger")])
    if force is not None and not gauge and s.measurement_location == "model":
        for c, key, label in ((0, "cd", "Cd"), (1, "cl", "Cl")):
            add(key + "_time", f"校正後：{label} 時系列", label, "time", label, [(time, force[:,c]/s.coefficient_denominator, label)])
    fft_note = ""
    values = np.column_stack((voltage, force)) if force is not None else voltage
    try:
        fft = spectrum(values, s)
        fft_note = f"FFT使用区間 {fft.start_index/s.sample_rate_hz:.5g}～{fft.end_index/s.sample_rate_hz:.5g} s（終了点を含まない）、試料{fft.start_index+1}～{fft.end_index}、N={fft.n}、Δf={fft.df_hz:.5g} Hz"
        for c, key, label, unit in ((0,"vd","VD","V"),(1,"vl","VL","V"),(2,"drag","Drag","N"),(3,"lift","Lift","N")):
            curves = []
            if c < values.shape[1]:
                curves = [(fft.frequency, fft.psd[:,c] if psd else fft.amplitude[:,c], label)]
            add(key + "_fft", f"{'校正前' if c<2 else '校正後'}：{label} {'PSD' if psd else 'FFT'}", label + (" PSD" if psd else " spectrum"), "frequency",
                f"PSD [{unit}^2/Hz]" if psd else f"Peak amplitude [{unit}]", curves, fft_note)
        for graph in graphs.values():
            if graph.kind == "time":
                graph.fft_interval = (fft.start_index/s.sample_rate_hz, fft.end_index/s.sample_rate_hz)
    except DataError as error:
        fft_note = str(error)
        for key in ("vd", "vl", "drag", "lift"):
            add(key+"_fft", key+" FFT", "FFT unavailable", "frequency", "Amplitude", [], str(error))
    individual=None;individual_error=pair_error
    if not gauge:
        try:
            individual=direction_average(series,fit,settings,allow_uncalibrated=True)
        except DataError as error:individual_error=str(error)
    naming=classify_measurement(series.path,settings) if not gauge else None
    normal_dir=pair.normal if pair else individual if naming and naming.orientation=="normal" else None
    mirror_dir=pair.mirror if pair else individual if naming and naming.orientation=="mirror" else None
    for c, component, japanese in ((0,"drag","抗力"),(1,"lift","揚力")):
        curves=[]
        if individual is not None and fit is not None:
            x=np.r_[np.arange(len(individual.mean))/individual.rate,s.phase_period_s]
            curves=[(x,np.r_[individual.mean[:,c],individual.mean[0,c]],series.path.name)]
        add("selected_"+component+"_phase","位相平均：選択中CSVの"+japanese,component.capitalize()+" | selected CSV phase average","phase","Force [N]",curves,
            "校正式を指定してください" if fit is None else "" if individual else individual_error or "本測定CSVの位相基準と校正式が必要です")
        if individual:graphs["selected_"+component+"_phase"].provenance=direction_metadata(individual,settings.strain_header_rows)
        options = [("compare", "比較："+japanese+"（順位置・反転・補正後）"),
                   ("normal", "順位置："+japanese+" 位相平均"), ("mirror", "反転位置："+japanese+" 位相平均"),
                   ("aligned", "符号設定適用後：反転位置の"+japanese), ("corrected", "両位置で補正後："+japanese)]
        for mode, label in options:
            curves = []
            if pair is not None:
                definitions = {"normal":(pair.normal.mean,"Normal"), "mirror":(pair.mirror.mean,"Mirror (original sign)"),
                               "aligned":(pair.aligned_mirror,"Mirror (configured sign)"), "corrected":(pair.corrected,"Corrected average")}
                keys = ("normal","mirror","aligned","corrected") if mode=="compare" else (mode,)
                for name in keys:
                    if mode=="compare" and name=="aligned" and np.array_equal(pair.aligned_mirror,pair.mirror.mean):
                        continue
                    y, legend = definitions[name]
                    curves.append((np.r_[pair.time, s.phase_period_s], np.r_[y[:,c],y[0,c]], legend))
            elif mode in ("normal","mirror"):
                direction=normal_dir if mode=="normal" else mirror_dir
                if direction and direction.fit:
                    x=np.r_[np.arange(len(direction.mean))/direction.rate,s.phase_period_s]
                    curves=[(x,np.r_[direction.mean[:,c],direction.mean[0,c]],direction.series.path.name)]
            add(mode+"_"+component, label, component.capitalize()+" | phase-aligned orientation correction", "phase", "Force [N]", curves,
                "" if pair else pair_error or "本測定モードで同じCP番号の2位置と校正式を選択してください")
    if not gauge and s.measurement_location=="model":
        for prefix,label,values in (("selected","選択中CSV",individual.mean if individual and fit else None),
                                    ("corrected","補正後",pair.corrected if pair else None)):
            x=np.arange(len(values))/s.sample_rate_hz if values is not None else np.empty(0)
            for c,key in ((0,"cd"),(1,"cl")):
                curves=[(np.r_[x,s.phase_period_s],np.r_[values[:,c],values[0,c]]/s.coefficient_denominator,key.capitalize())] if values is not None else []
                add(prefix+"_"+key+"_phase",f"位相平均：{label} {key.capitalize()}",key.capitalize()+" | "+prefix+" phase average","phase",key.capitalize(),curves,individual_error)
            legend="Selected CSV" if prefix=="selected" else "Corrected"
            curves=[(np.r_[values[:,0],values[0,0]]/s.coefficient_denominator,np.r_[values[:,1],values[0,1]]/s.coefficient_denominator,legend)] if values is not None else []
            graphs[prefix+"_cdcl_phase"]=Graph(f"位相平均：{label} Cd–Cl軌跡",prefix+" phase-averaged Cd-Cl","trajectory","Cd","Cl",curves,individual_error)
    alignment_note = pair_error or "同じCP番号の順位置・反転位置と、それぞれの校正式が必要です"
    if gauge:
        alignment_note = "アライメント後の表示は本測定モードで使用してください"
    for component in ("drag", "lift"):
        graphs["corrected_"+component].title = component.capitalize()+" | after alignment"
        graphs["corrected_"+component].note = "" if pair else alignment_note
        graphs["corrected_"+component].provenance = pair_metadata(pair) if pair else None
        graphs["compare_"+component+"_phase"] = replace(graphs["compare_"+component],
            title=component.capitalize()+" | alignment comparison",
            note="" if pair else alignment_note, provenance=pair_metadata(pair) if pair else None)
    # Keep coefficient choices visible when the required model-force setting is missing.
    coefficient_note = alignment_note if gauge else "揚抗力係数の表示には測定位置をmodelに設定してください"
    for prefix in ("selected", "corrected", "compare"):
        for component in ("cd", "cl", "cdcl"):
            key = prefix+"_"+component+"_phase"
            if key not in graphs:
                trajectory = component=="cdcl"
                graphs[key] = Graph("", component.upper()+" | "+prefix+" phase average",
                    "trajectory" if trajectory else "phase", "Cd" if trajectory else "Time in phase-averaged cycle [s]",
                    "Cl" if trajectory else component.capitalize(), [], coefficient_note)
            if prefix=="corrected":
                graphs[key].title = ("Cd-Cl" if component=="cdcl" else component.capitalize())+" | after alignment"
                graphs[key].note = "" if pair and s.measurement_location=="model" and not gauge else alignment_note if not pair else coefficient_note
                graphs[key].provenance = pair_metadata(pair) if pair else None
            if prefix=="compare" and pair and s.measurement_location=="model" and not gauge:
                definitions=[(pair.normal.mean,"Normal"), (pair.mirror.mean,"Mirror (original sign)")]
                if not np.array_equal(pair.aligned_mirror,pair.mirror.mean):
                    definitions.append((pair.aligned_mirror,"Mirror (configured sign)"))
                definitions.append((pair.corrected,"After alignment"))
                curves=[]
                for values,legend in definitions:
                    coefficients=values/s.coefficient_denominator
                    if component=="cdcl":
                        curves.append((np.r_[coefficients[:,0],coefficients[0,0]],np.r_[coefficients[:,1],coefficients[0,1]],legend))
                    else:
                        c=0 if component=="cd" else 1
                        curves.append((np.r_[pair.time,s.phase_period_s],np.r_[coefficients[:,c],coefficients[0,c]],legend))
                graphs[key].curves=curves
                graphs[key].title=("Cd-Cl" if component=="cdcl" else component.capitalize())+" | alignment comparison"
                graphs[key].note=""
                graphs[key].provenance=pair_metadata(pair)
            elif prefix=="compare":
                graphs[key].note=alignment_note if not pair else coefficient_note
    for c,key in enumerate(("vd","vl")):
        curves=[]
        if individual is not None:
            x=np.r_[np.arange(len(individual.mean_voltage))/individual.rate,s.phase_period_s]
            curves=[(x,np.r_[individual.mean_voltage[:,c],individual.mean_voltage[0,c]],key.upper())]
        add("selected_"+key+"_phase", key.upper()+" 位相平均", key.upper()+" | voltage phase average", "phase", "Voltage [V]", curves,
            "" if individual else individual_error or "位相基準と1周期分のデータが必要です")
        if individual:graphs["selected_"+key+"_phase"].provenance=direction_metadata(individual,s.strain_header_rows)
    for graph in graphs.values():
        graph.provenance = dict(source=graph.provenance, processing=processing)
    return graphs, fft_note


def graph_category(key, graph):
    if graph.kind == "trajectory": return "係数軌跡"
    if key.startswith("corrected_") or (key.startswith("compare_") and key.endswith("_phase")): return "位相平均"
    if key.startswith(("compare_", "normal_", "mirror_", "aligned_", "corrected_")): return "位置補正"
    return {"time":"時系列", "frequency":"FFT", "phase":"位相平均"}[graph.kind]


def short_label(key, psd=False):
    components = {"vd":"電圧VD", "vl":"電圧VL", "raw":"電圧VD・VL", "drag":"抗力", "lift":"揚力", "cd":"Cd", "cl":"Cl"}
    if key == "trigger_time": return "位相基準CH"
    if key.endswith("_time"): return components[key[:-5]]
    if key.endswith("_fft"): return components[key[:-4]] + (" PSD" if psd else " FFT")
    if key.startswith("selected_"):
        part = key[9:-6]
        return ("Cd–Cl" if part=="cdcl" else components[part]) + (" 軌跡" if part=="cdcl" else " 位相平均")
    prefix, part = key.split("_",1)
    if part.endswith("_phase"):
        part=part[:-6]
    name = "Cd–Cl" if part=="cdcl" else components[part]
    return name+" "+{"normal":"順位置", "mirror":"反転位置", "aligned":"反転の符号適用後", "corrected":"アライメント後", "compare":"前後比較" if key.endswith("_phase") else "位置の比較"}[prefix]


PHASE_MODES = ("単独測定", "アライメント後", "前後比較")
PHASE_FAMILIES = (
    ("selected_drag_phase", "corrected_drag", "compare_drag_phase"),
    ("selected_lift_phase", "corrected_lift", "compare_lift_phase"),
    ("selected_cd_phase", "corrected_cd_phase", "compare_cd_phase"),
    ("selected_cl_phase", "corrected_cl_phase", "compare_cl_phase"),
    ("selected_cdcl_phase", "corrected_cdcl_phase", "compare_cdcl_phase"),
)


def phase_mode_key(key, mode):
    for family in PHASE_FAMILIES:
        if key in family:
            return family[PHASE_MODES.index(mode)]
    return key


def graph_in_mode(key, mode):
    if key in ("selected_vd_phase", "selected_vl_phase"):
        return mode=="単独測定"
    return phase_mode_key(key, mode)==key


def graph_catalog(series, fit, settings, gauge=False, pair=None, pair_error="", psd=False, variant=None):
    """Filter full voltage records, then use the unchanged calibration and phase origin."""
    variant = variant or ("lpf" if settings.lowpass_enabled else "raw")
    if variant not in ("raw", "lpf", "compare"):
        raise DataError("表示はraw / lpf / compareで指定してください")
    def one(enabled):
        chosen = replace(settings, lowpass_enabled=enabled)
        chosen_pair = pair
        if pair is not None:
            chosen_pair = build_pair(pair.normal.series, pair.normal.fit, pair.mirror.series, pair.mirror.fit, chosen)
        return _graph_catalog_one(series, fit, chosen, gauge, chosen_pair, pair_error, psd)
    raw, raw_note = one(False)
    error = ""
    if variant == "raw":
        result, note = raw, raw_note
    else:
        try:
            filtered, filtered_note = one(True)
        except DataError as exc:
            error = "LPFを計算できません: " + str(exc)
            filtered = {key:replace(graph, curves=graph.curves if key=="trigger_time" else [], note=error) for key,graph in raw.items()}
            filtered_note = error
        if variant == "lpf":
            result, note = filtered, filtered_note
        else:
            result = {}
            for key, graph in raw.items():
                other = filtered[key]
                curves = graph.curves if key=="trigger_time" else [(x,y,label+" / raw") for x,y,label in graph.curves]+[(x,y,label+" / LPF") for x,y,label in other.curves]
                result[key] = replace(graph, curves=curves, note=error or other.note,
                    provenance=dict(raw=graph.provenance, lpf=other.provenance if not error else None, error=error))
            note = filtered_note
    suffix = "raw" if variant=="raw" else f"LPF {settings.lowpass_cutoff_hz:g} Hz" if variant=="lpf" else f"raw / LPF {settings.lowpass_cutoff_hz:g} Hz"
    for key,graph in result.items():
        graph.label = short_label(key, psd)
        graph.title += " | " + ("original trigger" if key=="trigger_time" else suffix)
    if variant != "raw":
        note += f" | LPF {settings.lowpass_cutoff_hz:g}Hz（合成−3dB）、{settings.lowpass_order}次×前後、電圧全区間→校正。位相基準CHは元のまま。"
    return result, note


def draw_graph(ax, graph, settings, gauge=False):
    for x,y,label in graph.curves:
        step = max(1,len(x)//30000)
        ax.plot(x[::step],y[::step],label=label,linewidth=1.2 if "/ LPF" in label else .8,
                alpha=.95 if "/ LPF" in label else .75)
    if not graph.curves:
        ax.text(.5,.5,"Data unavailable; see information above",ha="center",transform=ax.transAxes)
    ax.set(title=graph.title,xlabel=graph.xlabel,ylabel=graph.ylabel)
    if graph.kind == "time":
        try:
            x = graph.curves[0][0]
            end = (x[-1] + (x[1]-x[0])) if len(x)>1 else x[-1]
            if graph.fft_interval is not None:
                ax.axvspan(*graph.fft_interval, color="green",alpha=.08,label="FFT interval")
            if not gauge:
                start,stop=settings.phase_start_s,min(settings.phase_end_s or end,end)
                if start<stop:ax.axvspan(start,stop,color="blue",alpha=.06,label="Correction interval")
        except IndexError:
            pass
    elif graph.kind == "frequency":
        ax.set_xlim(0,settings.max_frequency_hz or settings.sample_rate_hz/2)
    if graph.curves:
        outside_legend(ax)
    ax.grid(alpha=.25)


def analysis_figures(series,fit,settings,gauge=False):
    """Individual before/after calibration and phase comparisons for file export."""
    variant="compare" if settings.lowpass_enabled else "raw"
    graphs,_=graph_catalog(series,fit,settings,gauge,variant=variant)
    keys=("vd_time","vl_time","drag_time","lift_time") if settings.lowpass_enabled else ()
    keys += ("selected_vd_phase","selected_vl_phase","selected_drag_phase","selected_lift_phase")
    for key in keys:
        if not graphs[key].curves:continue
        fig=Figure(figsize=(10,6))
        draw_graph(fig.add_subplot(),graphs[key],series_settings(series,settings),gauge)
        fig.suptitle(series.path.name,fontsize=11)
        layout_figure(fig)
        yield ("lowpass_" if settings.lowpass_enabled else "")+key, fig


def correction_figures(pair):
    settings=pair.settings
    graphs,_=graph_catalog(pair.normal.series,pair.normal.fit,settings,pair=pair,
        variant="compare" if settings.lowpass_enabled else "raw")
    for key in ("compare_drag", "compare_lift", "normal_drag", "mirror_drag", "corrected_drag",
                "normal_lift", "mirror_lift", "corrected_lift", "corrected_cd_phase", "corrected_cl_phase",
                "corrected_cdcl_phase", "compare_cdcl_phase"):
        if not graphs[key].curves:continue
        fig=Figure(figsize=(10,6))
        draw_graph(fig.add_subplot(),graphs[key],settings)
        fig.suptitle("Alignment | "+pair.repeat,fontsize=11)
        layout_figure(fig)
        yield key,fig


class SignalViewer:
    def __init__(self, notebook, app):
        self.app = app
        self.frame = ttk.Frame(notebook)
        notebook.add(self.frame,text="グラフ（選択・拡大・補正比較）")
        controls = ttk.Frame(self.frame,padding=4)
        controls.pack(fill="x")
        self.layout = tk.StringVar(value="1枚")
        ttk.Label(controls,text="表示").pack(side="left")
        layout = ttk.Combobox(controls,textvariable=self.layout,values=["1枚","2枚","4枚"],width=5,state="readonly")
        layout.pack(side="left",padx=4)
        layout.bind("<<ComboboxSelected>>",lambda _:self.render())
        ttk.Button(controls,text="図の一覧から選ぶ",command=self.choose_graph).pack(side="left",padx=4)
        self.mode = tk.StringVar(value="拡大ドラッグ")
        mode = ttk.Combobox(controls,textvariable=self.mode,values=["拡大ドラッグ","移動ドラッグ","解析区間選択"],width=15,state="readonly")
        mode.pack(side="left",padx=4)
        mode.bind("<<ComboboxSelected>>",lambda _:self.set_mode())
        ttk.Button(controls,text="全体",command=self.reset_limits).pack(side="left",padx=3)
        ttk.Button(controls,text="4秒表示",command=lambda:self.window(0)).pack(side="left")
        ttk.Button(controls,text="前の4秒",command=lambda:self.window(-1)).pack(side="left",padx=3)
        ttk.Button(controls,text="次の4秒",command=lambda:self.window(1)).pack(side="left")
        ttk.Button(controls,text="表示グラフを保存",command=self.save_view).pack(side="left",padx=5)
        ttk.Button(controls,text="補正CSVを保存",command=self.save_correction).pack(side="left")
        phase_controls=ttk.Frame(self.frame,padding=4)
        phase_controls.pack(fill="x")
        ttk.Label(phase_controls,text="位相表示モード").pack(side="left")
        self.phase_mode=tk.StringVar(value="単独測定")
        phase_combo=ttk.Combobox(phase_controls,textvariable=self.phase_mode,values=PHASE_MODES,
                               width=18,state="readonly")
        phase_combo.pack(side="left",padx=4)
        phase_combo.bind("<<ComboboxSelected>>",lambda _:self.change_phase_mode())
        ttk.Label(phase_controls,text="位相平均・係数軌跡に適用").pack(side="left",padx=5)
        processing = ttk.Frame(self.frame,padding=4)
        processing.pack(fill="x")
        self.processing = tk.StringVar(value="LPF" if app.settings.lowpass_enabled else "元データ")
        self.cutoff = tk.StringVar(value=f"{app.settings.lowpass_cutoff_hz:g}")
        self.order = tk.StringVar(value=str(app.settings.lowpass_order))
        ttk.Label(processing,text="電圧の処理").pack(side="left")
        ttk.Combobox(processing,textvariable=self.processing,values=["元データ","LPF","比較"],width=9,state="readonly").pack(side="left",padx=4)
        ttk.Label(processing,text="遮断周波数 [Hz]").pack(side="left")
        ttk.Entry(processing,textvariable=self.cutoff,width=8).pack(side="left",padx=4)
        ttk.Label(processing,text="次数").pack(side="left")
        ttk.Combobox(processing,textvariable=self.order,values=list(range(1,13)),width=3,state="readonly").pack(side="left",padx=4)
        ttk.Button(processing,text="適用",command=self.apply_processing).pack(side="left",padx=4)
        ttk.Label(processing,text="電圧→LPF→校正・位相平均（基準CHは元のまま）").pack(side="left",padx=5)
        self.selectors_frame = ttk.Frame(self.frame,padding=4)
        self.selectors_frame.pack(fill="x")
        self.choices = [tk.StringVar() for _ in range(4)]
        self.categories = [tk.StringVar() for _ in range(4)]
        self.selector_panels = []
        self.combos = []
        for i in range(4):
            panel = ttk.Frame(self.selectors_frame)
            panel.grid(row=i//2,column=i%2,sticky="ew",padx=3,pady=2)
            self.selector_panels.append(panel)
            category = ttk.Combobox(panel,textvariable=self.categories[i],values=["時系列","FFT","位相平均","位置補正","係数軌跡"],state="readonly",width=9)
            category.pack(side="left",padx=(0,3))
            category.bind("<<ComboboxSelected>>",lambda _,i=i:self.category_changed(i))
            combo = ttk.Combobox(panel,textvariable=self.choices[i],state="readonly",width=24,height=14)
            combo.pack(side="left",fill="x",expand=True)
            combo.bind("<<ComboboxSelected>>",lambda _:self.render())
            self.combos.append(combo)
        self.selectors_frame.columnconfigure(0,weight=1)
        self.selectors_frame.columnconfigure(1,weight=1)
        limits = ttk.Frame(self.frame,padding=4)
        limits.pack(fill="x")
        self.limits = [tk.StringVar() for _ in range(4)]
        for label,var in zip(("X開始","X終了","Y下限","Y上限"),self.limits):
            ttk.Label(limits,text=label).pack(side="left")
            ttk.Entry(limits,textvariable=var,width=9).pack(side="left",padx=3)
        ttk.Button(limits,text="表示範囲を適用",command=self.apply_limits).pack(side="left",padx=3)
        roi = ttk.Frame(self.frame,padding=4)
        roi.pack(fill="x")
        self.start,self.end = tk.StringVar(value="0"),tk.StringVar(value="0")
        ttk.Label(roi,text="指定する区間 [s] 開始").pack(side="left")
        ttk.Entry(roi,textvariable=self.start,width=10).pack(side="left",padx=4)
        ttk.Label(roi,text="終了（0=末尾）").pack(side="left")
        ttk.Entry(roi,textvariable=self.end,width=10).pack(side="left",padx=4)
        ttk.Button(roi,text="表示範囲を取得",command=self.roi_from_view).pack(side="left",padx=3)
        ttk.Button(roi,text="FFTに使用",command=lambda:self.apply_roi("fft")).pack(side="left",padx=3)
        ttk.Button(roi,text="位置補正に使用",command=lambda:self.apply_roi("phase")).pack(side="left")
        ttk.Button(roi,text="解析を全区間に戻す",command=self.reset_roi).pack(side="left",padx=3)
        self.info = tk.StringVar(value="左のCSVと表示するグラフを選択してください。ドラッグ拡大、ホイール拡大ができます。")
        ttk.Label(self.frame,textvariable=self.info,wraplength=1000,padding=4).pack(fill="x")
        self.figure = Figure(figsize=(10,6),dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure,master=self.frame)
        self.canvas.get_tk_widget().pack(fill="both",expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas,self.frame,pack_toolbar=False)
        self.toolbar.pack(fill="x")
        self.share=ShareControls(self.frame,lambda:self.figure,self.view_metadata,
            lambda:Path(self.app.output.get() or Path.cwd())/"shared_graphs",self.app.status.set,
            before=self.canvas.get_tk_widget(),canvas=self.canvas)
        self.axes=[]; self.keys=[]; self.source=None; self.graphs={}; self.spans=[]; self.pair=None
        self.active=0; self.clear_next=True; self.selection=None; self.auto_limits={}
        self.canvas.mpl_connect("button_press_event",self.click)
        self.canvas.mpl_connect("button_release_event",lambda event:self.sync_limit_fields())
        self.canvas.mpl_connect("scroll_event",self.scroll)
        self.set_mode()

    def apply_processing(self):
        try:
            candidate = replace(self.app.settings, lowpass_enabled=self.processing.get()!="元データ",
                                lowpass_cutoff_hz=float(self.cutoff.get()), lowpass_order=int(self.order.get()))
            candidate.validate()
            if candidate.lowpass_enabled and hasattr(self,"series"):
                analysis_voltage(self.series,candidate)
                if self.pair:
                    for direction in (self.pair.normal,self.pair.mirror):analysis_voltage(direction.series,candidate)
            self.app.settings = candidate
            self.app.generation += 1
            self.app.saved_keys.clear()
            self.app.save_settings()
            self.clear_next = True
            self.app.draw_signal()
        except ValueError as error:
            messagebox.showerror("ローパス",str(error))

    def filter_choices(self, index):
        category = self.categories[index].get()
        mode=self.phase_mode.get() if hasattr(self,"phase_mode") else "単独測定"
        labels = [g.label for key,g in self.graphs.items() if graph_category(key,g)==category and graph_in_mode(key,mode)]
        self.combos[index].configure(values=labels)
        if self.choices[index].get() not in labels:
            self.choices[index].set(labels[0] if labels else "")

    def category_changed(self, index):
        self.filter_choices(index)
        self.render()

    def change_phase_mode(self):
        if not self.graphs:return
        mode=self.phase_mode.get()
        for i,choice in enumerate(self.choices):
            key=self.by_label.get(choice.get(),"selected_drag_phase")
            target=phase_mode_key(key,mode)
            if mode!="単独測定" and target==key and not any(key in family for family in PHASE_FAMILIES):
                # Entering a processed view from a time/FFT plot opens the matching phase result.
                component="lift" if "lift" in key or key.startswith("vl") or key=="selected_vl_phase" else "cl" if key=="cl_time" else "cd" if key=="cd_time" else "drag"
                target=phase_mode_key("selected_"+component+"_phase",mode)
            if target in self.graphs:
                choice.set(self.graphs[target].label)
                if hasattr(self,"categories"):
                    self.categories[i].set(graph_category(target,self.graphs[target]))
                    self.filter_choices(i)
        self.clear_next=True
        self.render()

    def select_graph(self,key):
        # A direct choice from the full catalog also selects the matching display mode.
        for family in PHASE_FAMILIES:
            if key in family and hasattr(self,"phase_mode"):
                self.phase_mode.set(PHASE_MODES[family.index(key)])
                for i in range(len(self.choices)):
                    current=self.by_label.get(self.choices[i].get(),key)
                    mapped=phase_mode_key(current,self.phase_mode.get())
                    self.choices[i].set(self.graphs[mapped].label)
                    if hasattr(self,"categories"):
                        self.categories[i].set(graph_category(mapped,self.graphs[mapped]))
                        self.filter_choices(i)
                break
        if key in ("selected_vd_phase","selected_vl_phase") and hasattr(self,"phase_mode"):
            self.phase_mode.set("単独測定")
            self.change_phase_mode()
        self.choices[self.active].set(self.graphs[key].label)
        self.categories[self.active].set(graph_category(key,self.graphs[key]))
        self.filter_choices(self.active)
        self.render()

    def update(self,series,fit,settings,gauge,pair=None,pair_error=""):
        source = str(series.path.resolve())
        if source != self.source:
            self.clear_next=True
        self.source=source; self.series=series; self.fit=fit; self.settings=series_settings(series,settings); self.gauge=gauge; self.pair=pair
        variant = {"元データ":"raw", "LPF":"lpf", "比較":"compare"}[self.processing.get()] if hasattr(self,"processing") else None
        if hasattr(self,"processing"):
            if settings.lowpass_enabled and variant=="raw":
                self.processing.set("LPF");variant="lpf"
            elif not settings.lowpass_enabled:
                self.processing.set("元データ");variant="raw"
            self.cutoff.set(f"{settings.lowpass_cutoff_hz:g}");self.order.set(str(settings.lowpass_order))
        self.variant = variant or ("lpf" if settings.lowpass_enabled else "raw")
        self.graphs,note=graph_catalog(series,fit,settings,gauge,pair,pair_error,self.app.psd.get(),self.variant)
        self.by_label={g.label:key for key,g in self.graphs.items()}
        defaults=["drag_time","lift_time","drag_fft","compare_drag"]
        if hasattr(self,"phase_mode") and self.phase_mode.get()!="単独測定":
            defaults=[phase_mode_key(key,self.phase_mode.get()) for key in
                      ("selected_drag_phase","selected_lift_phase","selected_cdcl_phase","selected_cl_phase")]
        for i,combo in enumerate(self.combos):
            combo.configure(values=list(self.by_label))
            if self.choices[i].get() not in self.by_label:
                self.choices[i].set(self.graphs[defaults[i]].label)
            if hasattr(self,"categories"):
                key=self.by_label[self.choices[i].get()]
                self.categories[i].set(graph_category(key,self.graphs[key]))
                self.filter_choices(i)
        info = note + " | 緑=FFT区間、青=位置補正区間。表示だけの拡大では計算区間は変わりません。"
        if pair:
            info += f" | 補正{pair.repeat}: 順={pair.normal.series.path.name} {pair.normal.start/pair.normal.rate:g}～{pair.normal.end/pair.normal.rate:g}s、反転={pair.mirror.series.path.name} {pair.mirror.start/pair.mirror.rate:g}～{pair.mirror.end/pair.mirror.rate:g}s / 各{len(pair.time)}位相"
            info += f" | 最初の立上り: 順{pair.normal.first_edge/pair.normal.rate:g}s・反転{pair.mirror.first_edge/pair.mirror.rate:g}s"
            if pair.messages:info += " | " + " / ".join(pair.messages)
        elif pair_error and not gauge:
            info += " | 補正: " + pair_error
        self.base_info=info
        self.info.set(info)
        self.render()

    def render(self):
        if not self.graphs:
            return
        old = {}
        if not self.clear_next:
            for i,(key,ax) in enumerate(zip(self.keys,self.axes)):
                bounds=(ax.get_xlim(),ax.get_ylim())
                auto=getattr(self,"auto_limits",{}).get((i,key))
                if auto is None or not np.allclose(np.asarray(bounds),np.asarray(auto),rtol=1e-10,atol=1e-12):
                    old[(i,key)]=bounds
        for span in self.spans:
            span.disconnect_events()
        self.spans=[]
        self.figure.clear()
        count=int(self.layout.get()[0])
        self.axes=list(np.asarray(self.figure.subplots(2,2) if count==4 else self.figure.subplots(count,1),dtype=object).reshape(-1))
        self.keys=[]
        new_auto={}
        for i,ax in enumerate(self.axes):
            key=self.by_label.get(self.choices[i].get(),"drag_time")
            self.keys.append(key)
            graph=self.graphs[key]
            draw_graph(ax,graph,self.settings,self.gauge)
            new_auto[(i,key)]=(ax.get_xlim(),ax.get_ylim())
            if (i,key) in old:
                ax.set_xlim(old[(i,key)][0]); ax.set_ylim(old[(i,key)][1])
            if graph.kind=="time":
                span=SpanSelector(ax,self.select_roi,"horizontal",useblit=False,interactive=True,props=dict(facecolor="orange",alpha=.2))
                self.spans.append(span)
        for i,panel in enumerate(getattr(self,"selector_panels",self.combos)):
            if i<count:panel.grid(row=i//2,column=i%2,columnspan=2 if count==1 else 1,sticky="ew")
            else:panel.grid_remove()
        self.active=min(self.active,count-1)
        reasons=list(dict.fromkeys(self.graphs[key].note for key in self.keys if not self.graphs[key].curves and self.graphs[key].note))
        self.info.set(getattr(self,"base_info","")+(" | 表示条件: "+" / ".join(reasons) if reasons else ""))
        self.auto_limits=new_auto
        self.clear_next=False
        self.figure.suptitle(self.series.path.name,fontsize=11)
        layout_figure(self.figure)
        self.toolbar.update()
        self.set_mode()
        self.canvas.draw_idle()
        self.sync_limit_fields()

    def set_mode(self):
        wanted=self.mode.get()
        current=str(self.toolbar.mode).lower()
        if "zoom" in current and wanted!="拡大ドラッグ":self.toolbar.zoom()
        if "pan" in current and wanted!="移動ドラッグ":self.toolbar.pan()
        current=str(self.toolbar.mode).lower()
        if wanted=="拡大ドラッグ" and "zoom" not in current:self.toolbar.zoom()
        if wanted=="移動ドラッグ" and "pan" not in current:self.toolbar.pan()
        for span in self.spans:span.set_active(wanted=="解析区間選択")

    def click(self,event):
        if event.inaxes in self.axes:
            self.active=self.axes.index(event.inaxes)
            self.sync_limit_fields()

    def sync_limit_fields(self):
        if self.axes:
            ax=self.axes[self.active]
            for var,value in zip(self.limits,(*ax.get_xlim(),*ax.get_ylim())):var.set(f"{value:.7g}")

    def apply_limits(self):
        if not self.axes:return
        try:
            values=[float(v.get()) for v in self.limits]
            if not all(math.isfinite(x) for x in values) or values[0]>=values[1] or values[2]>=values[3]:raise ValueError("範囲の大小を確認してください")
            ax=self.axes[self.active];ax.set_xlim(values[:2]);ax.set_ylim(values[2:]);self.canvas.draw_idle()
        except ValueError as error:messagebox.showerror("表示範囲",str(error))

    def reset_limits(self):
        self.clear_next=True;self.render()

    def window(self,step):
        if not self.axes:return
        graph=self.graphs[self.keys[self.active]]
        if graph.kind not in ("time","phase"):
            messagebox.showinfo("表示範囲","4秒表示は時系列グラフで使用してください");return
        if graph.kind=="phase" and step:
            messagebox.showinfo("表示範囲","位相平均は1周期のグラフです。連続した時間を送る場合は元CSVの時系列を選択してください");return
        ax=self.axes[self.active]
        lo=max(0,ax.get_xlim()[0])
        lo=max(0,lo+step*4)
        ax.set_xlim(lo,lo+4);self.canvas.draw_idle();self.sync_limit_fields()

    def scroll(self,event):
        if event.inaxes not in self.axes or event.xdata is None or event.ydata is None:return
        self.active=self.axes.index(event.inaxes)
        ax=event.inaxes;factor=.8 if event.button=="up" else 1.25
        for get,setter,center in ((ax.get_xlim,ax.set_xlim,event.xdata),(ax.get_ylim,ax.set_ylim,event.ydata)):
            lo,hi=get();setter(center+(lo-center)*factor,center+(hi-center)*factor)
        self.canvas.draw_idle();self.sync_limit_fields()

    def select_roi(self,lo,hi):
        if hi>lo:
            self.start.set(f"{max(0,lo):.7g}");self.end.set(f"{hi:.7g}");self.selection=(max(0,lo),hi)

    def roi_from_view(self):
        if not self.axes:return
        if self.graphs[self.keys[self.active]].kind!="time":
            messagebox.showinfo("解析区間","元CSVの時系列グラフで範囲を取得してください。位相平均グラフの横軸は周期内の時刻です。");return
        self.select_roi(*self.axes[self.active].get_xlim())

    def apply_roi(self,prefix):
        try:
            start,end=float(self.start.get()),float(self.end.get())
            if not math.isfinite(start+end) or start<0 or end<0 or (end and end<=start):raise ValueError("開始・終了時刻を確認してください")
            candidate=replace(self.app.settings,**{prefix+"_start_s":start,prefix+"_end_s":end})
            candidate.validate();self.app.settings=candidate
            self.app.draw_signal()
        except ValueError as error:messagebox.showerror("解析区間",str(error))

    def reset_roi(self):
        for prefix in ("fft","phase"):
            setattr(self.app.settings,prefix+"_start_s",0.0);setattr(self.app.settings,prefix+"_end_s",0.0)
        self.start.set("0");self.end.set("0");self.app.draw_signal()

    def choose_graph(self):
        if not self.graphs:
            messagebox.showinfo("図の一覧","先にCSVを選択してください")
            return
        dialog=tk.Toplevel(self.frame)
        dialog.title("表示する図を選択（1枚表示でも全種類から選択できます）")
        dialog.geometry("860x640")
        search=tk.StringVar()
        current=self.graphs[self.keys[self.active]].label if self.keys else ""
        ttk.Label(dialog,text=f"現在の表示「{current}」を切り替えます。",padding=8).pack(fill="x")
        entry=ttk.Entry(dialog,textvariable=search);entry.pack(fill="x",padx=8,pady=5)
        tree=ttk.Treeview(dialog,columns=("state",),selectmode="browse")
        tree.heading("#0",text="図の種類");tree.heading("state",text="状態")
        tree.column("#0",width=620);tree.column("state",width=150)
        tree.pack(fill="both",expand=True,padx=8,pady=4)
        actions={}
        def populate(*_):
            tree.delete(*tree.get_children());actions.clear();groups={}
            query=search.get().casefold()
            for key,graph in self.graphs.items():
                category=graph_category(key,graph)
                if query and query not in (category+" "+graph.label).casefold():continue
                if category not in groups:groups[category]=tree.insert("","end",text=category,open=True)
                item=tree.insert(groups[category],"end",text=graph.label,values=("表示可" if graph.curves else "データ・条件待ち",))
                actions[item]=("graph",key)
            for attr,label in (("surface_pane","校正平面"),("comparison_pane","校正の適合・残差"),("linear_pane","1次元校正"),("reference_pane","加力CSV")):
                pane=getattr(self.app,attr,None)
                if pane is None:continue
                for i,ax in enumerate(pane.figure.axes):
                    name=f"{label}：{pane.axis_names[i]}"
                    if query and query not in name.casefold():continue
                    if "校正確認" not in groups:groups["校正確認"]=tree.insert("","end",text="校正確認",open=True)
                    item=tree.insert(groups["校正確認"],"end",text=name,values=("表示可",))
                    actions[item]=("pane",attr,i)
        def select(*_):
            selection=tree.selection()
            action=actions.get(selection[0]) if selection else None
            if action is None:return
            if action[0]=="graph":
                self.select_graph(action[1])
            else:
                pane=getattr(self.app,action[1]);pane.focus.set(pane.axis_names[action[2]]);pane.apply_focus()
                self.app.notebook.select(pane.frame)
            dialog.destroy()
        search.trace_add("write",populate)
        tree.bind("<Double-1>",select);tree.bind("<Return>",select)
        ttk.Button(dialog,text="選択した図を表示",command=select).pack(pady=8)
        populate();entry.focus_set()

    def view_metadata(self):
        return dict(file=self.source,graphs=self.keys,voltage_display=getattr(self,"variant","raw"),
            phase_display_mode=self.phase_mode.get() if hasattr(self,"phase_mode") else "単独測定",
            legend_placement="outside right of each plot",
            limits=[dict(x=ax.get_xlim(),y=ax.get_ylim()) for ax in self.axes],
            source_sha256=self.series.sha256,calibration_matrix=self.fit.matrix if self.fit else None,
            settings=asdict(self.app.settings),pair=pair_metadata(self.pair) if self.pair else None,
            graph_sources={key:self.graphs[key].provenance for key in self.keys},
            fft_interval_s=[self.app.settings.fft_start_s,self.app.settings.fft_end_s],
            correction_interval_s=[self.app.settings.phase_start_s,self.app.settings.phase_end_s])

    def redraw(self):
        self.canvas.draw_idle()

    def clear(self):
        for span in self.spans:span.disconnect_events()
        self.spans=[];self.axes=[];self.graphs={};self.keys=[]
        self.figure.clear();self.figure.text(.5,.5,"Select a CSV",ha="center");self.redraw()

    def save_view(self):
        if not self.graphs:return
        filename=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png"),("SVG","*.svg")])
        if filename:
            self.figure.savefig(filename,dpi=180,bbox_inches="tight")
            write_json(Path(filename).with_suffix(".view.json"),self.view_metadata())

    def save_correction(self):
        if self.pair is None:
            messagebox.showinfo("位置補正","同じCP番号の2位置・校正式・CH8基準が揃った後に保存できます")
            return
        directory=filedialog.askdirectory(title="補正CSVと使用区間の保存先")
        if directory:
            export_pair(self.pair,Path(directory)/self.pair.repeat)
