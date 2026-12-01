"""CSV parsing, affine force calibration, spectra and safe file watching.

No GUI dependency: the same calculations are available from the command line.
CSV columns in Settings are ONE based, matching the logger's documentation.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from dataclasses import InitVar, asdict, dataclass, field, replace
from pathlib import Path

import numpy as np


class DataError(ValueError):
    pass


@dataclass
class Settings:
    sample_rate_hz: float = 100.0
    use_header_sample_rate: bool = True
    strain_header_rows: int = 28
    force_header_rows: int = 6
    drag_column: int = 6
    lift_column: int = 7
    force_column: int = 2
    calibration_samples: int = 100
    encoding: str = "auto"
    force_scale_to_n: float = 1.0
    # Accept the old setting on load, but never subtract 0000F from force-gauge values.
    calibration_force_relative: InitVar[bool] = False
    settle_seconds: float = 1.5
    poll_seconds: float = 1.0
    preview_growing: bool = True
    fft_window: str = "hann"
    remove_mean: bool = True
    fft_points: int = 0
    fft_start_s: float = 0.0
    fft_end_s: float = 0.0
    max_frequency_hz: float = 0.0
    model_method: str = "matrix"
    auto_threshold_percent: float = 5.0
    measurement_location: str = "model"
    gauge_arm_mm: float = 154.0
    model_arm_mm: float = 591.0
    rho_kg_m3: float = 997.876
    velocity_m_s: float = 0.049
    chord_m: float = 0.05
    span_m: float = 0.398
    normal_filename_template: str = "force{cp}.CSV"
    mirror_filename_template: str = "force2{cp}.CSV"
    repeat_marker: str = "_CP"
    normal_calibration_group: str = "calib"
    mirror_calibration_group: str = "calib2"
    normal_calibration_file: str = ""
    mirror_calibration_file: str = ""
    phase_period_s: float = 4.0
    phase_trigger_column: int = 12
    phase_threshold_v: float = 2.8
    phase_offset_deg: float = 90.0
    phase_start_s: float = 0.0
    phase_end_s: float = 0.0
    mirror_drag_sign: int = 1
    mirror_lift_sign: int = 1
    lowpass_enabled: bool = False
    lowpass_cutoff_hz: float = 2.0
    lowpass_order: int = 4

    def validate(self):
        values = asdict(self)
        for name, value in values.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise DataError(f"{name}: 有限の数値を指定してください")
        for name in ("sample_rate_hz", "poll_seconds", "auto_threshold_percent",
                     "gauge_arm_mm", "model_arm_mm", "rho_kg_m3", "velocity_m_s", "chord_m", "span_m"):
            if values[name] <= 0:
                raise DataError(f"{name}: 正の値を指定してください")
        for name in ("drag_column", "lift_column", "force_column", "calibration_samples"):
            if not isinstance(values[name], int) or values[name] < 1:
                raise DataError(f"{name}: 1以上の整数を指定してください")
        for name in ("strain_header_rows", "force_header_rows", "fft_points"):
            if not isinstance(values[name], int) or values[name] < 0:
                raise DataError(f"{name}: 0以上の整数を指定してください")
        for name in ("settle_seconds", "fft_start_s", "fft_end_s", "max_frequency_hz"):
            if values[name] < 0:
                raise DataError(f"{name}: 0以上を指定してください")
        if self.drag_column == self.lift_column:
            raise DataError("抗力・揚力の電圧列は別々に指定してください")
        if self.fft_end_s and self.fft_end_s <= self.fft_start_s:
            raise DataError("FFT終了時刻は開始時刻より後にしてください")
        if self.fft_points in (1, 2, 3):
            raise DataError("FFT点数は0（全点）または4以上にしてください")
        if self.force_scale_to_n <= 0:
            raise DataError("力CSVのNへの換算倍率は正の値にしてください")
        if self.fft_window not in ("hann", "rectangular"):
            raise DataError("窓関数はhannまたはrectangularです")
        if self.model_method not in ("matrix", "linear", "auto"):
            raise DataError("校正方式はmatrix / linear / autoです")
        if self.measurement_location not in ("gauge", "model"):
            raise DataError("測定位置はgaugeまたはmodelです")
        if not self.repeat_marker or any(x in self.repeat_marker for x in ('/', '\\', '*', '?', '{', '}')):
            raise DataError("繰返し記号は_CP等の固定文字で指定してください")
        for template in (self.normal_filename_template, self.mirror_filename_template):
            compile_measurement_template(template, self.repeat_marker)
        for orientation in ("normal", "mirror"):
            template = getattr(self, orientation + "_filename_template")
            for suffix in ("", self.repeat_marker + "0", self.repeat_marker + "1", self.repeat_marker + "42"):
                classify_measurement(template.replace("{cp}", suffix), self)
        if any(not isinstance(getattr(self,k),str) for k in ("normal_calibration_group","mirror_calibration_group","normal_calibration_file","mirror_calibration_file")):
            raise DataError("校正グループ名と校正ファイルは文字列で指定してください")
        if not self.normal_calibration_group.strip() or not self.mirror_calibration_group.strip():
            raise DataError("位置別の既定校正グループ名を指定してください")
        if self.phase_period_s <= 0 or not isinstance(self.phase_trigger_column, int) or self.phase_trigger_column < 1:
            raise DataError("位相平均の周期とトリガー列は正の値にしてください")
        if self.phase_start_s < 0 or self.phase_end_s < 0 or (self.phase_end_s and self.phase_end_s <= self.phase_start_s):
            raise DataError("補正に使う区間の開始・終了を確認してください")
        if self.mirror_drag_sign not in (-1, 1) or self.mirror_lift_sign not in (-1, 1):
            raise DataError("反転位置の符号は+1または-1です")
        if self.lowpass_cutoff_hz<=0 or not isinstance(self.lowpass_order,int) or not 1<=self.lowpass_order<=12:
            raise DataError("LPFの遮断周波数は正、次数は1～12の整数にしてください")

    @property
    def force_ratio(self):
        return self.gauge_arm_mm / self.model_arm_mm if self.measurement_location == "model" else 1.0

    @property
    def coefficient_denominator(self):
        return 0.5 * self.rho_kg_m3 * self.velocity_m_s ** 2 * self.chord_m * self.span_m


def fingerprint(path):
    st = Path(path).stat()
    return st.st_size, st.st_mtime_ns, st.st_ino


@dataclass(frozen=True)
class MeasurementName:
    orientation: str
    repeat_id: str
    repeat_number: int | None
    filename: str


def compile_measurement_template(template, marker):
    if (not isinstance(template, str) or not template.lower().endswith(".csv")
            or any(c in template for c in ('/', '\\', '*', '?')) or template.count("{cp}") > 1
            or any(c in template.replace("{cp}", "") for c in ('{', '}'))):
        raise DataError("測定ファイル名はforce{cp}.CSV等で指定してください。{cp}は省略または繰返し記号＋番号になります")
    expression = re.escape(template).replace(re.escape("{cp}"), "(?:" + re.escape(marker) + r"(?P<repeat>[0-9]+))?")
    return re.compile("^" + expression + "$", re.IGNORECASE)


def classify_measurement(path, settings):
    filename = Path(path).name
    matches = []
    for orientation in ("normal", "mirror"):
        template = getattr(settings, orientation + "_filename_template")
        match = compile_measurement_template(template, settings.repeat_marker).fullmatch(filename)
        if match:
            digits = match.groupdict().get("repeat")
            number = int(digits) if digits is not None else None
            matches.append(MeasurementName(orientation, "base" if number is None else "CP" + str(number), number, filename))
    if len(matches) > 1:
        raise DataError(f"順位置と鏡像反転位置の命名設定が重複しています: {filename}")
    return matches[0] if matches else None


def resolve_calibration_group(groups, requested):
    """Prefer the exact configured name; support the previous folder names."""
    if requested in groups:return requested
    matches=[name for name in groups if name.casefold()==requested.casefold()]
    if len(matches)==1:return matches[0]
    if len(matches)>1:raise DataError("校正フォルダ名の大文字小文字が重複しています")
    aliases={"calib":"calib_force","calib2":"calib_force2","calib_force":"calib","calib_force2":"calib2"}
    alias=aliases.get(requested.casefold())
    matches=[name for name in groups if alias and name.casefold()==alias]
    if len(matches)>1:raise DataError("校正フォルダ名の候補が重複しています")
    return matches[0] if matches else None


def swap_calibration_sources(settings):
    return replace(settings,normal_calibration_group=settings.mirror_calibration_group,
                   mirror_calibration_group=settings.normal_calibration_group,
                   normal_calibration_file=settings.mirror_calibration_file,
                   mirror_calibration_file=settings.normal_calibration_file)


def group_measurements(paths, settings):
    groups = {}
    for path in paths:
        name = classify_measurement(path, settings)
        if name is None:
            continue
        group = groups.setdefault(name.repeat_id, {})
        if name.orientation in group:
            raise DataError(f"同じ位置・繰返し番号のCSVが重複: {group[name.orientation]} / {Path(path)}")
        group[name.orientation] = Path(path)
    return dict(sorted(groups.items(), key=lambda item: (-1 if item[0] == "base" else int(item[0][2:]))))


def export_measurement_pairs(paths, directory, settings, models=None, counts=None, states=None):
    models, counts, states = models or {}, counts or {}, states or {}
    rows = []
    for repeat, group in group_measurements(paths, settings).items():
        normal, mirror = group.get("normal"), group.get("mirror")
        rows.append([repeat, str(normal or ""), str(mirror or ""), "complete" if normal and mirror else "waiting",
                     models.get(normal, ""), models.get(mirror, ""), counts.get(normal, ""), counts.get(mirror, ""),
                     states.get(normal, ""), states.get(mirror, "")])
    write_csv(Path(directory) / "measurement_pairing.csv",
              ["Repeat", "Normal_File", "Mirror_File", "Pair_Status", "Normal_Calibration", "Mirror_Calibration",
               "Normal_Samples", "Mirror_Samples", "Normal_State", "Mirror_State"], rows)


@dataclass
class Series:
    path: Path
    values: np.ndarray
    encoding: str
    sha256: str
    signature: tuple
    warnings: list[str] = field(default_factory=list)
    logger_metadata: dict = field(default_factory=dict)
    trigger: np.ndarray | None = None


def series_settings(series, settings):
    rate = series.logger_metadata.get("sample_rate_hz") if settings.use_header_sample_rate else None
    return replace(settings, sample_rate_hz=rate) if rate else settings


def lowpass_design(sample_rate, cutoff, order):
    if not (0<cutoff<sample_rate/2):
        raise DataError(f"LPF遮断周波数は0～{sample_rate/2:g} Hz未満にしてください")
    if not isinstance(order,int) or not 1<=order<=12:raise DataError("LPF次数は1～12です")
    try:
        from scipy.signal import butter
    except ImportError as error:
        raise DataError("LPFにはSciPyが必要です。pip install -r requirements.txtを実行してください") from error
    # Prewarp so the forward/backward COMBINED response is -3 dB at the requested cutoff.
    correction=(np.sqrt(2)-1)**(1/(2*order))
    design_cutoff=sample_rate/np.pi*np.arctan(np.tan(np.pi*cutoff/sample_rate)/correction)
    sos=butter(order,design_cutoff,btype="lowpass",fs=sample_rate,output="sos")
    padlen=int(3*(2*len(sos)+1-min(np.sum(sos[:,2]==0),np.sum(sos[:,5]==0))))
    return sos,float(design_cutoff),padlen


def analysis_voltage(series, settings, enabled=None):
    enabled=settings.lowpass_enabled if enabled is None else enabled
    if not enabled:return series.values,dict(enabled=False)
    rate=series_settings(series,settings).sample_rate_hz
    sos,design_cutoff,padlen=lowpass_design(rate,settings.lowpass_cutoff_hz,settings.lowpass_order)
    if len(series.values)<=padlen:
        raise DataError(f"LPFには{padlen+1}点以上必要です（現在{len(series.values)}点）")
    from scipy.signal import sosfiltfilt
    values=sosfiltfilt(sos,series.values,axis=0,padtype="odd",padlen=padlen)
    if not np.all(np.isfinite(values)):raise DataError("LPFの出力が非有限値です")
    return values,dict(enabled=True,method="Butterworth SOS forward/backward",zero_phase=True,
                       order_per_pass=settings.lowpass_order,effective_order=2*settings.lowpass_order,
                       cutoff_hz=settings.lowpass_cutoff_hz,cutoff_definition="combined -3 dB",
                       design_cutoff_hz=design_cutoff,sample_rate_hz=rate,padtype="odd",padlen=padlen,
                       coefficients_sos=sos,
                       applied_to="full original voltage record before interval selection and calibration",
                       trigger_filtered=False)


def detect_channel_layout(lines):
    """Find the data header, excluding per-amplifier CH1/CH2 setting rows."""
    layouts=[]
    for line in lines:
        fields=next(csv.reader([line]))
        pairs=[]
        for column,value in enumerate(fields,1):
            match=re.fullmatch(r"CH\s*([1-9][0-9]*)",value.strip(),re.IGNORECASE)
            if match:pairs.append((int(match[1]),column))
        if len({ch for ch,_ in pairs})<2:continue
        if len(dict(pairs))!=len(pairs):raise DataError("CSVのデータヘッダーでCH番号が重複しています")
        first=fields[0].strip().lower() if fields else ""
        priority=int(first in ("番号","no.","no","index","number","sample","sample index"))
        layouts.append((priority,len(pairs),dict(pairs)))
    if not layouts:return {}
    best=max((priority,count) for priority,count,_ in layouts)
    candidates=[layout for priority,count,layout in layouts if (priority,count)==best]
    if any(layout!=candidates[0] for layout in candidates):raise DataError("CSVヘッダーのCH配置が一致しません")
    return candidates[0]


def input_label(series, role, short=False):
    info=series.logger_metadata.get("input_roles",{}).get(role,{})
    channel=info.get("channel")
    column=info.get("column")
    if short:return f"CH{channel}" if channel is not None else f"column {column}" if column else role
    return f"CH{channel}（列{column}）" if channel is not None else f"列{column}" if column else role


def read_series(path, settings: Settings, force=False, allow_partial=False):
    """Never discard an interior bad sample: it would change the FFT time base."""
    path = Path(path)
    before = fingerprint(path)
    raw = path.read_bytes()
    if fingerprint(path) != before:
        raise DataError(f"書込中です（次回再読込）: {path.name}")
    encodings = ("utf-8-sig", "cp932", "utf-16") if settings.encoding == "auto" else (settings.encoding,)
    text = None
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
            if "\x00" in text:
                continue
            break
        except (UnicodeError, LookupError):
            text = None
    if text is None or "\x00" in text:
        raise DataError(f"文字コードを判定できません: {path.name}")
    lines = text.splitlines()
    skip = settings.force_header_rows if force else settings.strain_header_rows
    columns = [settings.force_column - 1] if force else [settings.drag_column - 1, settings.lift_column - 1]
    if len(lines) <= skip:
        raise DataError(f"ヘッダー以降のデータがありません: {path.name}")
    logger_metadata = {}
    if not force:
        layout=detect_channel_layout(lines[:skip])
        logger_metadata["channel_layout"]=layout
        reverse={column:channel for channel,column in layout.items()}
        logger_metadata["input_roles"]={role:dict(column=column,channel=reverse.get(column)) for role,column in
            (("drag",settings.drag_column),("lift",settings.lift_column),("trigger",settings.phase_trigger_column))}
        for line in lines[:skip]:
            fields = next(csv.reader([line]))
            if len(fields) < 2:
                continue
            key, value = fields[0].strip(), fields[1].strip()
            if key in ("ベンダ", "モデル", "測定間隔", "測定点数"):
                logger_metadata[key] = value
            if key == "測定間隔":
                match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(us|µs|μs|ms|s|min)", value, re.IGNORECASE)
                if match:
                    unit_scale = {"us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ms": 1e-3, "s": 1.0, "min": 60.0}
                    interval = float(match[1]) * unit_scale[match[2].lower()]
                    if interval > 0:
                        logger_metadata["sample_rate_hz"] = 1.0 / interval
                        if not settings.use_header_sample_rate and not math.isclose(settings.sample_rate_hz, 1.0 / interval, rel_tol=1e-6):
                            raise DataError(f"{path.name}: CSVヘッダーは{1/interval:g} Hz、設定は{settings.sample_rate_hz:g} Hzです。設定を合わせてください")
    rows, warnings, trigger_rows = [], [], []
    for index, line in enumerate(lines[skip:], start=skip):
        # Empty lines at the end are allowed, gaps within a record are errors.
        if not line.strip() and all(not x.strip() for x in lines[index:]):
            break
        try:
            fields = next(csv.reader([line], strict=True))
            row = [float(fields[c].strip()) for c in columns]
            if not np.all(np.isfinite(row)):
                raise ValueError("非有限値")
        except (ValueError, IndexError, csv.Error) as error:
            if allow_partial and index == len(lines) - 1 and not text.endswith(("\n", "\r")):
                warnings.append("未完了の末尾1行はプレビューから除外しました")
                break
            raise DataError(f"{path.name}:{index + 1}: 列または数値が不正です ({error})") from error
        rows.append(row)
        if not force:
            try:
                trigger_rows.append(float(fields[settings.phase_trigger_column - 1].strip()))
            except (IndexError, ValueError):
                trigger_rows.append(float("nan"))
    if not rows:
        raise DataError(f"読み取れるデータがありません: {path.name}")
    values = np.asarray(rows, dtype=float)
    if force:
        values *= settings.force_scale_to_n
    return Series(path, values, encoding, hashlib.sha256(raw).hexdigest(), before, warnings, logger_metadata,
                  np.asarray(trigger_rows) if not force else None)


@dataclass
class Point:
    axis: str
    prefix: str
    strain: Series
    force: Series
    voltage: np.ndarray
    applied: np.ndarray
    voltage_std: np.ndarray
    force_std: float
    strain_count: int
    force_count: int


def calibration_groups(root):
    """Only direct Drag/Lift children and direct calibration-group children."""
    root = Path(root)
    if not root.is_dir():
        raise DataError("入力フォルダがありません")
    def is_group(folder):
        return any(p.is_dir() and p.name.lower() in ("drag", "lift") for p in folder.iterdir())
    if is_group(root):
        return {root.name: root}
    return {p.name: p for p in sorted(root.iterdir()) if p.is_dir() and is_group(p)}


def pair_paths(folder):
    strain, force = {}, {}
    if not folder.is_dir():
        return {}, [f"{folder.name}: フォルダ待ち"]
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue
        stem = path.stem.lower()
        is_force = stem.endswith("f")
        key = stem[:-1] if is_force else stem
        target = force if is_force else strain
        if key in target:
            raise DataError(f"同じ校正点のCSVが重複: {target[key].name} / {path.name}")
        target[key] = path
    warnings = [f"{folder.name}/{key}: {'電圧' if key not in strain else '力'}CSV待ち"
                for key in sorted(strain.keys() ^ force.keys())]
    return {key: (strain[key], force[key]) for key in sorted(strain.keys() & force.keys())}, warnings


def force_reference_paths(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return [p.resolve() for child in folder.iterdir() if child.is_dir() and child.name.casefold() in ("drag", "lift")
            for p in child.iterdir() if p.is_file() and p.suffix.casefold() == ".csv" and p.stem.casefold() == "0000f"]


def force_reference_warnings(references):
    return [info["message"] for info in references.values() if info["status"] != "ready"]


def read_force_references(folder, settings, stable=None):
    """Read each force gauge's 0000F for display/provenance; never use it as a subtraction."""
    folder = Path(folder).resolve()
    children = {p.name.casefold(): p for p in folder.iterdir() if p.is_dir()} if folder.is_dir() else {}
    references = {}
    for axis in ("Drag", "Lift"):
        child = children.get(axis.casefold(), folder / axis)
        paths = [p for p in child.iterdir() if p.is_file() and p.suffix.casefold() == ".csv"
                 and p.stem.casefold() == "0000f"] if child.is_dir() else []
        info = dict(folder=str(folder), path=str(child / "0000F.csv"), status="missing",
                    message=f"{folder.name}/{axis}/0000F.csvがありません（フォースゲージ基準記録）",
                    used_for_subtraction=False)
        if len(paths) > 1:
            info.update(status="invalid", message=f"{folder.name}/{axis}: 0000F.csvが重複しています")
        elif paths:
            path = paths[0].resolve();info["path"] = str(path)
            if stable is not None and path not in stable:
                info.update(status="pending", message=f"{folder.name}/{axis}/0000F.csvの書込完了待ち")
            else:
                try:
                    series = read_series(path, settings, force=True)
                    values = series.values[:settings.calibration_samples, 0]
                    info.update(status="ready", message="読込済み（校正値からは差し引きません）",
                                mean_n=float(values.mean()), std_n=float(values.std(ddof=1)) if len(values)>1 else None,
                                samples=len(values), sha256=series.sha256)
                except (OSError, ValueError) as error:
                    info.update(status="invalid", message=f"{folder.name}/{axis}/0000F.csvを読めません: {error}")
        references[axis] = info
    return references


def collect_points(folder, settings, stable=None, force_references=None):
    points, warnings = [], []
    references = read_force_references(folder, settings, stable) if force_references is None else force_references
    warnings.extend(force_reference_warnings(references))
    children = {p.name.lower(): p for p in Path(folder).iterdir() if p.is_dir()}
    for axis in ("Drag", "Lift"):
        pairs, messages = pair_paths(children.get(axis.lower(), Path(folder) / axis))
        warnings += messages
        for prefix, (strain_path, force_path) in pairs.items():
            if stable is not None and not all(p.resolve() in stable for p in (strain_path, force_path)):
                warnings.append(f"{axis}/{prefix}: 書込完了待ち")
                continue
            strain = read_series(strain_path, settings)
            force = read_series(force_path, settings, force=True)
            v, f = strain.values[:settings.calibration_samples], force.values[:settings.calibration_samples, 0]
            force.logger_metadata["calibration_force_basis"] = "csv_value"
            force.logger_metadata["force_gauge_baseline"] = references.get(axis)
            applied = np.zeros(2)
            applied[0 if axis == "Drag" else 1] = f.mean()
            points.append(Point(axis, prefix, strain, force, v.mean(axis=0), applied,
                                v.std(axis=0, ddof=1) if len(v) > 1 else np.full(2, np.nan),
                                float(f.std(ddof=1)) if len(f) > 1 else float("nan"), len(v), len(f)))
    return points, warnings


def metrics(observed, predicted):
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    residual = predicted - observed
    total = np.sum((observed - observed.mean()) ** 2)
    span = np.ptp(observed)
    return dict(n=len(observed), bias=float(residual.mean()), rmse=float(np.sqrt(np.mean(residual ** 2))),
                max_abs=float(np.max(np.abs(residual))),
                r2=float(1 - np.sum(residual ** 2) / total) if total > 0 else None,
                nrmse_percent=float(100 * np.sqrt(np.mean(residual ** 2)) / span) if span > 0 else None)


@dataclass
class Fit:
    method: str
    matrix: np.ndarray
    condition: float
    stats: dict
    voltage_columns: tuple | None = None
    force_basis: str | None = None

    def predict(self, voltages):
        return np.asarray(voltages) @ self.matrix[:, :2].T + self.matrix[:, 2]


def fit_points(points, method):
    if not points:
        raise DataError("校正ペア待ち")
    v = np.asarray([p.voltage for p in points])
    target = np.asarray([p.applied for p in points])
    x = np.column_stack((v, np.ones(len(v))))
    if method == "matrix":
        if len(points) < 3:
            raise DataError("行列校正には3ペア以上が必要です")
        singular = np.linalg.svd(x, compute_uv=False)
        if singular[-1] <= singular[0] * 1e-12:
            raise DataError("行列校正: 電圧の独立性が不足しています")
        matrix = np.linalg.lstsq(x, target, rcond=1e-12)[0].T
        condition = float(singular[0] / singular[-1])
    elif method == "linear":
        matrix = np.zeros((2, 3))
        condition = 0.0
        for component, axis in enumerate(("Drag", "Lift")):
            indices = [i for i, p in enumerate(points) if p.axis == axis]
            if len(indices) < 2:
                raise DataError(f"1次元校正: {axis}に2ペア以上が必要です")
            design = np.column_stack((v[indices, component], np.ones(len(indices))))
            singular = np.linalg.svd(design, compute_uv=False)
            if singular[-1] <= singular[0] * 1e-12:
                raise DataError(f"1次元校正: {axis}の電圧変化が不足しています")
            slope, intercept = np.linalg.lstsq(design, target[indices, component], rcond=1e-12)[0]
            matrix[component, component], matrix[component, 2] = slope, intercept
            condition = max(condition, float(singular[0] / singular[-1]))
    else:
        raise DataError("未知の校正方式")
    if not np.all(np.isfinite(matrix)):
        raise DataError("校正係数が有限値ではありません")
    fitted = x @ matrix.T
    stats = {}
    for c, axis in enumerate(("Drag", "Lift")):
        loaded = np.array([p.axis == axis for p in points])
        stats[axis] = {}
        for name, mask in (("all", np.ones(len(points), dtype=bool)), ("loaded", loaded), ("unloaded", ~loaded)):
            if mask.any():
                stats[axis][name] = metrics(target[mask, c], fitted[mask, c])
    roles=points[0].strain.logger_metadata.get("input_roles",{})
    columns=tuple(roles[r]["column"] for r in ("drag","lift")) if all(r in roles for r in ("drag","lift")) else None
    bases = {p.force.logger_metadata.get("calibration_force_basis", "csv_value") for p in points}
    if len(bases) != 1:
        raise DataError("校正点の力の基準が混在しています")
    return Fit(method, matrix, condition, stats, columns, bases.pop())


@dataclass
class Calibration:
    name: str
    points: list[Point]
    fits: dict[str, Fit]
    selected: str | None
    messages: list[str]
    force_references: dict = field(default_factory=dict)

    @property
    def active(self):
        return self.fits.get(self.selected)


def build_calibration(name, points, settings, warnings=(), force_references=None):
    fits, messages = {}, list(warnings)
    if force_references is None:
        force_references = {p.axis: p.force.logger_metadata["force_gauge_baseline"] for p in points
                            if p.force.logger_metadata.get("force_gauge_baseline") is not None}
    for method in ("matrix", "linear"):
        try:
            fits[method] = fit_points(points, method)
        except DataError as error:
            messages.append(str(error))
    selected = settings.model_method
    if selected == "auto":
        selected = "matrix" if "matrix" in fits else "linear"
        if "matrix" in fits:
            errors = [fits["matrix"].stats.get(axis, {}).get("loaded", {}).get("nrmse_percent")
                      for axis in ("Drag", "Lift")]
            if any(e is not None and e > settings.auto_threshold_percent for e in errors):
                if "linear" in fits:
                    def score(fit):
                        values = [fit.stats.get(a, {}).get("loaded", {}).get("nrmse_percent") for a in ("Drag", "Lift")]
                        return float(np.sqrt(np.mean(np.square(values)))) if all(v is not None for v in values) else float("inf")
                    if score(fits["linear"]) < score(fits["matrix"]):
                        selected = "linear"
                        messages.append(f"自動切替: 閾値{settings.auto_threshold_percent:g}%超で、加力2成分のNRMSE二乗平均平方根が改善するため1次元を選択")
                    else:
                        messages.append("行列の誤差が閾値を超過しましたが、1次元では加力点の総合誤差が改善しないため行列を維持")
                else:
                    messages.append("自動切替条件を超過しましたが1次元校正に必要な点が不足しています")
    if selected not in fits:
        selected = None
    if selected == "linear":
        messages.append("1次元校正は他成分の電圧を使いません。非加力成分の誤差も確認してください")
    return Calibration(name, points, fits, selected, messages, force_references)


def load_fit(path):
    path = Path(path)
    columns=None
    force_basis=None
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("force_location") != "gauge" or obj.get("force_unit") != "N":
            raise DataError("ゲージ位置・N単位の校正JSONを選択してください")
        matrix = np.asarray(obj["matrix"], dtype=float)
        method = obj.get("method", "external")
        saved=obj.get("settings",{})
        force_basis=obj.get("calibration_force_basis")
        if force_basis is None and "calibration_force_relative" in saved:
            force_basis="relative_0000" if saved["calibration_force_relative"] else "csv_value"
        columns=obj.get("voltage_columns")
        if columns is None and "drag_column" in saved and "lift_column" in saved:
            columns=(saved["drag_column"],saved["lift_column"])
        if columns is not None:columns=tuple(columns)
    else:
        data = np.loadtxt(path)
        if data.shape == (2, 3):
            matrix, method = data, "external_matrix"
        elif data.size == 4:
            ds, di, ls, li = data.ravel()
            matrix, method = np.array([[ds, 0, di], [0, ls, li]]), "external_linear"
        else:
            raise DataError("校正DATは2行×3列または4係数（傾きD,切片D,傾きL,切片L）です")
    if matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
        raise DataError("校正行列が不正です")
    return Fit(method, matrix, float("nan"), {}, columns, force_basis)


@dataclass
class Spectrum:
    frequency: np.ndarray
    amplitude: np.ndarray
    psd: np.ndarray
    real: np.ndarray
    imag: np.ndarray
    n: int
    start_index: int
    end_index: int
    df_hz: float
    means: np.ndarray


def spectrum(values, settings):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    start = int(math.ceil(settings.fft_start_s * settings.sample_rate_hz - 1e-10))
    end = min(len(values), int(math.ceil(settings.fft_end_s * settings.sample_rate_hz - 1e-10))) if settings.fft_end_s else len(values)
    if settings.fft_points:
        start = max(start, end - settings.fft_points)
    x = values[start:end].copy()
    if len(x) < 4:
        raise DataError("FFT区間に4点以上が必要です")
    if not np.all(np.isfinite(x)):
        raise DataError("FFT入力に非有限値があります")
    n = len(x)
    means = x.mean(axis=0)
    if settings.remove_mean:
        x -= means
    # Periodic Hann gives coherent-gain correction and a bin-centred sinusoid amplitude.
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n) if settings.fft_window == "hann" else np.ones(n)
    transformed = np.fft.rfft(x * window[:, None], axis=0)
    scale = np.full(len(transformed), 2.0)
    scale[0] = 1.0
    if n % 2 == 0:
        scale[-1] = 1.0
    normalized = transformed / window.sum()
    amplitude = abs(normalized) * scale[:, None]
    psd = abs(transformed) ** 2 / (settings.sample_rate_hz * np.sum(window ** 2)) * scale[:, None]
    return Spectrum(np.fft.rfftfreq(n, 1 / settings.sample_rate_hz), amplitude, psd,
                    normalized.real, normalized.imag, n, start, end, settings.sample_rate_hz / n, means)


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8-sig" if path.suffix == ".csv" else "utf-8")
    os.replace(temp, path)


def write_csv(path, header, rows):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def json_safe(obj):
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.integer, np.floating)):
        return json_safe(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    return obj


def write_json(path, obj):
    atomic_text(path, json.dumps(json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False))


def calibration_metadata(calibration, fit, settings):
    return dict(schema_version=1, generated_at=datetime.now(timezone.utc).isoformat(), name=calibration.name, method=fit.method, matrix=fit.matrix,
                force_location="gauge", force_unit="N", condition_number=fit.condition,
                voltage_columns=[settings.drag_column,settings.lift_column],
                calibration_voltage_processing="raw mean; no low-pass filtering applied to calibration fit",
                calibration_force_basis=fit.force_basis,
                force_gauge_reference_readings=calibration.force_references,
                statistics=fit.stats, settings=asdict(settings), warnings=calibration.messages,
                validation="in-sample fit, not independent validation", sources=[
                    dict(axis=p.axis, prefix=p.prefix, strain=str(p.strain.path), force=str(p.force.path),
                         strain_sha256=p.strain.sha256, force_sha256=p.force.sha256,
                         force_gauge_reference=p.force.logger_metadata.get("force_gauge_baseline"),
                         strain_samples=p.strain_count, force_samples=p.force_count) for p in calibration.points])


def export_calibration(calibration, directory, settings):
    directory = Path(directory)
    for method, fit in calibration.fits.items():
        write_json(directory / f"calibration_{method}.json", calibration_metadata(calibration, fit, settings))
        atomic_text(directory / f"calibration_{method}.dat", "\n".join("\t".join(format(v, ".17g") for v in row) for row in fit.matrix) + "\n")
        if method == "linear":
            k = fit.matrix
            atomic_text(directory / "calibration_value.dat", "\t".join(format(v, ".17g") for v in (k[0,0], k[0,2], k[1,1], k[1,2])) + "\n")
    if calibration.active:
        write_json(directory / "calibration_selected.json", calibration_metadata(calibration, calibration.active, settings))
        atomic_text(directory / "calibration_selected.dat", "\n".join("\t".join(format(v, ".17g") for v in row) for row in calibration.active.matrix) + "\n")
    rows = []
    for p in calibration.points:
        for method, fit in calibration.fits.items():
            predicted = fit.predict(p.voltage)
            rows.append([p.axis, p.prefix, method, p.strain_count, p.force_count, *p.voltage, *p.voltage_std,
                         p.force_std, *p.applied, *predicted, *(predicted - p.applied), str(p.strain.path), str(p.force.path),
                         float(p.force.values[:p.force_count, 0].mean()),
                         (p.force.logger_metadata.get("force_gauge_baseline") or {}).get("mean_n", ""),
                         p.force.logger_metadata.get("calibration_force_basis", "csv_value")])
    write_csv(directory / "calibration_points.csv",
              ["Axis", "Prefix", "Method", "Strain_Count", "Force_Count", "Mean_VD_V", "Mean_VL_V",
               "Std_VD_V", "Std_VL_V", "Std_Force_N", "Applied_Drag_N", "Applied_Lift_N", "Predicted_Drag_N", "Predicted_Lift_N",
               "Residual_Drag_N", "Residual_Lift_N", "Strain_File", "Force_File", "Raw_Force_CSV_Mean_N", "Force_Gauge_Reference_Reading_N", "Force_Basis"], rows)
    write_csv(directory / "calibration_metrics.csv", ["Method", "Component", "Scope", "Count", "Bias_N", "RMSE_N", "MaxAbs_N", "R2", "NRMSE_percent"],
              ([method, axis, scope, stat["n"], stat["bias"], stat["rmse"], stat["max_abs"], stat["r2"], stat["nrmse_percent"]]
               for method, fit in calibration.fits.items() for axis, scopes in fit.stats.items() for scope, stat in scopes.items()))


def export_series(series, fit, directory, settings, gauge=False, calibration_source="", save_fft=True):
    directory = Path(directory)
    if fit and fit.voltage_columns and tuple(fit.voltage_columns)!=(settings.drag_column,settings.lift_column):
        raise DataError("校正式の入力CHと現在の列設定が異なります。新しいCHで校正を再計算してください")
    expected_basis = "csv_value"
    if fit and fit.force_basis is not None and fit.force_basis != expected_basis:
        raise DataError("校正式の力の基準が異なります。力CSVをそのまま使う校正式を再計算してください")
    configured_settings = settings
    settings = series_settings(series, settings)
    force = fit.predict(series.values) if fit else None
    ratio = 1.0 if gauge else settings.force_ratio
    if force is not None:
        force *= ratio
    time_s = np.arange(len(series.values)) / settings.sample_rate_hz
    columns = ["Time_s", "VD_V", "VL_V"]
    arrays = [time_s[:, None], series.values]
    location = "gauge" if gauge else settings.measurement_location
    if force is not None:
        columns += [f"Drag_{location}_N", f"Lift_{location}_N"]
        arrays.append(force)
        if location == "model":
            columns += ["Cd", "Cl"]
            arrays.append(force / settings.coefficient_denominator)
    spectrum_arrays=[series.values]+([force] if force is not None else [])
    spectrum_labels=["VD_V","VL_V"]+([f"Drag_{location}_N",f"Lift_{location}_N"] if force is not None else [])
    filter_info=dict(enabled=False)
    if settings.lowpass_enabled:
        filtered,filter_info=analysis_voltage(series,settings)
        columns += ["VD_LPF_V","VL_LPF_V"];arrays.append(filtered)
        spectrum_arrays.append(filtered);spectrum_labels += ["VD_LPF_V","VL_LPF_V"]
        if fit:
            filtered_force=fit.predict(filtered)*ratio
            columns += [f"Drag_LPF_{location}_N",f"Lift_LPF_{location}_N"];arrays.append(filtered_force)
            spectrum_arrays.append(filtered_force);spectrum_labels += [f"Drag_LPF_{location}_N",f"Lift_LPF_{location}_N"]
            if location=="model":
                columns += ["Cd_LPF","Cl_LPF"];arrays.append(filtered_force/settings.coefficient_denominator)
    write_csv(directory / "timeseries.csv", columns, np.column_stack(arrays))
    naming = None if gauge else classify_measurement(series.path, settings)
    metadata = dict(logger=series.logger_metadata, measurement=asdict(naming) if naming else None, fft_csv_requested=save_fft, generated_at=datetime.now(timezone.utc).isoformat(), source=str(series.path), source_sha256=series.sha256, encoding=series.encoding,
                    sample_count=len(series.values), effective_sample_rate_hz=settings.sample_rate_hz,
                    configured_settings=asdict(configured_settings), settings=asdict(settings), calibration_source=calibration_source,
                    matrix=fit.matrix if fit else None, method=fit.method if fit else None,
                    force_location=location, force_ratio=ratio, warnings=series.warnings,lowpass=filter_info)
    if save_fft:
        spectra = spectrum(np.column_stack(spectrum_arrays), settings)
        labels = spectrum_labels
        fft_columns = ["Frequency_Hz"]
        values = [spectra.frequency[:, None]]
        for i, label in enumerate(labels):
            fft_columns += [label + "_Amplitude", label + "_PSD_per_Hz", label + "_FFT_Re_over_sum_window", label + "_FFT_Im_over_sum_window"]
            values.append(np.column_stack((spectra.amplitude[:, i], spectra.psd[:, i], spectra.real[:, i], spectra.imag[:, i])))
        write_csv(directory / "fft.csv", fft_columns, np.column_stack(values))
        metadata["fft"] = dict(n=spectra.n, df_hz=spectra.df_hz, start_index=spectra.start_index,
                                end_index_exclusive=spectra.end_index, means=spectra.means,
                                first_csv_line=settings.strain_header_rows+spectra.start_index+1,
                                last_csv_line_inclusive=settings.strain_header_rows+spectra.end_index,
                                amplitude="single-sided peak amplitude, coherent-gain corrected",
                                psd="single-sided periodogram, unit squared / Hz",
                                complex="DFT / sum(window); not doubled", zero_padding=False)
    if not save_fft:
        (directory / "fft.csv").unlink(missing_ok=True)
    write_json(directory / "metadata.json", metadata)
    return directory


def candidate_files(root, mode, output=None, settings=None):
    root = Path(root)
    files = set()
    if mode == "calibration":
        for folder in calibration_groups(root).values():
            for axis in folder.iterdir():
                if axis.is_dir() and axis.name.lower() in ("drag", "lift"):
                    files.update(p.resolve() for p in axis.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    else:
        # Both orientations may live together or in separate direct child folders.
        sources = [root] + [p for p in root.iterdir() if p.is_dir() and p.name.casefold() in ("force", "force2")]
        for source in sources:
            files.update(p.resolve() for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    if output:
        out = Path(output).resolve()
        files = {p for p in files if p != out and out not in p.parents}
    if mode == "measurement" and settings is not None:
        files = {p for p in files if classify_measurement(p, settings) is not None}
        group_measurements(files, settings)
    return sorted(files)


class FileMonitor:
    """Poll metadata; a file becomes stable only after a quiet interval."""
    def __init__(self):
        self.states = {}

    def poll(self, paths, quiet_seconds, now=None):
        now = time.monotonic() if now is None else now
        seen, changed, stable, pending = set(), set(), set(), set()
        for path in paths:
            path = Path(path).resolve()
            try:
                signature = fingerprint(path)
            except OSError:
                continue
            seen.add(path)
            old = self.states.get(path)
            if old is None or old[0] != signature:
                self.states[path] = (signature, now)
                changed.add(path)
            since = self.states[path][1]
            (stable if now - since >= quiet_seconds else pending).add(path)
        deleted = set(self.states) - seen
        for path in deleted:
            del self.states[path]
        return changed, stable, pending, deleted
