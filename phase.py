"""Phase-aligned orientation correction, matching the supplied fixed-bin C++ method."""
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import numpy as np
from dataclasses import replace
from core import DataError, analysis_voltage, classify_measurement, series_settings, write_csv, write_json


@dataclass
class Direction:
    series: object
    fit: object
    mean: np.ndarray
    count: np.ndarray
    first_edge: int
    edges: np.ndarray
    start: int
    end: int
    rate: float
    mean_voltage: np.ndarray | None = None
    processing: dict | None = None


@dataclass
class Pair:
    repeat: str
    normal: Direction
    mirror: Direction
    aligned_mirror: np.ndarray
    corrected: np.ndarray
    time: np.ndarray
    phase_deg: np.ndarray
    settings: object
    messages: list


def direction_average(series, fit, settings, allow_uncalibrated=False):
    if fit is None and not allow_uncalibrated:
        raise DataError(f"{series.path.name}: 校正式を指定してください")
    rate = series_settings(series, settings).sample_rate_hz
    period_points = settings.phase_period_s * rate
    bins = round(period_points)
    if bins < 4 or not math.isclose(period_points, bins, abs_tol=1e-7):
        raise DataError("位相平均の周期は4点以上の整数サンプル数に対応する値にしてください")
    offset_points = settings.phase_offset_deg * bins / 360
    if not math.isclose(offset_points, round(offset_points), abs_tol=1e-7):
        raise DataError("位相移動角は整数ビンに対応する角度にしてください")
    trigger = series.trigger
    if trigger is None or len(trigger) != len(series.values) or not np.all(np.isfinite(trigger)):
        raise DataError(f"{series.path.name}: トリガー列を読み取れません。設定のCSV列番号を確認してください")
    edges = np.flatnonzero((trigger[:-1] <= settings.phase_threshold_v) & (trigger[1:] > settings.phase_threshold_v)) + 1
    if not len(edges):
        raise DataError(f"{series.path.name}: トリガー立ち上がりがありません")
    start = int(math.ceil(settings.phase_start_s * rate - 1e-10))
    end = min(len(trigger), int(math.ceil(settings.phase_end_s * rate - 1e-10))) if settings.phase_end_s else len(trigger)
    if end - start < bins:
        raise DataError(f"{series.path.name}: 補正区間に少なくとも{settings.phase_period_s:g}秒分必要です")
    indices = np.arange(start, end)
    phase = (indices - edges[0] + round(offset_points)) % bins
    count = np.bincount(phase, minlength=bins)
    if np.any(count == 0):
        raise DataError("試料がない位相があります")
    voltage,processing=analysis_voltage(series,settings)
    total_v=np.column_stack([np.bincount(phase,weights=voltage[start:end,c],minlength=bins) for c in range(2)])
    mean_v=total_v/count[:,None]
    mean_force=fit.predict(mean_v)*settings.force_ratio if fit else np.full_like(mean_v,np.nan)
    return Direction(series, fit, mean_force, count, int(edges[0]), edges, start, end, rate,mean_v,processing)


def build_pair(normal_series, normal_fit, mirror_series, mirror_fit, settings):
    normal_name = classify_measurement(normal_series.path, settings)
    mirror_name = classify_measurement(mirror_series.path, settings)
    if (normal_name is None or mirror_name is None or normal_name.orientation != "normal"
            or mirror_name.orientation != "mirror" or normal_name.repeat_id != mirror_name.repeat_id):
        raise DataError("同じCP番号の順位置・鏡像反転位置を選択してください")
    normal = direction_average(normal_series, normal_fit, settings)
    mirror = direction_average(mirror_series, mirror_fit, settings)
    if not math.isclose(normal.rate, mirror.rate, rel_tol=1e-7):
        raise DataError("位置間のサンプリング周波数が異なります。この固定ビン方式では同じ周波数が必要です")
    aligned = mirror.mean * [settings.mirror_drag_sign, settings.mirror_lift_sign]
    corrected = (normal.mean + aligned) / 2
    n = len(corrected)
    messages = []
    for label, direction in (("normal", normal), ("mirror", mirror)):
        periods = np.diff(direction.edges)
        if len(periods) and np.any(periods != n):
            messages.append(f"{label}: 検出周期{periods.min()}～{periods.max()}点、指定した固定{n}点で計算")
    return Pair(normal_name.repeat_id, normal, mirror, aligned, corrected,
                np.arange(n) / normal.rate, np.arange(n) * 360 / n, settings, messages)


def direction_metadata(direction, header_rows=28):
    return dict(file=str(direction.series.path), sha256=direction.series.sha256,
                calibration_matrix=direction.fit.matrix if direction.fit else None, sample_rate_hz=direction.rate,
                processing=direction.processing,
                start_index=direction.start, end_index_exclusive=direction.end,
                first_csv_line=header_rows+direction.start+1, last_csv_line_inclusive=header_rows+direction.end,
                start_time_s=direction.start / direction.rate, end_time_exclusive_s=direction.end / direction.rate,
                used_samples=direction.end-direction.start, total_samples=len(direction.series.values),
                first_rising_index=direction.first_edge, first_rising_time_s=direction.first_edge/direction.rate,
                rising_indices=direction.edges, counts_per_phase=direction.count)


def pair_metadata(pair):
    return dict(repeat=pair.repeat, method="first CH8 rising edge; fixed bins; all selected samples; corresponding phase average",
                normal=direction_metadata(pair.normal,pair.settings.strain_header_rows), mirror=direction_metadata(pair.mirror,pair.settings.strain_header_rows),
                settings=asdict(pair.settings), messages=pair.messages,
                formula="(normal_phase_mean + mirror_phase_mean * configured_sign) / 2")


def export_pair(pair, directory):
    directory = Path(directory)
    s = pair.settings
    arrays = [np.arange(len(pair.time))[:, None], pair.time[:, None], pair.phase_deg[:, None],
              pair.normal.count[:, None], pair.mirror.count[:, None], pair.normal.mean, pair.mirror.mean,
              pair.aligned_mirror, pair.corrected]
    columns = ["Phase_Bin", "Cycle_Time_s", "Phase_deg", "Normal_Count", "Mirror_Count",
               "Normal_Drag_N", "Normal_Lift_N", "Mirror_Drag_N", "Mirror_Lift_N",
               "Aligned_Mirror_Drag_N", "Aligned_Mirror_Lift_N", "Corrected_Drag_N", "Corrected_Lift_N"]
    if s.measurement_location == "model":
        for name, values in (("Normal", pair.normal.mean), ("Mirror", pair.mirror.mean), ("Corrected", pair.corrected)):
            columns += [name + "_Cd", name + "_Cl"]
            arrays.append(values / s.coefficient_denominator)
    for name,direction in (("Normal",pair.normal),("Mirror",pair.mirror)):
        if direction.mean_voltage is not None:
            columns += [name+"_Mean_VD_V",name+"_Mean_VL_V"]
            arrays.append(direction.mean_voltage)
    if s.lowpass_enabled:
        raw=build_pair(pair.normal.series,pair.normal.fit,pair.mirror.series,pair.mirror.fit,replace(s,lowpass_enabled=False))
        for name,values in (("Raw_Normal",raw.normal.mean),("Raw_Mirror",raw.mirror.mean),("Raw_Corrected",raw.corrected)):
            columns += [name+"_Drag_N",name+"_Lift_N"];arrays.append(values)
        for name,direction in (("Raw_Normal",raw.normal),("Raw_Mirror",raw.mirror)):
            columns += [name+"_Mean_VD_V",name+"_Mean_VL_V"];arrays.append(direction.mean_voltage)
    write_csv(directory / "phase_correction.csv", columns, np.column_stack(arrays))
    write_json(directory / "phase_correction_metadata.json", pair_metadata(pair))


def export_direction(series, fit, settings, directory):
    """Export a single CSV's voltage and force phase means, including both variants."""
    directory=Path(directory)
    try:
        raw=direction_average(series,fit,replace(settings,lowpass_enabled=False),allow_uncalibrated=True)
        n=len(raw.count)
        columns=["Phase_Bin","Cycle_Time_s","Phase_deg","Count"]
        arrays=[np.arange(n),np.arange(n)/raw.rate,np.arange(n)*360/n,raw.count]
        metadata=dict(settings=asdict(settings),available=True,raw=direction_metadata(raw,settings.strain_header_rows))
        variants=[("Raw",raw)]
        if settings.lowpass_enabled:
            filtered=direction_average(series,fit,settings,allow_uncalibrated=True)
            variants.append(("LPF",filtered))
            metadata["lpf"]=direction_metadata(filtered,settings.strain_header_rows)
        for name,direction in variants:
            columns += [name+"_VD_V",name+"_VL_V"];arrays.append(direction.mean_voltage)
            if fit:
                columns += [name+"_Drag_N",name+"_Lift_N"];arrays.append(direction.mean)
                if settings.measurement_location=="model":
                    columns += [name+"_Cd",name+"_Cl"];arrays.append(direction.mean/settings.coefficient_denominator)
        write_csv(directory/"phase_average.csv",columns,np.column_stack(arrays))
    except DataError as error:
        (directory/"phase_average.csv").unlink(missing_ok=True)
        metadata=dict(available=False,reason=str(error),settings=asdict(settings))
    write_json(directory/"phase_average_metadata.json",metadata)
    return metadata["available"]
