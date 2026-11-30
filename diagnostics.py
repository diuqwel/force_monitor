"""Read-only calibration diagnostics; pinned BAL references never alter force conversion."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np

from core import DataError, force_reference_warnings, series_settings, write_csv, write_json


RESPONSES = {
    "抗力の主応答": ("Drag", 0, "Drag -> VD"),
    "揚力の主応答": ("Lift", 1, "Lift -> VL"),
    "揚力→抗力の干渉": ("Lift", 0, "Lift -> VD"),
    "抗力→揚力の干渉": ("Drag", 1, "Drag -> VL"),
}


@dataclass
class Limits:
    window_s: float = 5.0
    std_mv: float = 30.0
    drift_mv: float = 20.0
    zero_return_mv: float = 50.0
    residual_mv: float = 50.0
    force_residual_n: float = 0.02
    sensitivity_percent: float = 20.0

    def validate(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise DataError("判定閾値はすべて正の有限値にしてください")


def voltage_stability(series, settings, limits):
    """Use raw trailing samples; an active LPF must not hide BAL movement."""
    limits.validate()
    rate = series_settings(series, settings).sample_rate_hz
    count = max(4, math.ceil(limits.window_s * rate))
    if len(series.values) < count:
        return dict(ready=False, stable=False, reason=f"安定確認には{count}点必要（現在{len(series.values)}点）")
    values = np.asarray(series.values[-count:], dtype=float)
    if values.shape != (count, 2) or not np.isfinite(values).all():
        raise DataError("安定確認の電圧データが不正です")
    half = count // 2
    std = np.std(values, axis=0, ddof=1)
    drift = values[half:].mean(axis=0) - values[:half].mean(axis=0)
    stable = bool(np.all(std * 1000 <= limits.std_mv) and np.all(abs(drift) * 1000 <= limits.drift_mv))
    return dict(ready=True, stable=stable, mean=values.mean(axis=0).tolist(),
                std_mv=(std * 1000).tolist(), drift_mv=(drift * 1000).tolist(),
                count=count, start_index=len(series.values) - count, sample_rate_hz=rate,
                window_s=count / rate, reason="安定条件内" if stable else "電圧変動が設定閾値を超過")


def calibration_folder(calibration):
    if not calibration.points:
        for reference in calibration.force_references.values():
            if reference.get("folder"):
                return Path(reference["folder"])
        raise DataError("この校正には安定した校正点がありません")
    return calibration.points[0].strain.path.resolve().parent.parent


def canonical_axis(axis):
    for name in ("Drag", "Lift"):
        if str(axis).casefold() == name.casefold():
            return name
    raise DataError("基準電圧の方向をDragまたはLiftから選択してください")


def source_axis(folder, path):
    folder, path = Path(folder).resolve(), Path(path).resolve()
    if path.parent.parent != folder:
        raise DataError("基準電圧CSVは対象の校正フォルダのDragまたはLift直下から選択してください")
    return canonical_axis(path.parent.name)


def reference_key(folder, settings, axis="Drag"):
    return f"{Path(folder).resolve()}|{settings.drag_column},{settings.lift_column}|{canonical_axis(axis)}"


def require_calibration_channels(calibration, settings):
    expected = (settings.drag_column, settings.lift_column)
    for point in calibration.points:
        roles = point.strain.logger_metadata.get("input_roles", {})
        if all(role in roles for role in ("drag", "lift")):
            if tuple(roles[role]["column"] for role in ("drag", "lift")) != expected:
                raise DataError("校正点のCHと現在の入力CHが異なります。CSVを再読込してください")


def require_current_series(series):
    if hashlib.sha256(series.path.read_bytes()).hexdigest() != series.sha256:
        raise DataError("選択CSVが更新されています。再読込し、書込完了を待ってください")


class SessionStore:
    """Keep immutable references per calibration folder, loading direction and channel pair."""
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.references = {}
        self.checks = []
        self.limits = Limits()
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8-sig"))
                version = data.get("schema_version")
                if version not in (1, 2):
                    raise ValueError("unknown schema")
                saved_references = data["references"]
                self.checks = data.get("checks", [])
                saved_limits = dict(data.get("limits", {}))
                saved_limits.pop("zero_load_n", None)  # Previous UI incorrectly required a near-zero force CSV.
                self.limits = Limits(**saved_limits)
                self.limits.validate()
                if not isinstance(saved_references, dict) or not isinstance(self.checks, list):
                    raise ValueError("invalid references")
                for history in saved_references.values():
                    if not isinstance(history, list):
                        raise ValueError("invalid history")
                    for record in history:
                        mean = np.asarray(record["mean"], dtype=float)
                        if mean.shape != (2,) or not np.isfinite(mean).all():
                            raise ValueError("invalid zero voltage")
                        for key in ("id", "source", "sha256", "folder", "columns"):
                            if key not in record:
                                raise ValueError("incomplete zero record")
                        if any(not isinstance(record[key], str) or not record[key] for key in ("id", "source", "sha256", "folder")):
                            raise ValueError("invalid reference identity")
                        if not isinstance(record["columns"], list) or len(record["columns"]) != 2:
                            raise ValueError("invalid channel pair")
                        axis = source_axis(record["folder"], record["source"])
                        if version == 2 and record.get("axis") != axis:
                            raise ValueError("reference direction does not match its source")
                        # A legacy folder-wide reference belongs only to its source direction.
                        record = dict(record, axis=axis)
                        key = f"{Path(record['folder']).resolve()}|{record['columns'][0]},{record['columns'][1]}|{axis}"
                        self.references.setdefault(key, []).append(record)
                for check in self.checks:
                    delta = np.asarray(check["delta_mv"], dtype=float)
                    if delta.shape != (2,) or not np.isfinite(delta).all():
                        raise ValueError("invalid zero check")
                    for key in ("reference_id", "stable", "within_limit"):
                        if key not in check:
                            raise ValueError("incomplete zero check")
            except (ValueError, KeyError, TypeError) as error:
                raise DataError("基準電圧記録を読み込めません。既存ファイルを確認してください: " + str(error)) from error

    def save(self):
        if self.path:
            write_json(self.path, dict(schema_version=2, limits=asdict(self.limits),
                                      references=self.references, checks=self.checks))

    def active(self, folder, settings, axis="Drag"):
        history = self.references.get(reference_key(folder, settings, axis), [])
        return history[-1] if history else None

    def register(self, calibration, series, settings, state, confirmed_unloaded=False):
        if not confirmed_unloaded:
            raise DataError("追加荷重なしであることを確認し、チェックを入れてください")
        folder = calibration_folder(calibration)
        require_calibration_channels(calibration, settings)
        if not series.path.resolve().is_relative_to(folder):
            raise DataError("選択CSVは対象の校正フォルダに属していません")
        axis = source_axis(folder, series.path)
        if state != "安定":
            raise DataError("基準電圧登録はCSVの書き込み完了後に行ってください")
        require_current_series(series)
        point = next((p for p in calibration.points if p.strain.path.resolve() == series.path.resolve()), None)
        force_sources = {}
        for candidate in calibration.points:
            if candidate.prefix == "0000":
                require_current_series(candidate.force)
                force_sources[candidate.axis] = dict(path=str(candidate.force.path.resolve()), sha256=candidate.force.sha256,
                    mean_n=float(candidate.force.values[:candidate.force_count, 0].mean()))
        result = voltage_stability(series, settings, self.limits)
        if not result["stable"]:
            raise DataError(result["reason"] + "。BALを確認するか、観察窓・閾値を見直してください")
        record = dict(id=uuid4().hex, created_at=datetime.now(timezone.utc).isoformat(),
                      folder=str(folder), axis=axis, source=str(series.path.resolve()), sha256=series.sha256,
                      columns=[settings.drag_column, settings.lift_column], mean=result["mean"],
                      force_scale_to_n=settings.force_scale_to_n,
                      stability=result, force_sources=force_sources,
                      raw_force_csv_mean_n=float(point.force.values[:point.force_count, 0].mean()) if point else None,
                      note="Stable wing-installed reference including gravity and residual BAL offset; voltage need not be zero; diagnostic subtraction only")
        key = reference_key(folder, settings, axis)
        self.references.setdefault(key, []).append(record)
        try:
            self.save()
        except OSError:
            self.references[key].pop()
            raise
        return record

    def check(self, folder, series, settings, state, confirmed_unloaded=False, *, axis=None):
        if not confirmed_unloaded:
            raise DataError("追加荷重なしの確認が必要です。本測定中の荷重を基準電圧ずれとは判定しません")
        if series.path.resolve().is_relative_to(Path(folder).resolve()):
            detected = source_axis(folder, series.path)
            if axis is not None and canonical_axis(axis) != detected:
                raise DataError("選択CSVと基準電圧の方向が一致しません")
            axis = detected
        axis = canonical_axis(axis)
        reference = self.active(folder, settings, axis)
        valid, reason = reference_status(reference, settings)
        if not valid:
            raise DataError(reason)
        if state != "安定":
            raise DataError("基準状態の確認はCSVの書き込み完了後に行ってください")
        require_current_series(series)
        result = voltage_stability(series, settings, self.limits)
        if not result["ready"]:
            raise DataError(result["reason"])
        delta = (np.asarray(result["mean"]) - reference["mean"]) * 1000
        record = dict(reference_id=reference["id"], axis=axis, source=str(series.path.resolve()), sha256=series.sha256,
                      created_at=datetime.now(timezone.utc).isoformat(), delta_mv=delta.tolist(),
                      stable=result["stable"], within_limit=bool(np.all(abs(delta) <= self.limits.zero_return_mv)),
                      stability=result)
        self.checks.append(record)
        try:
            self.save()
        except OSError:
            self.checks.pop()
            raise
        return record


def reference_status(reference, settings):
    if reference is None:
        return False, "基準電圧未登録：BAL後の基準状態のCSVを選び、基準電圧登録してください"
    if reference["columns"] != [settings.drag_column, settings.lift_column]:
        return False, "入力CHが基準電圧登録時から変更されています"
    try:
        digest = hashlib.sha256(Path(reference["source"]).read_bytes()).hexdigest()
    except OSError:
        return False, "登録した基準電圧CSVが見つかりません。新しい測定組として再登録してください"
    if digest != reference["sha256"]:
        return False, "基準電圧CSVが登録後に更新されています。BALと測定組を確認して再登録してください"
    return True, "登録基準電圧を固定して使用"


def reference_rows(calibrations, store, settings, normal, mirror, selected=""):
    """Status rows for all four references; a direction never borrows the other one's zero."""
    groups = [("順位置", normal), ("反転位置", mirror)]
    if selected and selected not in (normal, mirror):
        groups.append(("選択中", selected))
    rows = []
    for position, name in groups:
        calibration = calibrations.get(name)
        for axis in ("Drag", "Lift"):
            reference = None
            if calibration is not None:
                try:
                    reference = store.active(calibration_folder(calibration), settings, axis)
                except DataError:
                    pass
            valid, reason = reference_status(reference, settings)
            state = "registered" if valid else "warning" if reference else "missing"
            status = "登録済み" if valid else "要確認" if reference else "未登録"
            if calibration is None:
                status, reason = "校正未読込", "対象の校正CSVを読み込んでください"
            if reference and valid:
                checks = [c for c in store.checks if c["reference_id"] == reference["id"]]
                if checks and (not checks[-1]["stable"] or not checks[-1]["within_limit"]):
                    state, status = "warning", "復帰要確認"
                    reason = "最新の基準状態への復帰が設定閾値外です"
            rows.append(dict(position=position, calibration=name, axis=axis, state=state,
                             status=status, reason=reason, reference=reference, valid=valid,
                             source=reference["source"] if reference else ""))
    return rows


def response_data(calibration, response, reference=None):
    axis, channel, label = RESPONSES[response]
    if reference is not None and reference.get("axis") != axis:
        raise DataError("応答図の加力方向と基準電圧のDrag/Liftが異なります")
    component = 0 if axis == "Drag" else 1
    points = sorted((p for p in calibration.points if p.axis == axis), key=lambda p: (p.applied[component], p.prefix))
    x = np.asarray([p.applied[component] for p in points])
    y = np.asarray([p.voltage[channel] for p in points])
    if reference is not None:
        y = y - reference["mean"][channel]
    result = dict(label=label, axis=axis, channel=channel, names=[p.prefix for p in points],
                  x=x, y=y, sd=np.asarray([p.voltage_std[channel] for p in points]),
                  zero_aligned=reference is not None, linear=None, quadratic=None)
    if len(x) < 2 or np.ptp(x) <= 0:
        return result
    center, scale = float(x.mean()), float(np.ptp(x))
    z = (x - center) / scale
    for degree, name in ((1, "linear"), (2, "quadratic")):
        if len(x) < (degree + 2 if degree == 2 else 2) or len(np.unique(x)) < degree + 1:
            continue
        X = np.vander(z, degree + 1, increasing=True)
        coefficients, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        if rank < degree + 1:
            continue
        prediction = X @ coefficients
        residual = y - prediction
        total = np.sum((y - y.mean()) ** 2)
        loo = []
        for i in range(len(x)):
            take = np.arange(len(x)) != i
            if np.linalg.matrix_rank(X[take]) < degree + 1:
                loo = []
                break
            loo.append(y[i] - X[i] @ np.linalg.lstsq(X[take], y[take], rcond=None)[0])
        result[name] = dict(coefficients=coefficients, center=center, scale=scale,
                            prediction=prediction, residual=residual,
                            slope=float(coefficients[1] / scale) if degree == 1 else None,
                            r2=float(1 - np.sum(residual ** 2) / total) if total > 1e-24 else None,
                            rmse=float(np.sqrt(np.mean(residual ** 2))), max_abs=float(np.max(abs(residual))),
                            loo_rmse=float(np.sqrt(np.mean(np.square(loo)))) if loo else None)
    return result


def curve_values(fit, x):
    return np.polynomial.polynomial.polyval((np.asarray(x) - fit["center"]) / fit["scale"], fit["coefficients"])


def calibration_alerts(calibration, limits):
    alerts = force_reference_warnings(calibration.force_references)
    zero_points = [p for p in calibration.points if p.prefix == "0000"]
    if len(zero_points) > 1:
        spread_mv = np.ptp(np.asarray([p.voltage for p in zero_points]), axis=0) * 1000
        if np.max(spread_mv) > limits.zero_return_mv:
            alerts.append(f"{calibration.name} / 同じ校正組の基準状態の点の差が最大{np.max(spread_mv):.3g} mV")
    for response in RESPONSES:
        data = response_data(calibration, response)
        fit = data["linear"]
        if fit and fit["max_abs"] * 1000 > limits.residual_mv:
            alerts.append(f"{calibration.name} / {response}：直線残差最大{fit['max_abs'] * 1000:.3g} mV")
    if calibration.active and calibration.points:
        v = np.asarray([p.voltage for p in calibration.points])
        f = np.asarray([p.applied for p in calibration.points])
        error = abs(calibration.active.predict(v) - f).max(axis=0)
        for c, name in enumerate(("抗力", "揚力")):
            if error[c] > limits.force_residual_n:
                alerts.append(f"{calibration.name} / 校正後{name}残差最大{error[c]:.4g} N（ゲージ位置）")
    return alerts


def comparison_alerts(normal, mirror, limits):
    """Compare slopes, never absolute BAL voltages or loaded measurement means."""
    alerts = []
    for response in RESPONSES:
        a, b = response_data(normal, response), response_data(mirror, response)
        if not a["linear"] or not b["linear"]:
            continue
        sa, sb = a["linear"]["slope"], b["linear"]["slope"]
        span = min(np.ptp(a["x"]), np.ptp(b["x"]))
        change = abs(sa - sb) / max(abs(sa), abs(sb), 1e-15) * 100
        if change > limits.sensitivity_percent and abs(sa - sb) * span * 1000 > limits.residual_mv:
            alerts.append(f"順・反転 / {response}：感度差{change:.1f}%（大きい絶対感度を基準）")
    return alerts


def export_diagnostics(directory, calibrations, store, settings):
    directory = Path(directory)
    rows, report = [], {}
    reference_ids = set()
    for name, calibration in calibrations.items():
        if not calibration.points:
            continue
        require_calibration_channels(calibration, settings)
        references = {}
        for axis in ("Drag", "Lift"):
            reference = store.active(calibration_folder(calibration), settings, axis)
            if reference:
                reference_ids.add(reference["id"])
            valid, reason = reference_status(reference, settings)
            references[axis] = dict(reference=reference, valid=valid, status=reason)
        report[name] = dict(references=references,
                            force_gauge_reference_readings=calibration.force_references,
                            alerts=calibration_alerts(calibration, store.limits), responses={})
        for response in RESPONSES:
            info = references[RESPONSES[response][0]]
            reference, valid = info["reference"], info["valid"]
            data = response_data(calibration, response, reference if valid else None)
            report[name]["responses"][response] = data
            for i, prefix in enumerate(data["names"]):
                rows.append([name, response, prefix, data["x"][i], data["y"][i], data["sd"][i],
                             data["zero_aligned"], reference["id"] if valid else "",
                             data["linear"]["residual"][i] if data["linear"] else ""])
    write_csv(directory / "calibration_diagnostics.csv",
              ["Calibration", "Response", "Point", "Applied_gauge_N", "Voltage_or_delta_V", "Within_CSV_SD_V",
               "Zero_aligned", "Reference_id", "Linear_residual_V"], rows)
    write_json(directory / "calibration_diagnostics.json",
               dict(note="Voltage reference subtraction is diagnostic only. Calibration force basis is recorded separately. Thresholds are user-defined, not device specifications.",
                    limits=asdict(store.limits), voltage_columns=[settings.drag_column, settings.lift_column],
                    force_basis="csv_value", reference_force_subtracted=False,
                    force_scale_to_n=settings.force_scale_to_n, calibration_samples=settings.calibration_samples,
                    calibrations=report, zero_checks=[check for check in store.checks if check["reference_id"] in reference_ids]))
