"""Generate clearly marked synthetic data and a headless example report."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "force_monitor_mpl"))
import numpy as np
from core import (Settings, build_calibration, collect_points, export_calibration,
                  export_series, read_series, write_json)
from plots import comparison_figure, linear_figure, signal_figure, surface_figure


def voltage_csv(path, voltages, fs=100):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["SYNTHETIC DEMO DATA - NOT EXPERIMENTAL"] * 28
    headers[-1] = "Index,Date,Time,Elapsed,CH1,CH2,CH3,CH4,CH5,CH6,CH7,CH8"
    rows = []
    for i, (vd, vl) in enumerate(voltages):
        trigger = 3.3 if i % 400 < 200 else 0.0
        rows.append(f"{i+1},2026/11/26,12:00:00,{i/fs:.8f},0,{vd:.15g},{vl:.15g},0,0,0,0,{trigger}")
    path.write_text("\n".join(headers + rows) + "\n", encoding="utf-8")


def force_csv(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["SYNTHETIC DEMO DATA - FORCE [N]"] * 6
    rows = [f"{i+1},{f:.15g}" for i, f in enumerate(values)]
    path.write_text("\n".join(headers + rows) + "\n", encoding="utf-8")


def generate_demo(root):
    root = Path(root)
    rng = np.random.default_rng(20261126)
    # Force = K[:, :2] @ voltage + bias. Gauge position, N.
    k = np.array([[2.0, 0.35, -0.14], [-0.2, 3.0, 0.26]])
    true = {}
    for name, factor in (("calib_force", 1.0), ("calib_force2", 0.93)):
        kk = k.copy()
        kk[:, :2] *= factor
        true[name] = kk.tolist()
        for c, axis in enumerate(("Drag", "Lift")):
            for number, load in enumerate(np.linspace(-1.0, 2.0, 7)):
                applied = np.zeros(2)
                applied[c] = load
                v = np.linalg.solve(kk[:, :2], applied - kk[:, 2])
                n = 99 if number == 0 else 100
                t = np.arange(n) / 100
                noise = rng.normal(0, 0.001, (n, 2))
                noise[:, c] += 0.002 * np.sin(2 * np.pi * 12 * t)
                voltage_csv(root / name / axis / f"{number:04d}.CSV", v + noise)
                force_csv(root / name / axis / f"{number:04d}F.csv", load + rng.normal(0, 0.001, n))
        for suffix in ("", "_CP1"):
            n = 2400
            t = np.arange(n) / 100
            forces = np.column_stack((0.45 + 0.12 * np.sin(2 * np.pi * 2 * t),
                                      0.8 + 0.25 * np.sin(2 * np.pi * 2 * t + 0.6)))
            forces[:, 0] += 0.015 * np.sin(2 * np.pi * 17 * t)
            v = (forces - kk[:, 2]) @ np.linalg.inv(kk[:, :2]).T
            v += rng.normal(0, 0.0004, v.shape)
            stem = "force" if name == "calib_force" else "force2"
            voltage_csv(root / "force" / f"{stem}{suffix}.CSV", v)
    write_json(root / "SYNTHETIC_TRUTH.json", dict(note="Synthetic data only; not experimental", matrices=true))
    return root


def make_report(root, output):
    settings = Settings()
    folder = root / "calib_force"
    points, warnings = collect_points(folder, settings)
    cal = build_calibration(folder.name, points, settings, warnings)
    export_calibration(cal, output / "calibration", settings)
    for name, function in (("calibration_planes", surface_figure), ("calibration_residuals", comparison_figure), ("calibration_linear", linear_figure)):
        fig = function(cal)
        fig.savefig(output / (name + ".png"), dpi=150)
        fig.clear()
    series = read_series(root / "force" / "force.CSV", settings)
    export_series(series, cal.active, output / "measurement", settings, calibration_source=folder.name)
    fig = signal_figure(series, cal.active, settings)
    fig.savefig(output / "timeseries_fft.png", dpi=150)
    fig.clear()
    write_json(output / "settings.json", asdict(settings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "demo_data")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    generate_demo(args.output)
    if args.report:
        make_report(args.output, args.report)
    print("Synthetic demo:", args.output.resolve())
