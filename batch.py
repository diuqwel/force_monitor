"""Reproducible one-shot export without a desktop display."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "force_monitor_mpl"))
import matplotlib
matplotlib.use("Agg")
from core import (DataError, Settings, build_calibration, calibration_groups, candidate_files,
                  classify_measurement, collect_points, export_calibration, export_measurement_pairs, export_series,
                  group_measurements, load_fit, read_series, write_json)
from plots import comparison_figure, linear_figure, signal_figure, surface_figure
from phase import build_pair, export_direction, export_pair
from viewer import analysis_figures, correction_figures


def save_figure(fig, base):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=140)
    fig.savefig(base.with_suffix(".svg"))
    fig.clear()


def run(folder, output, mode, settings, calibration_file=None, save_fft=True, mirror_calibration_file=None):
    folder, output = Path(folder).resolve(), Path(output).resolve()
    if output == folder or output in folder.parents:
        raise DataError("専用の出力先を指定してください")
    settings.validate()
    if mode == "calibration":
        groups = calibration_groups(folder)
        if not groups:
            raise DataError("Drag/Liftを含む校正フォルダがありません")
        for name, group in groups.items():
            points, warnings = collect_points(group, settings)
            calibration = build_calibration(name, points, settings, warnings)
            if not calibration.active:
                raise DataError(name + ": " + "; ".join(calibration.messages))
            fits = output / "calibration" / "fits" / name
            export_calibration(calibration, fits, settings)
            for filename, function in (("calibration_planes", surface_figure), ("calibration_residuals", comparison_figure), ("calibration_linear", linear_figure)):
                save_figure(function(calibration), fits / filename)
            for point in points:
                target = output / "calibration" / "signals" / name / point.axis / point.strain.path.stem
                export_series(point.strain, calibration.active, target, settings, gauge=True, calibration_source=name, save_fft=save_fft)
                save_figure(signal_figure(point.strain, calibration.active, settings, gauge=True), target / "timeseries_fft")
                for name,fig in analysis_figures(point.strain,calibration.active,settings,True):save_figure(fig,target/name)
            print(f"{name}: {len(points)} pairs, selected={calibration.selected}")
            for message in calibration.messages:
                print("  " + message)
    else:
        if calibration_file is None:
            raise DataError("本測定の一括処理では--calibrationで適用する校正式を指定してください")
        fit = load_fit(calibration_file)
        mirror_fit = load_fit(mirror_calibration_file) if mirror_calibration_file else fit
        files = candidate_files(folder, "measurement", output, settings)
        if not files:
            raise DataError("電圧CSVがありません")
        models, counts, records, selected_fits = {}, {}, {}, {}
        for path in files:
            series = read_series(path, settings)
            naming = classify_measurement(path, settings)
            selected_fit = mirror_fit if naming.orientation == "mirror" else fit
            records[path],selected_fits[path]=series,selected_fit
            selected_path = mirror_calibration_file if naming.orientation == "mirror" and mirror_calibration_file else calibration_file
            models[path], counts[path] = str(selected_path), len(series.values)
            target = output / "measurement" / "signals" / path.stem
            export_series(series, selected_fit, target, settings, gauge=False, calibration_source=str(selected_path), save_fft=save_fft)
            save_figure(signal_figure(series, selected_fit, settings), target / "timeseries_fft")
            export_direction(series,selected_fit,settings,target)
            for name,fig in analysis_figures(series,selected_fit,settings):save_figure(fig,target/name)
            print(path.name, len(series.values), "samples")
        export_measurement_pairs(files, output / "measurement", settings, models, counts)
        for repeat,paths in group_measurements(files,settings).items():
            if len(paths)!=2:continue
            target=output/"measurement"/"corrections"/repeat
            try:
                normal,mirror=paths["normal"],paths["mirror"]
                pair=build_pair(records[normal],selected_fits[normal],records[mirror],selected_fits[mirror],settings)
            except DataError as error:
                write_json(target/"phase_correction_metadata.json",dict(available=False,reason=str(error)))
                print(repeat,"alignment unavailable:",error)
                continue
            export_pair(pair,target)
            for name,fig in correction_figures(pair):save_figure(fig,target/name)


def main():
    parser = argparse.ArgumentParser(description="Completed CSV files only; stop logger writes before using batch mode")
    parser.add_argument("mode", choices=["calibration", "measurement"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--mirror-calibration", type=Path, help="Optional separate calibration for mirrored files")
    parser.add_argument("--method", choices=["matrix", "linear", "auto"])
    parser.add_argument("--no-fft-csv", action="store_true")
    args = parser.parse_args()
    settings = Settings(**json.loads(args.config.read_text(encoding="utf-8"))) if args.config else Settings()
    if args.method:
        settings.model_method = args.method
    try:
        run(args.folder, args.output, args.mode, settings, args.calibration, not args.no_fft_csv, args.mirror_calibration)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
