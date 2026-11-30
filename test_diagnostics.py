"""BAL sessions, offset-independent cross-talk checks, and read-only scientific processing."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from core import DataError, Settings, build_calibration, collect_points, read_series, export_calibration, export_series, load_fit
from demo import voltage_csv, force_csv
from diagnostics import (Limits, RESPONSES, SessionStore, calibration_alerts, calibration_folder,
                         comparison_alerts, export_diagnostics, reference_status, response_data, voltage_stability)
from diagnostic_view import DiagnosticPane, draw_response


class Variable:
    def __init__(self, value):self.value = value
    def get(self):return self.value
    def set(self, value):self.value = value


class Widget:
    def __init__(self):self.text = ""
    def configure(self, **kwargs):pass
    def delete(self, *args):self.text = ""
    def insert(self, index, text):self.text += text


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = replace(Settings(), sample_rate_hz=10)
        self.store = SessionStore(self.root / "calibration_sessions.json")
        self.a = self.make_calibration("calib_force", [4., -3.])
        self.b = self.make_calibration("calib_force2", [-8., 6.])

    def tearDown(self):
        self.temp.cleanup()

    def make_calibration(self, name, offset):
        folder = self.root / name
        for axis, component in (("Drag", 0), ("Lift", 1)):
            for i, load in enumerate((0., .5, 1., 1.5, 2.)):
                force = np.zeros(2);force[component] = load
                voltage = np.asarray(offset) + np.array([[2., .3], [-.2, 3.]]) @ force
                values = np.tile(voltage, (100, 1))
                voltage_csv(folder / axis / f"{i * 50:04d}.CSV", values, fs=10)
                force_csv(folder / axis / f"{i * 50:04d}F.csv", np.full(100, load))
        points, messages = collect_points(folder, self.settings)
        return build_calibration(name, points, self.settings, messages)

    def zero(self, calibration):
        return next(p.strain for p in calibration.points if p.axis == "Drag" and p.prefix == "0000")

    def pin(self, calibration):
        return self.store.register(calibration, self.zero(calibration), self.settings, "安定", True)

    def test_independent_bal_offsets_do_not_change_sensitivity_or_delta_curves(self):
        ra, rb = self.pin(self.a), self.pin(self.b)
        self.assertFalse(np.allclose(ra["mean"], rb["mean"]))
        for response in RESPONSES:
            a, b = response_data(self.a, response, ra), response_data(self.b, response, rb)
            np.testing.assert_allclose(a["y"], b["y"], atol=1e-13)
            self.assertAlmostEqual(a["linear"]["slope"], b["linear"]["slope"], places=12)
        self.assertEqual(comparison_alerts(self.a, self.b, self.store.limits), [])
        self.assertEqual(calibration_alerts(self.a, self.store.limits), [])

    def test_reference_persists_and_records_are_distinct_per_session(self):
        first = self.pin(self.a)
        restored = SessionStore(self.store.path)
        self.assertEqual(restored.active(calibration_folder(self.a), self.settings), first)
        second = restored.register(self.a, self.zero(self.a), self.settings, "安定", True)
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(len(next(iter(restored.references.values()))), 2)
        self.assertEqual(reference_status(first, self.settings), (True, "登録基準電圧を固定して使用"))

    def test_diagnostics_do_not_modify_affine_force_conversion_or_input(self):
        matrix = self.a.active.matrix.copy()
        series = self.zero(self.a)
        voltage = series.values.copy()
        digest = hashlib.sha256(series.path.read_bytes()).hexdigest()
        ref = self.pin(self.a)
        expected = self.a.active.predict(voltage)
        for response in RESPONSES:
            response_data(self.a, response, ref)
        calibration_alerts(self.a, self.store.limits)
        np.testing.assert_array_equal(self.a.active.matrix, matrix)
        np.testing.assert_array_equal(series.values, voltage)
        np.testing.assert_array_equal(self.a.active.predict(series.values), expected)
        self.assertEqual(hashlib.sha256(series.path.read_bytes()).hexdigest(), digest)

    def test_balance_stability_is_raw_even_when_lpf_is_enabled(self):
        series = self.zero(self.a)
        series.values = series.values + np.linspace(0, .5, len(series.values))[:, None]
        raw = voltage_stability(series, self.settings, self.store.limits)
        filtered_setting = voltage_stability(series, replace(self.settings, lowpass_enabled=True), self.store.limits)
        self.assertFalse(raw["stable"])
        self.assertEqual(raw, filtered_setting)
        with self.assertRaisesRegex(DataError, "電圧変動"):
            self.store.register(self.a, series, self.settings, "安定", True)

    def test_short_record_is_not_reported_as_stable(self):
        series = self.zero(self.a);series.values = series.values[:10]
        result = voltage_stability(series, self.settings, self.store.limits)
        self.assertFalse(result["ready"])
        self.assertFalse(result["stable"])

    def test_registration_requires_stable_unloaded_matching_calibration_data(self):
        for state, confirmed in (("安定", False), ("プレビュー（書込中の可能性）", True)):
            with self.assertRaises(DataError):
                self.store.register(self.a, self.zero(self.a), self.settings, state, confirmed)
        with self.assertRaisesRegex(DataError, "属していません"):
            self.store.register(self.a, self.zero(self.b), self.settings, "安定", True)
        self.assertEqual(self.store.references, {})

    def add_gravity_to_force_csvs(self, calibration):
        for point in calibration.points:
            gravity = 3.0 if point.axis == "Drag" else 5.0
            force_csv(point.force.path, point.force.values[:, 0] + gravity)

    def test_nonzero_voltage_and_nonzero_gravity_force_are_valid_reference(self):
        self.add_gravity_to_force_csvs(self.a)
        points, messages = collect_points(calibration_folder(self.a), self.settings)
        absolute = build_calibration(self.a.name, points, self.settings, messages)
        reference = self.store.register(absolute, self.zero(absolute), self.settings, "安定", True)
        np.testing.assert_allclose(reference["mean"], [4., -3.])
        self.assertEqual(reference["raw_force_csv_mean_n"], 3.)
        self.assertEqual(reference["force_sources"]["Lift"]["mean_n"], 5.)
        self.assertTrue(reference_status(reference, self.settings)[0])

    def test_relative_force_calibration_removes_each_axis_gravity_once(self):
        self.add_gravity_to_force_csvs(self.a)
        settings = replace(self.settings, calibration_force_relative=True)
        points, warnings = collect_points(calibration_folder(self.a), settings)
        calibration = build_calibration(self.a.name, points, settings, warnings)
        self.assertIsNotNone(calibration.active)
        self.assertEqual(calibration.active.force_basis, "relative_0000")
        for point in points:
            c = 0 if point.axis == "Drag" else 1
            additional = int(point.prefix) / 100
            self.assertAlmostEqual(point.applied[c], additional)
            gravity = 3.0 if c == 0 else 5.0
            self.assertAlmostEqual(point.force.values[:, 0].mean(), gravity + additional)
        force = np.array([.3, .7])
        voltage = np.array([4., -3.]) + np.array([[2., .3], [-.2, 3.]]) @ force
        np.testing.assert_allclose(calibration.active.predict(voltage), force, atol=1e-12)
        np.testing.assert_allclose(calibration.active.predict([4., -3.]), [0, 0], atol=1e-12)

    def test_absolute_force_mode_preserves_legacy_targets(self):
        self.add_gravity_to_force_csvs(self.a)
        points, _ = collect_points(calibration_folder(self.a), self.settings)
        self.assertEqual(next(p.applied[0] for p in points if p.axis == "Drag" and p.prefix == "0000"), 3.)
        self.assertEqual(next(p.applied[1] for p in points if p.axis == "Lift" and p.prefix == "0000"), 5.)

    def test_relative_calibration_waits_for_missing_or_pending_baseline(self):
        settings = replace(self.settings, calibration_force_relative=True)
        root = calibration_folder(self.a)
        (root / "Lift" / "0000F.csv").unlink()
        points, messages = collect_points(root, settings)
        self.assertTrue(any("基準" in message for message in messages))
        self.assertFalse(any(p.axis == "Lift" for p in points))
        self.assertIsNone(build_calibration(self.a.name, points, settings, messages).active)
        stable = {p for p in root.rglob('*') if p.is_file() and '0000' not in p.name}
        points, messages = collect_points(root, settings, stable=stable)
        self.assertEqual(points, [])
        self.assertTrue(any("書込完了" in message for message in messages))

    def test_force_baseline_update_invalidates_reference_without_changing_it(self):
        ref = self.pin(self.a)
        file = Path(ref["force_sources"]["Drag"]["path"])
        force_csv(file, np.full(100, 10.))
        valid, reason = reference_status(ref, self.settings)
        self.assertFalse(valid);self.assertIn("力CSV", reason)
        self.assertEqual(self.store.active(calibration_folder(self.a), self.settings), ref)

    def test_relative_calibration_metadata_and_basis_guard(self):
        self.add_gravity_to_force_csvs(self.a)
        settings = replace(self.settings, calibration_force_relative=True)
        points, messages = collect_points(calibration_folder(self.a), settings)
        calibration = build_calibration(self.a.name, points, settings, messages)
        export_calibration(calibration, self.root / "fit", settings)
        file = self.root / "fit" / "calibration_selected.json"
        data = json.loads(file.read_text())
        self.assertEqual(data["calibration_force_basis"], "relative_0000")
        self.assertTrue(any(source["force_reference"]["mean_n"] == 3 for source in data["sources"]))
        fit = load_fit(file)
        self.assertEqual(fit.force_basis, "relative_0000")
        with self.assertRaisesRegex(DataError, "力の基準"):
            export_series(self.zero(self.a), fit, self.root / "wrong", self.settings)

    def test_old_limit_setting_is_migrated_without_requiring_zero_force(self):
        ref = self.pin(self.a)
        data = json.loads(self.store.path.read_text())
        data["limits"]["zero_load_n"] = .005
        self.store.path.write_text(json.dumps(data))
        restored = SessionStore(self.store.path)
        self.assertEqual(restored.active(calibration_folder(self.a), self.settings), ref)
        self.assertNotIn("zero_load_n", restored.limits.__dict__)

    def test_reference_force_is_scaled_to_newtons_once(self):
        self.add_gravity_to_force_csvs(self.a)
        settings = replace(self.settings, calibration_force_relative=True, force_scale_to_n=9.80665)
        points, _ = collect_points(calibration_folder(self.a), settings)
        point = next(p for p in points if p.axis == "Drag" and p.prefix == "0100")
        self.assertAlmostEqual(point.applied[0], 9.80665)
        self.assertAlmostEqual(point.force.logger_metadata["calibration_force_reference"]["mean_n"], 3 * 9.80665)

    def test_invalid_force_basis_setting_is_rejected(self):
        with self.assertRaises(DataError):
            replace(self.settings, calibration_force_relative="true").validate()

    def test_loaded_measurement_is_not_an_automatic_zero_check(self):
        reference = self.pin(self.a)
        with self.assertRaisesRegex(DataError, "追加荷重なし"):
            self.store.check(calibration_folder(self.a), self.a.points[-1].strain, self.settings, "安定")
        self.assertEqual(self.store.checks, [])
        self.assertEqual(self.store.active(calibration_folder(self.a), self.settings), reference)

    def test_explicit_zero_return_is_checked_without_moving_the_reference(self):
        ref = self.pin(self.a)
        file = self.root / "force" / "force.CSV"
        voltage_csv(file, np.tile(np.asarray(ref["mean"]) + [.2, 0], (100, 1)), fs=10)
        series = read_series(file, self.settings)
        result = self.store.check(calibration_folder(self.a), series, self.settings, "安定", True)
        self.assertTrue(result["stable"])
        self.assertFalse(result["within_limit"])
        np.testing.assert_allclose(result["delta_mv"], [200, 0], atol=1e-9)
        self.assertEqual(self.store.active(calibration_folder(self.a), self.settings), ref)

    def test_overwritten_zero_csv_invalidates_but_never_rewrites_the_reference(self):
        ref = self.pin(self.a)
        file = Path(ref["source"])
        voltage_csv(file, np.tile([10, 10], (100, 1)), fs=10)
        valid, reason = reference_status(ref, self.settings)
        self.assertFalse(valid);self.assertIn("更新", reason)
        self.assertEqual(self.store.active(calibration_folder(self.a), self.settings), ref)
        with self.assertRaisesRegex(DataError, "更新"):
            self.store.check(calibration_folder(self.a), read_series(file, self.settings), self.settings, "安定", True)

    def test_different_folder_or_channels_cannot_reuse_a_zero(self):
        ref = self.pin(self.a)
        self.assertIsNone(self.store.active(self.root / "another" / "calib_force", self.settings))
        swapped = replace(self.settings, drag_column=7, lift_column=6)
        self.assertIsNone(self.store.active(calibration_folder(self.a), swapped))
        self.assertFalse(reference_status(ref, swapped)[0])

    def test_curvature_has_residual_and_better_held_out_quadratic_prediction(self):
        for point in self.a.points:
            if point.axis == "Lift":
                point.voltage[0] += .4 * point.applied[1] ** 2
        data = response_data(self.a, "揚力→抗力の干渉")
        self.assertGreater(data["linear"]["max_abs"], .05)
        self.assertLess(data["quadratic"]["loo_rmse"], data["linear"]["loo_rmse"] * .01)
        self.assertTrue(any("揚力→抗力" in warning for warning in calibration_alerts(self.a, self.store.limits)))

    def test_small_uncorrelated_interference_is_not_flagged_solely_for_low_r2(self):
        for i, point in enumerate(self.a.points):
            if point.axis == "Drag":
                point.voltage[1] = -3. + (i % 3 - 1) * .0001
        # The diagnostic compares voltage residuals, not an R2 acceptance cutoff.
        warnings = calibration_alerts(replace(self.a, selected=None), self.store.limits)
        self.assertFalse(any("抗力→揚力" in warning for warning in warnings))

    def test_position_sensitivity_change_is_reported(self):
        for point in self.b.points:
            point.voltage[0] = -8. + (point.voltage[0] + 8.) * 2
        self.assertTrue(any("抗力の主応答" in warning for warning in comparison_alerts(self.a, self.b, self.store.limits)))

    def test_export_keeps_zero_identity_and_raw_vs_delta_explicit(self):
        ref = self.pin(self.a)
        target = self.root / "output"
        export_diagnostics(target, {self.a.name: self.a, self.b.name: self.b}, self.store, self.settings)
        result = json.loads((target / "calibration_diagnostics.json").read_text())
        self.assertEqual(result["calibrations"][self.a.name]["reference"]["id"], ref["id"])
        self.assertTrue(result["calibrations"][self.a.name]["responses"]["抗力の主応答"]["zero_aligned"])
        self.assertFalse(result["calibrations"][self.b.name]["responses"]["抗力の主応答"]["zero_aligned"])
        self.assertTrue((target / "calibration_diagnostics.csv").exists())

    def test_malformed_session_file_is_not_silently_overwritten(self):
        self.store.path.write_text('broken json')
        with self.assertRaises(DataError):SessionStore(self.store.path)
        self.assertEqual(self.store.path.read_text(), 'broken json')

    def test_single_plot_and_outside_legend_for_comparison_and_residual(self):
        entries = [("normal", self.a, self.pin(self.a)), ("mirror", self.b, self.pin(self.b))]
        for residual in (False, True):
            fig = Figure(figsize=(10, 5));FigureCanvasAgg(fig)
            draw_response(fig, entries, "揚力→抗力の干渉", residual, True)
            fig.canvas.draw()
            self.assertEqual(len(fig.axes), 1)
            ax = fig.axes[0]
            self.assertIn('residual' if residual else 'Voltage change', ax.get_ylabel())
            self.assertGreaterEqual(ax.get_legend().get_window_extent().x0, ax.get_window_extent().x1)

    def test_zero_registration_rejects_csv_that_changed_since_preview(self):
        series = self.zero(self.a)
        with series.path.open("a") as file:file.write("\n")
        with self.assertRaisesRegex(DataError, "更新"):
            self.store.register(self.a, series, self.settings, "安定", True)
        self.assertEqual(self.store.references, {})

    def test_zero_registration_rejects_old_calibration_channels(self):
        swapped = replace(self.settings, drag_column=7, lift_column=6)
        with self.assertRaisesRegex(DataError, "CH"):
            self.store.register(self.a, self.zero(self.a), swapped, "安定", True)

    def test_live_pane_preserves_distinct_zeros_and_reports_unloaded_return_globally(self):
        a_ref = self.pin(self.a);self.pin(self.b)
        pane = DiagnosticPane.__new__(DiagnosticPane)
        series = self.zero(self.a)
        pane.app = SimpleNamespace(settings=self.settings, calibrations={self.a.name: self.a, self.b.name: self.b},
            selected_path=lambda:series.path, series={series.path:series}, states={series.path:"安定"}, diagnostic_status=Variable(""))
        pane.store = self.store;pane.problem = ""
        pane.group = Variable(self.a.name);pane.normal = Variable(self.a.name);pane.mirror = Variable(self.b.name)
        pane.view = Variable("揚力→抗力の干渉");pane.compare = Variable(True);pane.residual = Variable(False);pane.quadratic = Variable(True)
        pane.group_combo = Widget();pane.normal_combo = Widget();pane.mirror_combo = Widget()
        pane.details = Widget();pane.alert_label = Widget();pane.banner = Variable("")
        pane.figure = Figure(figsize=(10, 5));pane.canvas = SimpleNamespace(draw_idle=lambda:None)
        pane.refresh()
        self.assertEqual(pane.current_snapshot["alerts"], [])
        self.assertTrue(all(info["valid"] for info in pane.current_snapshot["references"].values()))
        # Rebuilding an unchanged file list must not reset a local group choice or confirmation.
        pane.app.mode_key = "calibration"
        pane.unloaded = Variable(True)
        pane.selected_identity = (series.path, series.sha256)
        pane.group.set(self.b.name)
        pane.follow_selected()
        self.assertEqual(pane.group.get(), self.b.name)
        self.assertTrue(pane.unloaded.get())
        pane.app.calibrations[self.a.name] = replace(self.a, selected=None)
        pane.refresh()
        self.assertIn("待機", pane.banner.get())
        pane.app.calibrations[self.a.name] = self.a
        file = self.root / "force" / "force.CSV"
        voltage_csv(file, np.tile(np.asarray(a_ref["mean"]) + [.2, 0], (100, 1)), fs=10)
        self.store.check(calibration_folder(self.a), read_series(file, self.settings), self.settings, "安定", True)
        pane.refresh()
        self.assertIn("基準状態への復帰", pane.banner.get())
        self.assertIn(pane.banner.get(), pane.app.diagnostic_status.get())
        self.assertEqual(self.store.active(calibration_folder(self.a), self.settings), a_ref)


if __name__ == "__main__":
    unittest.main()
