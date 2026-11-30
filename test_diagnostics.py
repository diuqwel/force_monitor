"""BAL sessions, offset-independent cross-talk checks, and read-only scientific processing."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from core import (Calibration, DataError, FileMonitor, Settings, build_calibration, collect_points, read_series,
                  export_calibration, export_series, load_fit, read_force_references)
from demo import voltage_csv, force_csv
from diagnostics import (Limits, RESPONSES, SessionStore, calibration_alerts, calibration_folder,
                         comparison_alerts, export_diagnostics, reference_rows, reference_status, response_data, voltage_stability)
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


class Tree:
    def __init__(self):self.items = {};self.selected = ();self.tags = {}
    def configure(self, **kwargs):pass
    def tag_configure(self, tag, **kwargs):self.tags[tag] = kwargs
    def exists(self, item):return item in self.items
    def insert(self, parent, index, iid=None, **kwargs):
        item = iid or str(len(self.items));self.items[item] = kwargs;return item
    def item(self, item, option=None, **kwargs):
        self.items[item].update(kwargs)
        return self.items[item].get(option, ()) if option else self.items[item]
    def get_children(self):return tuple(self.items)
    def delete(self, item):del self.items[item]
    def selection(self):return self.selected
    def selection_set(self, item):self.selected = (item,)
    def focus(self, item):pass
    def see(self, item):pass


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

    def zero(self, calibration, axis="Drag"):
        return next(p.strain for p in calibration.points if p.axis == axis and p.prefix == "0000")

    def pin(self, calibration, axis="Drag"):
        return self.store.register(calibration, self.zero(calibration, axis), self.settings, "安定", True)

    def test_independent_bal_offsets_do_not_change_sensitivity_or_delta_curves(self):
        ra = {axis:self.pin(self.a, axis) for axis in ("Drag", "Lift")}
        rb = {axis:self.pin(self.b, axis) for axis in ("Drag", "Lift")}
        self.assertFalse(np.allclose(ra["Drag"]["mean"], rb["Drag"]["mean"]))
        for response in RESPONSES:
            axis = RESPONSES[response][0]
            a, b = response_data(self.a, response, ra[axis]), response_data(self.b, response, rb[axis])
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

    def test_all_four_references_persist_and_registering_lift_does_not_replace_drag(self):
        references = {(cal.name, axis):self.pin(cal, axis) for cal in (self.a, self.b) for axis in ("Drag", "Lift")}
        new_lift = self.pin(self.a, "Lift")
        restored = SessionStore(self.store.path)
        for cal in (self.a, self.b):
            for axis in ("Drag", "Lift"):
                expected = new_lift if cal is self.a and axis == "Lift" else references[cal.name, axis]
                self.assertEqual(restored.active(calibration_folder(cal), self.settings, axis), expected)
        self.assertEqual(len(restored.references), 4)

    def test_legacy_folder_reference_migrates_only_to_its_source_direction(self):
        reference = self.pin(self.a, "Lift")
        legacy = dict(reference);legacy.pop("axis")
        data = json.loads(self.store.path.read_text())
        data["schema_version"] = 1
        data["references"] = {"old_folder_and_channels_key":[legacy]}
        self.store.path.write_text(json.dumps(data))
        restored = SessionStore(self.store.path)
        self.assertEqual(restored.active(calibration_folder(self.a), self.settings, "Lift"), reference)
        self.assertIsNone(restored.active(calibration_folder(self.a), self.settings, "Drag"))
        self.assertIsNone(restored.active(calibration_folder(self.b), self.settings, "Lift"))
        restored.save()
        self.assertEqual(json.loads(self.store.path.read_text())["schema_version"], 2)

    def test_saved_direction_cannot_disagree_with_source_folder(self):
        self.pin(self.a)
        data = json.loads(self.store.path.read_text())
        next(iter(data["references"].values()))[0]["axis"] = "Lift"
        self.store.path.write_text(json.dumps(data))
        with self.assertRaises(DataError):SessionStore(self.store.path)

    def test_four_status_rows_keep_unregistered_and_changed_sources_distinct(self):
        self.pin(self.a, "Drag");self.pin(self.b, "Lift")
        calibrations = {cal.name:cal for cal in (self.a, self.b)}
        rows = reference_rows(calibrations, self.store, self.settings, self.a.name, self.b.name)
        self.assertEqual([(r["position"], r["axis"], r["state"]) for r in rows],
                         [("順位置", "Drag", "registered"), ("順位置", "Lift", "missing"),
                          ("反転位置", "Drag", "missing"), ("反転位置", "Lift", "registered")])
        self.zero(self.a).path.write_text('updated')
        rows = reference_rows(calibrations, self.store, self.settings, self.a.name, self.b.name)
        self.assertEqual([r["state"] for r in rows], ["warning", "missing", "missing", "registered"])
        self.assertIn("更新", rows[0]["reason"])
        # Reassigned normal/mirror groups must use those mappings, not folder-name guesses.
        swapped = reference_rows(calibrations, self.store, self.settings, self.b.name, self.a.name)
        self.assertEqual((swapped[1]["position"], swapped[1]["calibration"], swapped[1]["state"]),
                         ("順位置", self.b.name, "registered"))

    def test_direction_specific_entries_never_borrow_other_axis_reference(self):
        drag = self.pin(self.a, "Drag")
        pane = DiagnosticPane.__new__(DiagnosticPane)
        pane.app = SimpleNamespace(calibrations={self.a.name:self.a}, settings=self.settings)
        pane.store = self.store;pane.group = Variable(self.a.name);pane.compare = Variable(False)
        pane.reference_axis = Variable("Drag");pane.view = Variable("揚力→抗力の干渉")
        self.assertIsNone(pane.entries()[0][2])
        pane.view.set("抗力→揚力の干渉")
        self.assertEqual(pane.entries()[0][2], drag)
        with self.assertRaisesRegex(DataError, "方向"):
            response_data(self.a, "揚力→抗力の干渉", drag)

    def test_registration_table_and_csv_markers_show_source_and_status(self):
        reference = self.pin(self.a, "Lift")
        pane = DiagnosticPane.__new__(DiagnosticPane)
        file_tree = Tree();paths = {}
        for axis in ("Drag", "Lift"):
            paths[file_tree.insert("", "end", text="0000.CSV", tags=())] = self.zero(self.a, axis).path
        pane.app = SimpleNamespace(files=file_tree, path_by_item=paths)
        pane.reference_table = Tree();pane.reference_items = {};pane.registration_target = Variable("")
        pane.group = Variable(self.a.name);pane.reference_axis = Variable("Lift");pane.unloaded = Variable(True)
        rows = reference_rows({self.a.name:self.a}, self.store, self.settings, self.a.name, self.b.name)
        pane.refresh_reference_table(rows);pane.refresh_file_markers(rows)
        self.assertEqual(pane.reference_table.item('reference-1', 'tags'), ('registered',))
        self.assertEqual(pane.reference_table.item('reference-1', 'values')[4], 'Lift/0000.CSV')
        self.assertIn('［基準］', file_tree.item('1', 'text'))
        self.assertEqual(file_tree.item('1', 'tags'), ('reference_registered',))
        self.assertEqual(file_tree.item('0', 'tags'), ())
        pane.refresh = lambda:None
        pane.reference_table.selection_set('reference-0');pane.select_reference_row()
        self.assertEqual(pane.reference_axis.get(), 'Drag')
        self.assertFalse(pane.unloaded.get())
        self.assertEqual(self.store.active(calibration_folder(self.a), self.settings, 'Lift'), reference)

    def test_measurement_return_requires_and_uses_explicit_reference_direction(self):
        drag = self.pin(self.a, "Drag");lift = self.pin(self.a, "Lift")
        file = self.root / 'force' / 'force.CSV'
        voltage_csv(file, np.tile(lift['mean'], (100, 1)), fs=10)
        series = read_series(file, self.settings)
        with self.assertRaisesRegex(DataError, 'DragまたはLift'):
            self.store.check(calibration_folder(self.a), series, self.settings, '安定', True)
        result = self.store.check(calibration_folder(self.a), series, self.settings, '安定', True, axis='Lift')
        self.assertEqual(result['reference_id'], lift['id'])
        self.assertNotEqual(result['reference_id'], drag['id'])
        with self.assertRaisesRegex(DataError, '方向'):
            self.store.check(calibration_folder(self.a), self.zero(self.a), self.settings, '安定', True, axis='Lift')

    def test_diagnostics_do_not_modify_affine_force_conversion_or_input(self):
        matrix = self.a.active.matrix.copy()
        series = self.zero(self.a)
        voltage = series.values.copy()
        digest = hashlib.sha256(series.path.read_bytes()).hexdigest()
        refs = {axis:self.pin(self.a, axis) for axis in ("Drag", "Lift")}
        expected = self.a.active.predict(voltage)
        for response in RESPONSES:
            response_data(self.a, response, refs[RESPONSES[response][0]])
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

    def offset_force_gauge_readings(self, calibration):
        for point in calibration.points:
            offset = 3.0 if point.axis == "Drag" else 5.0
            force_csv(point.force.path, point.force.values[:, 0] + offset)

    def test_nonzero_voltage_is_preserved_and_force_gauge_reading_is_only_recorded(self):
        self.offset_force_gauge_readings(self.a)
        points, messages = collect_points(calibration_folder(self.a), self.settings)
        absolute = build_calibration(self.a.name, points, self.settings, messages)
        reference = self.store.register(absolute, self.zero(absolute), self.settings, "安定", True)
        np.testing.assert_allclose(reference["mean"], [4., -3.])
        self.assertEqual(reference["raw_force_csv_mean_n"], 3.)
        self.assertEqual(reference["force_sources"]["Lift"]["mean_n"], 5.)
        self.assertTrue(reference_status(reference, self.settings)[0])

    def test_old_relative_setting_cannot_subtract_force_reference(self):
        self.offset_force_gauge_readings(self.a)
        settings = replace(self.settings, calibration_force_relative=True)
        points, warnings = collect_points(calibration_folder(self.a), settings)
        calibration = build_calibration(self.a.name, points, settings, warnings)
        self.assertIsNotNone(calibration.active)
        self.assertEqual(calibration.active.force_basis, "csv_value")
        self.assertNotIn("calibration_force_relative", asdict(settings))
        for point in points:
            c = 0 if point.axis == "Drag" else 1
            self.assertAlmostEqual(point.applied[c], point.force.values[:, 0].mean())
        original_points, _ = collect_points(calibration_folder(self.a), self.settings)
        original = build_calibration(self.a.name, original_points, self.settings)
        np.testing.assert_array_equal(calibration.active.matrix, original.active.matrix)

    def test_force_gauge_values_are_used_directly(self):
        self.offset_force_gauge_readings(self.a)
        points, _ = collect_points(calibration_folder(self.a), self.settings)
        self.assertEqual(next(p.applied[0] for p in points if p.axis == "Drag" and p.prefix == "0000"), 3.)
        self.assertEqual(next(p.applied[1] for p in points if p.axis == "Lift" and p.prefix == "0000"), 5.)

    def test_missing_or_pending_reference_warns_without_discarding_other_pairs(self):
        settings = self.settings
        root = calibration_folder(self.a)
        (root / "Lift" / "0000F.csv").unlink()
        points, messages = collect_points(root, settings)
        self.assertTrue(any("基準" in message for message in messages))
        self.assertTrue(any(p.axis == "Lift" for p in points))
        self.assertIsNotNone(build_calibration(self.a.name, points, settings, messages).active)
        stable = {p for p in root.rglob('*') if p.is_file() and '0000' not in p.name}
        points, messages = collect_points(root, settings, stable=stable)
        self.assertTrue(points)
        self.assertTrue(all(p.prefix != "0000" for p in points))
        self.assertTrue(any("書込完了" in message for message in messages))

    def test_force_gauge_file_update_does_not_move_the_voltage_reference(self):
        ref = self.pin(self.a)
        file = Path(ref["force_sources"]["Drag"]["path"])
        force_csv(file, np.full(100, 10.))
        valid, reason = reference_status(ref, self.settings)
        self.assertTrue(valid)
        self.assertEqual(read_force_references(calibration_folder(self.a), self.settings)["Drag"]["mean_n"], 10.)
        self.assertEqual(self.store.active(calibration_folder(self.a), self.settings), ref)

    def test_force_gauge_metadata_and_rejection_of_old_relative_calibration(self):
        self.offset_force_gauge_readings(self.a)
        settings = self.settings
        points, messages = collect_points(calibration_folder(self.a), settings)
        calibration = build_calibration(self.a.name, points, settings, messages)
        export_calibration(calibration, self.root / "fit", settings)
        file = self.root / "fit" / "calibration_selected.json"
        data = json.loads(file.read_text())
        self.assertEqual(data["calibration_force_basis"], "csv_value")
        self.assertEqual(data["force_gauge_reference_readings"]["Drag"]["mean_n"], 3.)
        self.assertTrue(any(source["force_gauge_reference"]["mean_n"] == 3 for source in data["sources"]))
        data["calibration_force_basis"] = "relative_0000"
        file.write_text(json.dumps(data))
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
        self.offset_force_gauge_readings(self.a)
        settings = replace(self.settings, force_scale_to_n=9.80665)
        points, _ = collect_points(calibration_folder(self.a), settings)
        point = next(p for p in points if p.axis == "Drag" and p.prefix == "0100")
        self.assertAlmostEqual(point.applied[0], 4 * 9.80665)
        self.assertAlmostEqual(point.force.logger_metadata["force_gauge_baseline"]["mean_n"], 3 * 9.80665)

    def test_old_setting_is_accepted_but_not_written_back(self):
        settings = Settings(**{**asdict(self.settings), "calibration_force_relative":True})
        settings.validate()
        self.assertNotIn("calibration_force_relative", asdict(settings))

    def test_0000f_is_read_without_a_voltage_pair_and_case_is_ignored(self):
        folder = calibration_folder(self.a)
        (folder / "Drag" / "0000.CSV").unlink()
        force_file = folder / "Drag" / "0000F.csv"
        force_file.rename(folder / "Drag" / "0000f.CSV")
        references = read_force_references(folder, self.settings)
        self.assertEqual(references["Drag"]["status"], "ready")
        self.assertEqual(references["Drag"]["samples"], 100)
        self.assertFalse(references["Drag"]["used_for_subtraction"])

    def test_invalid_or_duplicate_0000f_is_reported(self):
        folder = calibration_folder(self.a)
        file = folder / "Drag" / "0000F.csv"
        file.write_text('not a force csv')
        self.assertEqual(read_force_references(folder, self.settings)["Drag"]["status"], "invalid")
        force_csv(file, np.zeros(100))
        force_csv(file.with_name('0000f.CSV'), np.zeros(100))
        info = read_force_references(folder, self.settings)["Drag"]
        self.assertEqual(info["status"], "invalid")
        self.assertIn("重複", info["message"])

    def test_measurement_monitor_detects_reference_add_update_delete_without_refitting(self):
        settings = replace(self.settings, settle_seconds=0)
        matrix = self.a.active.matrix.copy()
        pane = DiagnosticPane.__new__(DiagnosticPane)
        pane.app = SimpleNamespace(settings=settings, calibrations={self.a.name:self.a}, mode_key="measurement")
        pane.store = self.store
        pane.force_reference_monitor = FileMonitor()
        pane.force_reference_stable = set();pane.force_reference_context = None
        updates = []
        pane.refresh = lambda: updates.append(calibration_alerts(self.a, self.store.limits))
        pane.poll_force_references()
        self.assertEqual(self.a.force_references["Drag"]["status"], "ready")
        file = calibration_folder(self.a) / "Drag" / "0000F.csv"
        file.unlink();pane.poll_force_references()
        self.assertEqual(self.a.force_references["Drag"]["status"], "missing")
        self.assertTrue(any("0000F" in message for message in updates[-1]))
        force_csv(file, np.full(100, .25));pane.poll_force_references()
        self.assertEqual(self.a.force_references["Drag"]["status"], "ready")
        self.assertAlmostEqual(self.a.force_references["Drag"]["mean_n"], .25)
        self.assertFalse(any("0000F" in message for message in updates[-1]))
        force_csv(file, np.full(100, .5));pane.poll_force_references()
        self.assertAlmostEqual(self.a.force_references["Drag"]["mean_n"], .5)
        np.testing.assert_array_equal(self.a.active.matrix, matrix)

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
        result = self.store.check(calibration_folder(self.a), series, self.settings, "安定", True, axis="Drag")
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
        self.assertEqual(result["calibrations"][self.a.name]["references"]["Drag"]["reference"]["id"], ref["id"])
        self.assertTrue(result["calibrations"][self.a.name]["responses"]["抗力の主応答"]["zero_aligned"])
        self.assertFalse(result["calibrations"][self.b.name]["responses"]["抗力の主応答"]["zero_aligned"])
        self.assertTrue((target / "calibration_diagnostics.csv").exists())

    def test_malformed_session_file_is_not_silently_overwritten(self):
        self.store.path.write_text('broken json')
        with self.assertRaises(DataError):SessionStore(self.store.path)
        self.assertEqual(self.store.path.read_text(), 'broken json')

    def test_single_plot_and_outside_legend_for_comparison_and_residual(self):
        entries = [("normal", self.a, self.pin(self.a, "Lift")), ("mirror", self.b, self.pin(self.b, "Lift"))]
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
        self.pin(self.a, "Lift");self.pin(self.b, "Lift")
        pane = DiagnosticPane.__new__(DiagnosticPane)
        series = self.zero(self.a)
        pane.app = SimpleNamespace(settings=self.settings, calibrations={self.a.name: self.a, self.b.name: self.b},
            selected_path=lambda:series.path, series={series.path:series}, states={series.path:"安定"}, diagnostic_status=Variable(""))
        pane.store = self.store;pane.problem = ""
        pane.group = Variable(self.a.name);pane.normal = Variable(self.a.name);pane.mirror = Variable(self.b.name)
        pane.reference_axis = Variable("Drag")
        pane.reference_table = Tree();pane.reference_items = {};pane.registration_target = Variable("")
        pane.view = Variable("揚力→抗力の干渉");pane.compare = Variable(True);pane.residual = Variable(False);pane.quadratic = Variable(True)
        pane.group_combo = Widget();pane.normal_combo = Widget();pane.mirror_combo = Widget()
        pane.details = Widget();pane.alert_label = Widget();pane.banner = Variable("")
        pane.figure = Figure(figsize=(10, 5));pane.canvas = SimpleNamespace(draw_idle=lambda:None)
        pane.refresh()
        self.assertEqual(pane.current_snapshot["alerts"], [])
        self.assertTrue(all(info["valid"] for group in pane.current_snapshot["references"].values() for info in group.values()))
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
        self.store.check(calibration_folder(self.a), read_series(file, self.settings), self.settings, "安定", True, axis="Drag")
        pane.refresh()
        self.assertIn("基準状態への復帰", pane.banner.get())
        self.assertIn(pane.banner.get(), pane.app.diagnostic_status.get())
        self.assertEqual(self.store.active(calibration_folder(self.a), self.settings), a_ref)
        missing_file = calibration_folder(self.a) / "Lift" / "0000F.csv"
        missing_file.unlink()
        info = read_force_references(calibration_folder(self.a), self.settings)
        pane.app.calibrations[self.a.name] = Calibration(self.a.name, [], {}, None, [], info)
        pane.refresh()
        self.assertIn("0000F", pane.banner.get())
        self.assertIn("0000F", pane.app.diagnostic_status.get())


if __name__ == "__main__":
    unittest.main()
