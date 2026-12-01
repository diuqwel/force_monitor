"""Integration checks of actual acquisition-folder transitions, without a display."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from app import analyze, App
from core import FileMonitor, Settings, candidate_files, fit_points, group_measurements
from demo import generate_demo, voltage_csv, force_csv


class Variable:
    def __init__(self, value):
        self.value = value
    def get(self):
        return self.value


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = generate_demo(Path(self.temp.name) / "demo")
        self.settings = Settings()
    def tearDown(self):
        self.temp.cleanup()

    def analyze_stable(self):
        monitor = FileMonitor()
        paths = candidate_files(self.folder, "calibration")
        monitor.poll(paths, 1.5, now=0)
        _, stable, pending, _ = monitor.poll(paths, 1.5, now=2)
        return analyze(self.folder, "calibration", self.settings, stable, pending)

    def test_pending_pairs_then_refit_then_delete(self):
        monitor = FileMonitor()
        paths = candidate_files(self.folder, "calibration")
        _, stable, pending, _ = monitor.poll(paths, 1.5, now=0)
        first = analyze(self.folder, "calibration", self.settings, stable, pending)
        self.assertEqual(len(first["series"]), 28)
        self.assertTrue(all(c.active is None for c in first["calibrations"].values()))
        second = self.analyze_stable()
        self.assertEqual(len(second["calibrations"]["calib_force"].points), 14)
        p = self.folder / "calib_force" / "Drag" / "9999.CSV"
        voltage_csv(p, np.tile([0.3, 0.2], (99, 1)))
        missing = self.analyze_stable()
        self.assertEqual(len(missing["calibrations"]["calib_force"].points), 14)
        self.assertTrue(any("9999" in m and "CSV待ち" in m for m in missing["calibrations"]["calib_force"].messages))
        force_csv(p.with_name("9999F.csv"), np.full(99, 0.53))
        complete = self.analyze_stable()
        self.assertEqual(len(complete["calibrations"]["calib_force"].points), 15)
        p.unlink()
        p.with_name("9999F.csv").unlink()
        deleted = self.analyze_stable()
        self.assertEqual(len(deleted["calibrations"]["calib_force"].points), 14)

    def test_invalid_complete_pair_blocks_fit(self):
        p = self.folder / "calib_force" / "Drag" / "0000.CSV"
        text = p.read_text().splitlines()
        text[29] = "invalid,row"
        p.write_text("\n".join(text) + "\n")
        result = self.analyze_stable()
        self.assertIsNone(result["calibrations"]["calib_force"].active)
        self.assertIsNotNone(result["calibrations"]["calib_force2"].active)
        self.assertTrue(result["errors"])

    def test_orientation_assignment_never_falls_back_silently(self):
        result = self.analyze_stable()
        # Test the real controller rule without constructing a Tk window.
        app = App.__new__(App)
        app.mode = Variable("本測定")
        app.main_model = Variable("自動（force/force2名で対応）")
        app.calibrations = result["calibrations"]
        app.external = {}
        for stem, group in (("force", "calib_force"), ("force_CP1", "calib_force"),
                            ("force2", "calib_force2"), ("force2_CP1", "calib_force2")):
            fit, name = app.active_fit(self.folder / "force" / (stem + ".CSV"))
            self.assertIsNotNone(fit)
            self.assertEqual(name, group)
        fit, _ = app.active_fit(self.folder / "force" / "new_case.CSV")
        self.assertIsNone(fit)
        fit, _ = app.active_fit(self.folder.parent / "another_experiment" / "force" / "force.CSV")
        self.assertIsNone(fit)

    def test_mirror_folder_added_while_monitoring_is_loaded_and_assigned(self):
        held = Path(self.temp.name) / "held"
        held.mkdir()
        mirrors = list((self.folder / "force").glob("force2*.CSV"))
        for path in mirrors:path.rename(held / path.name)
        monitor = FileMonitor()
        paths = candidate_files(self.folder, "measurement", settings=self.settings)
        monitor.poll(paths, 1.5, now=0)
        _, stable, pending, _ = monitor.poll(paths, 1.5, now=2)
        first = analyze(self.folder, "measurement", self.settings, stable, pending)
        self.assertEqual(len(first["series"]), 2)
        self.assertEqual(len(first["warnings"]), 2)
        mirror_folder = self.folder / "force2";mirror_folder.mkdir()
        for path in held.iterdir():path.rename(mirror_folder / path.name)
        paths = candidate_files(self.folder, "measurement", settings=self.settings)
        changed, _, pending, _ = monitor.poll(paths, 1.5, now=3)
        self.assertEqual(changed, {mirror_folder / p.name for p in mirrors})
        self.assertEqual(pending, changed)
        _, stable, pending, _ = monitor.poll(paths, 1.5, now=5)
        complete = analyze(self.folder, "measurement", self.settings, stable, pending)
        self.assertEqual(len(complete["series"]), 4)
        self.assertEqual(complete["errors"], [])
        self.assertEqual(complete["warnings"], [])
        self.assertTrue(all(state == "安定" for state in complete["states"].values()))
        self.assertTrue(all(set(pair) == {"normal", "mirror"}
                            for pair in group_measurements(complete["series"], self.settings).values()))
        app = App.__new__(App);app.settings = self.settings
        app.mode = Variable("本測定");app.main_model = Variable("自動")
        app.calibrations = self.analyze_stable()["calibrations"];app.external = {}
        for path in complete["series"]:
            expected = "calib_force2" if path.parent == mirror_folder else "calib_force"
            fit, name = app.active_fit(path)
            self.assertEqual(name, expected)
            self.assertIs(fit, app.calibrations[expected].active)


if __name__ == "__main__":
    unittest.main()
