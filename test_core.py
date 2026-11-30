"""Numerical and file-boundary regression tests. python -m unittest -v"""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from core import (DataError, FileMonitor, Point, Series, Settings, build_calibration,
                  candidate_files, collect_points, export_calibration, export_series,
                  fit_points, load_fit, pair_paths, read_series, spectrum)
from demo import force_csv, voltage_csv


K = np.array([[2.0, 0.35, -0.14], [-0.2, 3.0, 0.26]])


def exact_points():
    points = []
    for c, axis in enumerate(("Drag", "Lift")):
        for i, load in enumerate((-1.0, 0.0, 0.4, 2.0)):
            force = np.zeros(2)
            force[c] = load
            voltage = np.linalg.solve(K[:, :2], force - K[:, 2])
            dummy = Series(Path(f"{axis}/{i}.csv"), voltage[None, :], "utf-8", "test", (0, 0, 0))
            points.append(Point(axis, str(i), dummy, dummy, voltage, force, np.zeros(2), 0.0, 100, 100))
    return points


class CalibrationTests(unittest.TestCase):
    def test_matrix_recovery_and_zero_unloaded(self):
        fit = fit_points(exact_points(), "matrix")
        np.testing.assert_allclose(fit.matrix, K, atol=2e-14)
        for axis in ("Drag", "Lift"):
            self.assertLess(fit.stats[axis]["all"]["rmse"], 1e-14)
            self.assertIsNone(fit.stats[axis]["unloaded"]["r2"])

    def test_linear_uses_own_loading_points_only(self):
        points = exact_points()
        fit = fit_points(points, "linear")
        self.assertEqual(fit.matrix[0, 1], 0)
        self.assertEqual(fit.matrix[1, 0], 0)
        for c, axis in enumerate(("Drag", "Lift")):
            subset = [p for p in points if p.axis == axis]
            v = np.array([p.voltage for p in subset])
            f = np.array([p.applied[c] for p in subset])
            np.testing.assert_allclose(fit.predict(v)[:, c], f, atol=1e-14)
            self.assertGreater(fit.stats[axis]["unloaded"]["rmse"], 0.01)

    def test_rank_deficiency_blocks_matrix(self):
        points = exact_points()
        for point in points:
            point.voltage[1] = 2 * point.voltage[0]
        with self.assertRaises(DataError):
            fit_points(points, "matrix")

    def test_auto_and_manual_selection(self):
        points = exact_points()
        points[0].applied[0] += 0.8
        settings = replace(Settings(), model_method="auto", auto_threshold_percent=0.001)
        cal = build_calibration("sample", points, settings)
        self.assertEqual(cal.selected, "linear")
        self.assertTrue(any("自動切替" in m for m in cal.messages))
        cal = build_calibration("sample", points, replace(settings, model_method="matrix"))
        self.assertEqual(cal.selected, "matrix")

    def test_not_enough_points_no_stale_model(self):
        cal = build_calibration("x", exact_points()[:1], Settings())
        self.assertIsNone(cal.active)


class CSVTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.s = Settings()

    def tearDown(self):
        self.temp.cleanup()

    def test_columns_encoding_and_no_final_newline(self):
        p = self.root / "a.CSV"
        voltage_csv(p, np.array([[1.2, -0.4], [1.4, -0.3]]))
        text = p.read_text().replace("SYNTHETIC DEMO DATA - NOT EXPERIMENTAL", "測定情報").rstrip("\n")
        p.write_bytes(text.encode("cp932"))
        result = read_series(p, self.s)
        self.assertEqual(result.encoding, "cp932")
        np.testing.assert_allclose(result.values, [[1.2, -0.4], [1.4, -0.3]])

    def test_partial_last_line_and_interior_error(self):
        p = self.root / "a.csv"
        voltage_csv(p, np.ones((4, 2)))
        with p.open("a") as f:
            f.write("5,2026/11/26,12:00:00,0.05,0,1,")
        result = read_series(p, self.s, allow_partial=True)
        self.assertEqual(len(result.values), 4)
        self.assertEqual(len(result.warnings), 1)
        with self.assertRaises(DataError):
            read_series(p, self.s, allow_partial=False)
        with p.open("a") as f:
            f.write("\n6,2026/11/26,12:00:00,0.06,0,1,1\n")
        with self.assertRaises(DataError):
            read_series(p, self.s, allow_partial=True)

    def test_complete_bad_final_sample_is_not_dropped(self):
        p = self.root / "bad.csv"
        voltage_csv(p, np.ones((4, 2)))
        with p.open("a") as f:
            f.write("5,0,0,0,0,nan,1\n")
        with self.assertRaises(DataError):
            read_series(p, self.s, allow_partial=True)

    def test_pairing_missing_case_insensitive_and_duplicate(self):
        folder = self.root / "Drag"
        folder.mkdir()
        voltage_csv(folder / "0000.CSV", np.ones((99, 2)))
        pairs, messages = pair_paths(folder)
        self.assertFalse(pairs)
        self.assertTrue(messages)
        force_csv(folder / "0000F.csv", np.ones(100))
        pairs, messages = pair_paths(folder)
        self.assertEqual(len(pairs), 1)
        self.assertFalse(messages)
        force_csv(folder / "0000f.CSV", np.ones(100))
        with self.assertRaises(DataError):
            pair_paths(folder)

    def test_first100_independent_counts_scale_and_stability(self):
        group = self.root / "calib_force"
        voltage_csv(group / "Drag" / "0000.CSV", np.r_[np.ones((99, 2)), [[9, 9]], [[1000, 1000]]])
        force_csv(group / "Drag" / "0000F.csv", np.r_[np.ones(99), 500])
        points, _ = collect_points(group, replace(self.s, force_scale_to_n=9.80665))
        self.assertEqual(points[0].strain_count, 100)
        self.assertEqual(points[0].force_count, 100)
        np.testing.assert_allclose(points[0].voltage, [1.08, 1.08])
        self.assertAlmostEqual(points[0].applied[0], 5.99 * 9.80665)
        waiting, messages = collect_points(group, self.s, stable=set())
        self.assertFalse(waiting)
        self.assertTrue(any("書込" in m for m in messages))

    def test_export_import_and_force_location(self):
        points = exact_points()
        cal = build_calibration("cal", points, self.s)
        export_calibration(cal, self.root / "out", self.s)
        for suffix in ("dat", "json"):
            fit = load_fit(self.root / "out" / ("calibration_selected." + suffix))
            np.testing.assert_allclose(fit.matrix, K, atol=1e-14)
        p = self.root / "raw.csv"
        voltage_csv(p, np.tile([0.1, 0.3], (100, 1)))
        series = read_series(p, self.s)
        export_series(series, cal.active, self.root / "gauge", self.s, gauge=True)
        export_series(series, cal.active, self.root / "model", self.s, gauge=False)
        gauge = np.genfromtxt(self.root / "gauge" / "timeseries.csv", delimiter=",", skip_header=1)
        model = np.genfromtxt(self.root / "model" / "timeseries.csv", delimiter=",", skip_header=1)
        np.testing.assert_allclose(model[:, 3:5], gauge[:, 3:5] * 154 / 591)
        metadata = json.loads((self.root / "model" / "metadata.json").read_text())
        self.assertEqual(metadata["fft"]["n"], 100)
        self.assertEqual(metadata["force_location"], "model")
        self.assertEqual(metadata["source_sha256"], series.sha256)
        self.assertTrue((self.root / "model" / "fft.csv").is_file())

    def test_legacy_linear_dat(self):
        p = self.root / "linear.dat"
        p.write_text("2 -0.1 3 0.2\n")
        np.testing.assert_allclose(load_fit(p).matrix, [[2, 0, -0.1], [0, 3, 0.2]])

    def test_monitor_add_append_stable_delete(self):
        p = self.root / "a.csv"
        p.write_text("1\n")
        monitor = FileMonitor()
        changed, stable, pending, deleted = monitor.poll([p], 1.5, now=0)
        self.assertIn(p, changed)
        self.assertIn(p, pending)
        self.assertFalse(stable)
        _, stable, _, _ = monitor.poll([p], 1.5, now=2)
        self.assertIn(p, stable)
        p.write_text("1\n2\n")
        changed, stable, pending, _ = monitor.poll([p], 1.5, now=3)
        self.assertIn(p, changed)
        self.assertFalse(stable)
        self.assertIn(p, pending)
        p.unlink()
        _, _, _, deleted = monitor.poll([], 1.5, now=4)
        self.assertIn(p, deleted)


class FFTTests(unittest.TestCase):
    def test_hann_and_rectangular_peak_amplitude(self):
        n, fs = 1000, 100
        t = np.arange(n) / fs
        for window in ("hann", "rectangular"):
            result = spectrum(7 + 2.4 * np.sin(2 * np.pi * 7 * t), replace(Settings(), fft_window=window))
            i = np.argmax(result.amplitude[:, 0])
            self.assertAlmostEqual(result.frequency[i], 7)
            self.assertAlmostEqual(result.amplitude[i, 0], 2.4)
            self.assertAlmostEqual(result.df_hz, 0.1)

    def test_nyquist_and_dc_not_doubled(self):
        s = replace(Settings(), fft_window="rectangular", remove_mean=False)
        result = spectrum(3 + 2 * (-1.) ** np.arange(100), s)
        self.assertAlmostEqual(result.amplitude[0, 0], 3)
        self.assertAlmostEqual(result.amplitude[-1, 0], 2)

    def test_odd_length_last_bin_doubled(self):
        n = 101
        x = 1.7 * np.cos(2 * np.pi * 50 * np.arange(n) / n)
        result = spectrum(x, replace(Settings(), fft_window="rectangular"))
        self.assertAlmostEqual(result.amplitude[-1, 0], 1.7)

    def test_psd_integrates_to_variance(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=1023)
        result = spectrum(x, replace(Settings(), fft_window="rectangular"))
        self.assertAlmostEqual(float(result.psd.sum() * result.df_hz), x.var(), places=12)

    def test_complex_fft_after_affine_crosstalk_transform(self):
        rng = np.random.default_rng(24)
        v = rng.normal(size=(256, 2)) + [4, 5]
        s = Settings()
        fit = fit_points(exact_points(), "matrix")
        raw, converted = spectrum(v, s), spectrum(fit.predict(v), s)
        z = raw.real + 1j * raw.imag
        np.testing.assert_allclose(converted.real + 1j * converted.imag, z @ K[:, :2].T, atol=2e-14)

    def test_range_and_latest_points(self):
        x = np.arange(1000.)
        result = spectrum(x, replace(Settings(), fft_start_s=2, fft_end_s=7, fft_points=128))
        self.assertEqual((result.start_index, result.end_index, result.n), (572, 700, 128))
        with self.assertRaises(DataError):
            spectrum(x, replace(Settings(), fft_start_s=20))


if __name__ == "__main__":
    unittest.main()
