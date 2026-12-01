from dataclasses import replace
import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from core import (DataError, Settings, candidate_files, classify_measurement, export_measurement_pairs,
                  export_series, group_measurements, read_series, series_settings)
from demo import voltage_csv


class NamingTests(unittest.TestCase):
    def test_default_all_cp_numbers_and_case(self):
        s = Settings()
        for name, orientation, repeat in (("force.CSV", "normal", "base"), ("force2.CSV", "mirror", "base"),
                                           ("FORCE_CP2.csv", "normal", "CP2"), ("force2_CP12.CSV", "mirror", "CP12")):
            record = classify_measurement(name, s)
            self.assertEqual((record.orientation, record.repeat_id), (orientation, repeat))
        for name in ("force.Ccr", "force20.CSV", "force_CPfoo.CSV", "force2_CP1_backup.CSV"):
            self.assertIsNone(classify_measurement(name, s))

    def test_custom_templates_and_marker(self):
        s = replace(Settings(), normal_filename_template="alpha0{cp}.csv", mirror_filename_template="alpha180{cp}.csv", repeat_marker="-CP")
        s.validate()
        self.assertEqual(classify_measurement("alpha180-CP3.csv", s).orientation, "mirror")
        self.assertEqual(classify_measurement("alpha0.csv", s).repeat_id, "base")
        self.assertIsNone(classify_measurement("force.CSV", s))

    def test_ambiguous_templates_rejected(self):
        s = replace(Settings(), mirror_filename_template="force{cp}.csv")
        with self.assertRaises(DataError):
            s.validate()
        for bad in ("../force{cp}.csv", "force*.CSV", "force{unknown}.csv"):
            with self.assertRaises(DataError):
                replace(Settings(), normal_filename_template=bad).validate()

    def test_pair_numeric_order_and_baseline_separate_from_cp0(self):
        names = [Path(x) for x in ("force_CP12.CSV", "force2_CP12.CSV", "force_CP2.CSV", "force2_CP2.CSV", "force.CSV", "force2.CSV", "force_CP0.CSV")]
        groups = group_measurements(names, Settings())
        self.assertEqual(list(groups), ["base", "CP0", "CP2", "CP12"])
        self.assertEqual(len(groups["CP12"]), 2)
        self.assertEqual(len(groups["CP0"]), 1)

    def test_duplicate_canonical_cp_number_rejected(self):
        with self.assertRaises(DataError):
            group_measurements([Path("force_CP1.CSV"), Path("force_CP01.csv")], Settings())

    def test_filter_and_pairing_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("force_CP2.CSV", "force2_CP2.CSV", "unrelated.CSV", "force_CP2.Ccr"):
                (root / name).touch()
            selected = candidate_files(root, "measurement", settings=Settings())
            self.assertEqual(len(selected), 2)
            export_measurement_pairs(selected, root / "out", Settings())
            with (root / "out" / "measurement_pairing.csv").open(encoding="utf-8-sig") as f:
                row = next(csv.DictReader(f))
            self.assertEqual((row["Repeat"], row["Pair_Status"]), ("CP2", "complete"))

    def test_parent_reads_both_measurement_folders_and_pairs_across_them(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            expected = {root / folder / name for folder, name in (
                ("force", "force.CSV"), ("force", "force_CP12.CSV"),
                ("force2", "force2.CSV"), ("force2", "force2_CP12.CSV"))}
            for path in expected | {root / "force2" / "force2.Ccr", root / "force2" / "unrelated.CSV",
                                    root / "force2" / "archive" / "force2_CP99.CSV",
                                    root / "calib_force" / "Lift" / "0000.CSV"}:
                path.parent.mkdir(parents=True, exist_ok=True);path.touch()
            selected = candidate_files(root, "measurement", settings=Settings())
            self.assertEqual(set(selected), expected)
            groups = group_measurements(selected, Settings())
            self.assertEqual(list(groups), ["base", "CP12"])
            self.assertTrue(all(set(pair) == {"normal", "mirror"} for pair in groups.values()))
            self.assertEqual(set(candidate_files(root / "force2", "measurement", settings=Settings())),
                             {path for path in expected if path.parent.name == "force2"})

    def test_mirror_only_folder_under_parent_is_discovered(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);path = root / "force2" / "force2.CSV"
            path.parent.mkdir();path.touch()
            self.assertEqual(candidate_files(root, "measurement", settings=Settings()), [path])

    def test_split_folders_respect_custom_templates_and_case(self):
        settings = replace(Settings(), normal_filename_template="alpha0{cp}.csv",
                           mirror_filename_template="alpha180{cp}.csv", repeat_marker="-CP")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {root / "Force" / "ALPHA0-CP2.CSV", root / "FORCE2" / "alpha180-CP2.csv"}
            for path in paths:
                path.parent.mkdir();path.touch()
            selected = candidate_files(root, "measurement", settings=settings)
            self.assertEqual(set(selected), paths)
            self.assertEqual(set(group_measurements(selected, settings)["CP2"]), {"normal", "mirror"})

    def test_root_csv_is_read_with_subfolders_and_output_is_excluded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            normal = root / "force.CSV";normal.touch()
            mirror = root / "force2" / "force2.CSV";mirror.parent.mkdir();mirror.touch()
            self.assertEqual(set(candidate_files(root, "measurement", settings=Settings())), {normal, mirror})
            self.assertEqual(candidate_files(root, "measurement", mirror.parent, Settings()), [normal])

    def test_duplicate_measurement_copies_in_separate_folders_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("force", "force2"):
                path = root / folder / "force2.CSV";path.parent.mkdir();path.touch()
            with self.assertRaisesRegex(DataError, "重複"):
                candidate_files(root, "measurement", settings=Settings())

    def test_per_file_header_rate_used_for_fft_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = root / "force.CSV"
            voltage_csv(p, np.ones((100, 2)))
            lines = p.read_text().splitlines()
            lines[3] = "測定間隔,100ms"
            p.write_bytes(("\n".join(lines) + "\n").encode("cp932"))
            s = Settings()
            series = read_series(p, s)
            self.assertEqual(series_settings(series, s).sample_rate_hz, 10)
            export_series(series, None, root / "out", s)
            data = json.loads((root / "out" / "metadata.json").read_text())
            self.assertEqual(data["effective_sample_rate_hz"], 10)
            self.assertAlmostEqual(data["fft"]["df_hz"], 0.1)
            with self.assertRaises(DataError):
                read_series(p, replace(s, use_header_sample_rate=False))


if __name__ == "__main__":
    unittest.main()
