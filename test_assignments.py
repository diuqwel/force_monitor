from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from app import App
from core import (Settings,build_calibration,collect_points,resolve_calibration_group,
                  write_json,load_fit)
from demo import generate_demo


class Variable:
    def __init__(self,value):self.value=value
    def get(self):return self.value
    def set(self,value):self.value=value


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.folder=generate_demo(Path(self.temp.name)/"data")
        (self.folder/"calib_force").rename(self.folder/"calib")
        (self.folder/"calib_force2").rename(self.folder/"calib2")
        self.app=App.__new__(App)
        a=self.app;a.settings=Settings();a.mode=Variable("本測定");a.folder=Variable(str(self.folder))
        a.main_model=Variable("自動");a.normal_assignment=Variable("calib");a.mirror_assignment=Variable("calib2")
        a.external={};a.calibrations={};a.generation=0;a.status=Variable("")
        a.refresh_models=lambda:None;a.draw_signal=lambda:None;a.draw_pairs=lambda:None
        a.config_path=Path(self.temp.name)/"settings.json"
        for name in ("calib","calib2"):
            points,warnings=collect_points(self.folder/name,a.settings)
            a.calibrations[name]=build_calibration(name,points,a.settings,warnings)

    def tearDown(self):self.temp.cleanup()

    def test_new_defaults_and_legacy_alias_priority(self):
        self.assertEqual(self.app.settings.normal_calibration_group,"calib")
        self.assertEqual(self.app.settings.mirror_calibration_group,"calib2")
        self.assertEqual(resolve_calibration_group({"calib_force":0},"calib"),"calib_force")
        self.assertEqual(resolve_calibration_group({"calib_force2":0},"calib2"),"calib_force2")
        self.assertEqual(resolve_calibration_group({"calib":0,"calib_force":0},"calib"),"calib")
        self.assertIsNone(resolve_calibration_group({"calib":0},"unknown"))

    def test_position_assignment_all_repeats_and_manual_swap(self):
        a=self.app
        for stem,expected in (("force","calib"),("force_CP12","calib"),("force2","calib2"),("force2_CP12","calib2")):
            fit,name=a.active_fit(self.folder/"force"/(stem+".CSV"))
            self.assertEqual(name,expected);self.assertIs(fit,a.calibrations[expected].active)
        a.normal_assignment.set("calib2");a.mirror_assignment.set("calib");a.assignment_changed()
        for stem,expected in (("force_CP2","calib2"),("force2_CP2","calib")):
            self.assertEqual(a.active_fit(self.folder/"force"/(stem+".CSV"))[1],expected)
        restored=Settings(**json.loads(a.config_path.read_text()))
        self.assertEqual((restored.normal_calibration_group,restored.mirror_calibration_group),("calib2","calib"))

    def test_swap_button_round_trip_and_default_button(self):
        a=self.app
        a.swap_assignments()
        self.assertEqual((a.normal_assignment.get(),a.mirror_assignment.get()),("calib2","calib"))
        self.assertIs(a.active_fit(self.folder/"force"/"force.CSV")[0],a.calibrations["calib2"].active)
        a.swap_assignments()
        self.assertEqual((a.settings.normal_calibration_group,a.settings.mirror_calibration_group),("calib","calib2"))
        a.swap_assignments();a.default_assignments()
        self.assertEqual((a.normal_assignment.get(),a.mirror_assignment.get()),("calib","calib2"))

    def test_external_calibration_pair_is_saved_swapped_and_restored(self):
        a=self.app
        for role,name in (("normal","calib"),("mirror","calib2")):
            path=Path(self.temp.name)/(role+".json")
            write_json(path,dict(force_location="gauge",force_unit="N",matrix=a.calibrations[name].active.matrix,voltage_columns=[6,7]))
            label="外部: "+str(path.resolve());a.external[label]=load_fit(path)
            getattr(a,role+"_assignment").set(label)
        a.assignment_changed();a.swap_assignments()
        self.assertTrue(a.settings.normal_calibration_file.endswith("mirror.json"))
        self.assertTrue(a.settings.mirror_calibration_file.endswith("normal.json"))
        saved=Settings(**json.loads(a.config_path.read_text()))
        a.settings=saved;a.external={};a.normal_assignment.set("既定");a.mirror_assignment.set("既定")
        a.restore_assignments()
        fit,_=a.active_fit(self.folder/"force"/"force.CSV")
        np.testing.assert_allclose(fit.matrix,a.calibrations["calib2"].active.matrix)


if __name__=="__main__":unittest.main()
