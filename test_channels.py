from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from app import App
from core import (DataError, Settings, detect_channel_layout, export_series, fit_points,
                  input_label, load_fit, read_series, write_json)
from demo import voltage_csv
from test_core import exact_points, K


class Variable:
    def __init__(self,value):self.value=value
    def get(self):return self.value
    def set(self,value):self.value=value


class ChannelTests(unittest.TestCase):
    def test_header_map_and_swapped_reader(self):
        self.assertEqual(detect_channel_layout(["CH1,signal,DC,10V", "XY1,On,CH1,CH2", "XY2,On,CH1,CH3", "No,Time,CH3,CH1,CH2"]),{3:3,1:4,2:5})
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"force.csv"
            voltage_csv(path,np.array([[.2,.8],[.3,.9]]))
            series=read_series(path,replace(Settings(),drag_column=7,lift_column=6))
            np.testing.assert_allclose(series.values,[[.8,.2],[.9,.3]])
            self.assertEqual(input_label(series,"drag",True),"CH3")
            self.assertEqual(input_label(series,"lift",True),"CH2")
            self.assertEqual(series.logger_metadata["channel_layout"][8],12)

    def test_calibration_refit_after_swap_preserves_physical_force(self):
        points=exact_points()
        for p in points:
            p.voltage=p.voltage[::-1].copy()
            p.strain.logger_metadata["input_roles"]={"drag":{"column":7},"lift":{"column":6}}
        fit=fit_points(points,"matrix")
        np.testing.assert_allclose(fit.matrix,K[:,[1,0,2]],atol=1e-14)
        np.testing.assert_allclose(fit.predict(np.array([p.voltage for p in points])),np.array([p.applied for p in points]),atol=1e-14)
        self.assertEqual(fit.voltage_columns,(7,6))

    def test_old_json_input_columns_are_not_applied(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_json(root/"old.json",dict(force_location="gauge",force_unit="N",matrix=K,settings=dict(drag_column=6,lift_column=7)))
            fit=load_fit(root/"old.json")
            app=App.__new__(App)
            app.settings=replace(Settings(),drag_column=7,lift_column=6)
            app.mode=Variable("本測定");app.main_model=Variable("old");app.external={"old":fit};app.calibrations={}
            self.assertIsNone(app.active_fit(root/"force.CSV")[0])
            voltage_csv(root/"force.CSV",np.ones((100,2)))
            with self.assertRaises(DataError):
                export_series(read_series(root/"force.CSV",app.settings),fit,root/"out",app.settings)

    def test_setting_change_clears_old_calibrations_and_reloads(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"calib_force"/"Drag").mkdir(parents=True)
            (root/"calib_force"/"Lift").mkdir(parents=True)
            (root/"force").mkdir()
            app=App.__new__(App)
            app.settings=Settings();app.calibrations={"old":object()};app.external={"old":object()}
            app.folder=Variable(str(root/"force"));app.mode=Variable("本測定");app.method=Variable("行列校正");app.status=Variable("")
            calls=[]
            app.refresh_models=lambda:calls.append("refresh")
            app.reset=lambda:calls.append("reset")
            app.reload=lambda:calls.append("reload")
            app.apply_settings(replace(app.settings,drag_column=7,lift_column=6))
            self.assertFalse(app.calibrations);self.assertFalse(app.external)
            self.assertEqual(app.mode.get(),"校正測定")
            self.assertEqual(Path(app.folder.get()),root)
            self.assertEqual(calls,["refresh","reset","reload"])


if __name__=="__main__":unittest.main()
