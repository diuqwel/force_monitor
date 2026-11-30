"""DSP, raw/LPF comparisons, file exports and local graph selections."""
from dataclasses import replace
from pathlib import Path
import csv
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.signal import sosfreqz
from app import PlotPane
from core import (DataError, Fit, Settings, analysis_voltage, build_calibration,
                  export_series, lowpass_design)
from phase import build_pair, direction_average, export_direction, export_pair
from viewer import graph_catalog, graph_category
from test_core import exact_points
from test_phase_viewer import synthetic, FIT
from test_viewer_interaction import Combo, Variable, make_viewer


class LowpassTests(unittest.TestCase):
    def setUp(self):
        self.s=replace(Settings(),lowpass_enabled=True,lowpass_cutoff_hz=1.)
        self.series=synthetic("force.CSV",25)
        t=np.arange(len(self.series.values))/100
        self.series.values+=.2*np.sin(2*np.pi*10*t)[:,None]

    def test_requested_cutoff_is_combined_minus_three_db(self):
        for order in (1,4,8,12):
            for cutoff in (.25,1.,40.):
                sos,design,padlen=lowpass_design(100,cutoff,order)
                _,h=sosfreqz(sos,worN=[cutoff],fs=100)
                self.assertAlmostEqual(abs(h[0])**2,1/np.sqrt(2),places=9)
                self.assertGreater(design,cutoff)
                self.assertGreater(padlen,0)

    def test_constant_preserved_and_original_arrays_untouched(self):
        self.series.values[:]=[.123,-.456]
        before=self.series.values.copy();trigger=self.series.trigger.copy()
        values,metadata=analysis_voltage(self.series,self.s)
        np.testing.assert_allclose(values,before,atol=1e-12)
        np.testing.assert_array_equal(self.series.values,before)
        np.testing.assert_array_equal(self.series.trigger,trigger)
        self.assertTrue(metadata["zero_phase"])
        self.assertFalse(metadata["trigger_filtered"])
        raw,_=analysis_voltage(self.series,replace(self.s,lowpass_enabled=False))
        self.assertIs(raw,self.series.values)

    def test_passband_phase_and_stopband_suppression(self):
        n=12000;t=np.arange(n)/100
        self.series.values=np.column_stack([np.cos(2*np.pi*.25*t)+.4*np.sin(2*np.pi*10*t)]*2)
        y,_=analysis_voltage(self.series,self.s)
        x=t[500:-500]
        design=np.column_stack((np.cos(2*np.pi*.25*x),np.sin(2*np.pi*.25*x),np.cos(2*np.pi*10*x),np.sin(2*np.pi*10*x),np.ones(len(x))))
        coefficients=np.linalg.lstsq(design,y[500:-500,0],rcond=None)[0]
        self.assertGreater(coefficients[0],.999)
        self.assertLess(abs(coefficients[1]),1e-6)
        self.assertLess(np.linalg.norm(coefficients[2:4]),1e-6)

    def test_invalid_nyquist_short_series_and_per_file_rate(self):
        for cutoff in (0.,50.,60.):
            with self.assertRaises(DataError):analysis_voltage(self.series,replace(self.s,lowpass_cutoff_hz=cutoff))
        short=replace(self.series,values=self.series.values[:5])
        with self.assertRaises(DataError):analysis_voltage(short,self.s)
        slow=replace(self.series,logger_metadata={"sample_rate_hz":10.})
        with self.assertRaises(DataError):analysis_voltage(slow,replace(self.s,lowpass_cutoff_hz=6.))
        _,info=analysis_voltage(slow,self.s)
        self.assertEqual(info["sample_rate_hz"],10.)

    def test_missing_scipy_is_an_explicit_error(self):
        with patch.dict("sys.modules",{"scipy.signal":None}):
            with self.assertRaisesRegex(DataError,"SciPy"):analysis_voltage(self.series,self.s)

    def test_filter_full_record_before_roi_preserves_trigger_origin(self):
        s=replace(self.s,phase_start_s=2.15,phase_end_s=11.37)
        fit=Fit("matrix",np.array([[2.,.5,.3],[-1.,4.,-.2]]),1.,{})
        raw=direction_average(self.series,fit,replace(s,lowpass_enabled=False))
        filtered=direction_average(self.series,fit,s)
        np.testing.assert_array_equal(filtered.edges,raw.edges)
        np.testing.assert_array_equal(filtered.count,raw.count)
        voltage,_=analysis_voltage(self.series,s)
        bins=(np.arange(215,1137)-25+100)%400
        expected=np.column_stack([np.bincount(bins,weights=voltage[215:1137,c],minlength=400) for c in range(2)])/filtered.count[:,None]
        np.testing.assert_allclose(filtered.mean_voltage,expected,atol=1e-14)
        np.testing.assert_allclose(filtered.mean,fit.predict(expected)*s.force_ratio,atol=1e-14)

    def test_lowpass_does_not_refit_calibration(self):
        points=exact_points()
        raw=build_calibration("calib",points,replace(self.s,lowpass_enabled=False))
        filtered=build_calibration("calib",points,self.s)
        np.testing.assert_array_equal(raw.active.matrix,filtered.active.matrix)

    def test_graphs_compare_before_and_after_calibration_and_phase(self):
        fit=Fit("matrix",np.array([[2.,.5,.3],[-1.,4.,-.2]]),1.,{})
        graphs,_=graph_catalog(self.series,fit,self.s,variant="compare")
        voltage,_=analysis_voltage(self.series,self.s)
        np.testing.assert_allclose(graphs["vd_time"].curves[0][1],self.series.values[:,0])
        np.testing.assert_allclose(graphs["vd_time"].curves[1][1],voltage[:,0])
        np.testing.assert_allclose(graphs["lift_time"].curves[1][1],fit.predict(voltage)[:,1]*self.s.force_ratio)
        for key in ("vd_fft","lift_fft","selected_vd_phase","selected_lift_phase"):
            self.assertEqual(len(graphs[key].curves),2)
        self.assertEqual(len(graphs["trigger_time"].curves),1)
        self.assertEqual(len({g.label for g in graphs.values()}),len(graphs))
        self.assertTrue(all(len(g.label)<=16 for g in graphs.values()))

    def test_pair_graphs_recompute_both_positions_for_selected_variant(self):
        mirror=synthetic("force2.CSV",77,.4)
        raw_pair=build_pair(self.series,FIT,mirror,FIT,replace(self.s,lowpass_enabled=False))
        filtered=build_pair(self.series,FIT,mirror,FIT,self.s)
        graphs,_=graph_catalog(self.series,FIT,self.s,pair=raw_pair,variant="compare")
        np.testing.assert_allclose(graphs["corrected_drag"].curves[1][1][:-1],filtered.corrected[:,0])
        np.testing.assert_allclose(graphs["corrected_drag"].curves[0][1][:-1],raw_pair.corrected[:,0])

    def test_voltage_phase_available_without_force_calibration(self):
        graphs,_=graph_catalog(self.series,None,self.s,variant="compare")
        self.assertEqual(len(graphs["selected_vd_phase"].curves),2)
        self.assertFalse(graphs["selected_drag_phase"].curves)

    def test_invalid_filter_is_never_silently_labelled_as_filtered(self):
        s=replace(self.s,lowpass_cutoff_hz=70.)
        graphs,note=graph_catalog(self.series,FIT,s)
        self.assertFalse(graphs["vd_time"].curves)
        self.assertIn("LPFを計算できません",note)
        graphs,note=graph_catalog(self.series,FIT,s,variant="compare")
        self.assertEqual(len(graphs["vd_time"].curves),1)
        self.assertIn("raw",graphs["vd_time"].curves[0][2])
        self.assertIn("LPFを計算できません",graphs["vd_time"].note)

    def test_csv_fft_phase_and_metadata_include_raw_and_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            export_series(self.series,FIT,root,self.s)
            with (root/"timeseries.csv").open(encoding="utf-8-sig") as file:
                rows=list(csv.DictReader(file))
            self.assertIn("VD_LPF_V",rows[0]);self.assertIn("Drag_LPF_model_N",rows[0])
            np.testing.assert_allclose([float(r["VD_V"]) for r in rows],self.series.values[:,0])
            filtered,_=analysis_voltage(self.series,self.s)
            np.testing.assert_allclose([float(r["VD_LPF_V"]) for r in rows],filtered[:,0])
            with (root/"fft.csv").open(encoding="utf-8-sig") as file:header=next(csv.reader(file))
            self.assertIn("VD_LPF_V_Amplitude",header);self.assertIn("VD_V_Amplitude",header)
            meta=json.loads((root/"metadata.json").read_text())
            self.assertTrue(meta["lowpass"]["enabled"]);self.assertEqual(meta["lowpass"]["cutoff_hz"],1.)
            self.assertTrue(export_direction(self.series,FIT,self.s,root))
            with (root/"phase_average.csv").open(encoding="utf-8-sig") as file:
                phase=list(csv.DictReader(file))
            self.assertEqual(len(phase),400);self.assertIn("LPF_VD_V",phase[0]);self.assertIn("Raw_Lift_N",phase[0])
            pair=build_pair(self.series,FIT,synthetic("force2.CSV",77),FIT,self.s)
            export_pair(pair,root)
            with (root/"phase_correction.csv").open(encoding="utf-8-sig") as file:header=next(csv.reader(file))
            self.assertIn("Raw_Corrected_Drag_N",header)
            self.assertIn("Normal_Mean_VD_V",header)


class GraphSelectionTests(unittest.TestCase):
    def pane(self,name,app):
        pane=PlotPane.__new__(PlotPane)
        pane.app=app;pane.names=["抗力の適合","揚力の適合","抗力残差","揚力残差"]
        pane.group=Variable(name);pane.group_combo=Combo();pane.focus=Variable("揚力残差");pane.focus_combo=Combo()
        pane.figure=Figure();pane.canvas=FigureCanvasAgg(pane.figure)
        def render(cal,fig):
            fig.clear()
            for ax in fig.subplots(2,2).ravel():ax.plot([0,1],[0,cal])
        pane.renderer=render
        return pane

    def test_calibration_tabs_have_independent_sources_and_semantic_focus(self):
        app=SimpleNamespace(calibrations={"calib":1,"calib2":2})
        a=self.pane("calib",app);b=self.pane("calib2",app)
        a.refresh();b.refresh()
        self.assertEqual(a.focus.get(),"揚力残差")
        self.assertEqual([ax.get_visible() for ax in a.figure.axes],[False,False,False,True])
        self.assertEqual(a.figure.axes[-1].lines[0].get_ydata()[-1],1)
        self.assertEqual(b.figure.axes[-1].lines[0].get_ydata()[-1],2)
        a.group.set("calib2");a.refresh()
        self.assertEqual(b.group.get(),"calib2")
        b.group.set("calib");b.refresh();a.refresh()
        self.assertEqual(a.group.get(),"calib2")
        self.assertEqual(b.group.get(),"calib")

    def test_single_panel_category_can_select_voltage_phase_graph(self):
        viewer=make_viewer()
        viewer.categories=[Variable("時系列") for _ in range(4)]
        viewer.categories[0].set("位相平均")
        viewer.category_changed(0)
        self.assertEqual(len(viewer.axes),1)
        self.assertEqual(graph_category(viewer.keys[0],viewer.graphs[viewer.keys[0]]),"位相平均")
        viewer.choices[0].set(viewer.graphs["selected_vd_phase"].label);viewer.render()
        self.assertEqual(viewer.keys,["selected_vd_phase"])

    def test_lowpass_ui_applies_without_recalibrating_or_reloading(self):
        viewer=make_viewer()
        a=viewer.app;a.generation=0;a.saved_keys={"old"};a.save_settings=lambda:None
        a.draw_signal=lambda:viewer.update(viewer.series,FIT,a.settings,False)
        viewer.processing=Variable("比較");viewer.cutoff=Variable("1.0");viewer.order=Variable("4")
        viewer.apply_processing()
        self.assertTrue(a.settings.lowpass_enabled)
        self.assertEqual(viewer.variant,"compare")
        self.assertEqual(len(viewer.graphs["drag_time"].curves),2)
        viewer.processing.set("元データ");viewer.apply_processing()
        self.assertFalse(a.settings.lowpass_enabled)
        self.assertEqual(len(viewer.graphs["drag_time"].curves),1)


if __name__=="__main__":unittest.main()
