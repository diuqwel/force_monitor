"""Alignment mode, force/coefficient results, and outside-legend geometry."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from app import PlotPane
from core import Settings, build_calibration
from phase import build_pair
from plots import comparison_figure, linear_figure, reference_figure, signal_figure, surface_figure
from viewer import correction_figures, graph_catalog
from test_core import exact_points
from test_phase_viewer import FIT, synthetic
from test_viewer_interaction import Combo, Variable, make_viewer


def paired_viewer(lowpass=False):
    v=make_viewer()
    v.phase_mode=Variable("単独測定")
    v.categories=[Variable("時系列") for _ in range(4)]
    v.app.settings=replace(Settings(),lowpass_enabled=lowpass,lowpass_cutoff_hz=1.)
    pair=build_pair(v.series,FIT,synthetic("force2.CSV",77,.4),FIT,v.app.settings)
    v.update(v.series,FIT,v.app.settings,False,pair)
    return v,pair


class AlignmentDisplayTests(unittest.TestCase):
    def test_corrected_force_and_coefficient_trajectory_match_same_phase_average(self):
        v,pair=paired_viewer()
        for c,key in enumerate(("corrected_drag","corrected_lift")):
            np.testing.assert_allclose(v.graphs[key].curves[0][1][:-1],pair.corrected[:,c])
        graph=v.graphs["corrected_cdcl_phase"]
        np.testing.assert_allclose(graph.curves[0][0][:-1],pair.corrected[:,0]/v.settings.coefficient_denominator)
        np.testing.assert_allclose(graph.curves[0][1][:-1],pair.corrected[:,1]/v.settings.coefficient_denominator)
        self.assertEqual(graph.curves[0][0][0],graph.curves[0][0][-1])
        self.assertEqual(graph.kind,"trajectory")

    def test_comparison_includes_sign_adjustment_and_coefficient_phase(self):
        v,pair=paired_viewer()
        s=replace(v.settings,mirror_lift_sign=-1)
        pair=build_pair(pair.normal.series,FIT,pair.mirror.series,FIT,s)
        graphs,_=graph_catalog(pair.normal.series,FIT,s,pair=pair)
        self.assertEqual(len(graphs["compare_cdcl_phase"].curves),4)
        for c,key in enumerate(("compare_cd_phase","compare_cl_phase")):
            np.testing.assert_allclose(graphs[key].curves[-1][1][:-1],pair.corrected[:,c]/s.coefficient_denominator)
        np.testing.assert_allclose(graphs["compare_lift_phase"].curves[-1][1][:-1],pair.corrected[:,1])

    def test_single_panel_mode_switch_and_trajectory_selection(self):
        v,pair=paired_viewer()
        v.phase_mode.set("アライメント後");v.change_phase_mode()
        self.assertEqual(v.keys,["corrected_drag"])
        self.assertEqual(v.categories[0].get(),"位相平均")
        v.categories[0].set("係数軌跡");v.category_changed(0)
        self.assertEqual(v.keys,["corrected_cdcl_phase"])
        v.phase_mode.set("前後比較");v.change_phase_mode()
        self.assertEqual(v.keys,["compare_cdcl_phase"])
        self.assertEqual(len(v.axes[0].lines),3)
        v.phase_mode.set("単独測定");v.change_phase_mode()
        self.assertEqual(v.keys,["selected_cdcl_phase"])
        self.assertEqual(len(v.axes[0].lines),1)

    def test_multiple_panels_preserve_quantities_when_switching_modes(self):
        v,pair=paired_viewer()
        v.layout.set("4枚")
        for i,key in enumerate(("selected_drag_phase","selected_lift_phase","selected_cdcl_phase","selected_cl_phase")):
            v.choices[i].set(v.graphs[key].label)
        v.phase_mode.set("アライメント後");v.change_phase_mode()
        self.assertEqual(v.keys,["corrected_drag","corrected_lift","corrected_cdcl_phase","corrected_cl_phase"])
        v.update(v.series,FIT,v.settings,False,pair)
        self.assertEqual(v.keys,["corrected_drag","corrected_lift","corrected_cdcl_phase","corrected_cl_phase"])

    def test_lpf_and_alignment_are_independent_and_use_both_filtered_records(self):
        v,pair=paired_viewer(True)
        v.processing=Variable("比較");v.cutoff=Variable("1");v.order=Variable("4")
        v.phase_mode.set("アライメント後");v.change_phase_mode()
        v.update(v.series,FIT,v.settings,False,pair)
        self.assertEqual(v.variant,"compare")
        graph=v.graphs["corrected_drag"]
        self.assertEqual(len(graph.curves),2)
        np.testing.assert_allclose(graph.curves[1][1][:-1],pair.corrected[:,0])
        raw=build_pair(pair.normal.series,FIT,pair.mirror.series,FIT,replace(v.settings,lowpass_enabled=False))
        np.testing.assert_allclose(graph.curves[0][1][:-1],raw.corrected[:,0])

    def test_missing_pair_keeps_processed_view_empty_with_reason(self):
        v=make_viewer();v.phase_mode=Variable("アライメント後")
        v.categories=[Variable("時系列") for _ in range(4)]
        v.change_phase_mode()
        self.assertEqual(v.keys,["corrected_drag"])
        self.assertFalse(v.graphs[v.keys[0]].curves)
        self.assertIn("同じCP番号",v.info.get())

    def test_selected_mode_is_applied_when_data_first_arrive(self):
        v,pair=paired_viewer()
        for choice in v.choices:choice.set("")
        v.phase_mode.set("アライメント後")
        v.update(v.series,FIT,v.settings,False,pair)
        self.assertEqual(v.keys,["corrected_drag"])

    def test_catalog_choice_selects_corresponding_mode_and_exports_metadata(self):
        v,pair=paired_viewer()
        v.select_graph("corrected_cdcl_phase")
        self.assertEqual(v.phase_mode.get(),"アライメント後")
        self.assertEqual(v.keys,["corrected_cdcl_phase"])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"alignment.png"
            with patch("viewer.filedialog.asksaveasfilename",return_value=str(path)):v.save_view()
            metadata=json.loads(path.with_suffix(".view.json").read_text())
            self.assertEqual(metadata["phase_display_mode"],"アライメント後")
            self.assertEqual(metadata["legend_placement"],"outside right of each plot")
            self.assertEqual(metadata["pair"]["normal"]["first_rising_index"],25)
            self.assertTrue(path.is_file())

    def test_model_force_required_for_coefficients_without_fallback(self):
        v,pair=paired_viewer()
        s=replace(v.settings,measurement_location="gauge")
        pair=build_pair(pair.normal.series,FIT,pair.mirror.series,FIT,s)
        graphs,_=graph_catalog(pair.normal.series,FIT,s,pair=pair)
        self.assertFalse(graphs["corrected_cdcl_phase"].curves)
        self.assertIn("model",graphs["corrected_cdcl_phase"].note)
        self.assertTrue(graphs["corrected_lift"].curves)


class LegendGeometryTests(unittest.TestCase):
    def assert_outside_and_visible(self,fig):
        canvas=FigureCanvasAgg(fig);canvas.draw();renderer=canvas.get_renderer()
        axes=[ax for ax in fig.axes if ax.get_visible()]
        for ax in axes:
            legend=ax.get_legend()
            if legend is None:continue
            box=legend.get_window_extent(renderer)
            self.assertGreaterEqual(box.x0,ax.bbox.x1)
            self.assertLessEqual(box.x1,fig.bbox.x1+1)
            self.assertGreaterEqual(box.y0,fig.bbox.y0-1)
            for other in axes:
                if other is not ax:self.assertFalse(box.overlaps(other.bbox))

    def test_live_single_two_four_panel_legends_are_outside_each_plot(self):
        v,pair=paired_viewer(True)
        v.processing=Variable("比較");v.cutoff=Variable("1");v.order=Variable("4")
        v.update(v.series,FIT,v.settings,False,pair)
        for layout in ("1枚","2枚","4枚"):
            v.layout.set(layout);v.render()
            self.assert_outside_and_visible(v.figure)
        v.select_graph("compare_cdcl_phase")
        self.assert_outside_and_visible(v.figure)

    def test_calibration_plots_and_focused_residual_keep_legends_outside(self):
        cal=build_calibration("calib",exact_points(),Settings())
        for function in (surface_figure,comparison_figure,linear_figure):
            fig=function(cal)
            self.assert_outside_and_visible(fig)
            pane=PlotPane.__new__(PlotPane)
            pane.names=[str(i) for i in range(len(fig.axes))];pane.figure=fig;pane.canvas=FigureCanvasAgg(fig)
            pane.focus=Variable(pane.names[-1]);pane.focus_combo=Combo()
            pane.redraw()
            self.assert_outside_and_visible(fig)
        self.assert_outside_and_visible(reference_figure(cal.points[0]))

    def test_summary_and_alignment_exports_keep_legends_outside(self):
        v,pair=paired_viewer(True)
        self.assert_outside_and_visible(signal_figure(v.series,FIT,v.settings))
        seen=[]
        for key,fig in correction_figures(pair):
            seen.append(key)
            self.assert_outside_and_visible(fig)
            fig.clear()
        self.assertIn("corrected_cdcl_phase",seen)
        self.assertIn("corrected_lift",seen)


if __name__=="__main__":unittest.main()
