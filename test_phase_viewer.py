from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from matplotlib.figure import Figure
from core import DataError, Fit, Series, Settings
from phase import build_pair, export_pair
from viewer import draw_graph, graph_catalog


def synthetic(name, edge, offset=0.0):
    n=2400
    index=np.arange(n)
    trigger=np.where(((index-edge)%400)<200,3.3,0.0)
    voltage=np.column_stack((np.cos(2*np.pi*(index-edge)/400)+offset,
                             np.sin(2*np.pi*(index-edge)/400)+offset))
    return Series(Path(name),voltage,"utf-8","synthetic",(0,0,0),trigger=trigger)


FIT=Fit("matrix",np.array([[1.,0,0],[0,1.,0]]),1.,{})


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.settings=replace(Settings(),measurement_location="gauge")
        self.normal=synthetic("force_CP2.CSV",25)
        self.mirror=synthetic("force2_CP2.CSV",77,.4)

    def test_phase_alignment_and_component_sign(self):
        pair=build_pair(self.normal,FIT,self.mirror,FIT,self.settings)
        # Distinct first rising edges must align the cycle rather than equal CSV rows.
        np.testing.assert_allclose(pair.mirror.mean-pair.normal.mean,.4,atol=1e-14)
        np.testing.assert_allclose(pair.corrected,pair.normal.mean+.2,atol=1e-14)
        np.testing.assert_array_equal(pair.normal.count,np.full(400,6))
        self.assertEqual(pair.normal.first_edge,25)
        self.assertEqual(pair.mirror.first_edge,77)
        flipped=build_pair(self.normal,FIT,self.mirror,FIT,replace(self.settings,mirror_lift_sign=-1))
        np.testing.assert_allclose(flipped.corrected[:,1],-.2,atol=1e-14)

    def test_selected_range_uses_every_sample_once(self):
        pair=build_pair(self.normal,FIT,self.mirror,FIT,replace(self.settings,phase_start_s=2.15,phase_end_s=11.37))
        self.assertEqual((pair.normal.start,pair.normal.end),(215,1137))
        self.assertEqual(pair.normal.count.sum(),922)
        expected=np.zeros((400,2));counts=np.zeros(400)
        for i in range(215,1137):
            b=(i-25+100)%400
            expected[b]+=self.normal.values[i];counts[b]+=1
        np.testing.assert_allclose(pair.normal.mean,expected/counts[:,None])

    def test_unmatched_repeat_missing_trigger_and_short_window_rejected(self):
        with self.assertRaises(DataError):
            build_pair(self.normal,FIT,synthetic("force2_CP3.CSV",77),FIT,self.settings)
        self.mirror.trigger[:]=0
        with self.assertRaises(DataError):
            build_pair(self.normal,FIT,self.mirror,FIT,self.settings)
        with self.assertRaises(DataError):
            build_pair(self.normal,FIT,synthetic("force2_CP2.CSV",77),FIT,replace(self.settings,phase_end_s=3))

    def test_non_integer_period_and_offset_rejected(self):
        for s in (replace(self.settings,phase_period_s=4.001),replace(self.settings,phase_offset_deg=.1)):
            with self.assertRaises(DataError):build_pair(self.normal,FIT,self.mirror,FIT,s)

    def test_export_and_individual_graphs(self):
        pair=build_pair(self.normal,FIT,self.mirror,FIT,self.settings)
        graphs,note=graph_catalog(self.normal,FIT,self.settings,False,pair)
        self.assertEqual(len(graphs["drag_time"].curves),1)
        self.assertEqual(len(graphs["compare_drag"].curves),3)
        self.assertEqual(len(graphs["aligned_lift"].curves),1)
        self.assertEqual(graphs["compare_drag"].kind,"phase")
        with tempfile.TemporaryDirectory() as tmp:
            export_pair(pair,tmp)
            self.assertTrue((Path(tmp)/"phase_correction.csv").is_file())
            self.assertTrue((Path(tmp)/"phase_correction_metadata.json").is_file())
            for keys in (("drag_time",),("vd_time","drag_fft"),("normal_drag","mirror_drag","corrected_drag","compare_lift")):
                fig=Figure(figsize=(9,6))
                axes=np.asarray(fig.subplots(len(keys),1),dtype=object).reshape(-1)
                for ax,key in zip(axes,keys):draw_graph(ax,graphs[key],self.settings)
                fig.savefig(Path(tmp)/(str(len(keys))+"_panels.png"))


if __name__=="__main__":unittest.main()
