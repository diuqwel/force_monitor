"""Exercise real Matplotlib mouse events using Agg, without a desktop server."""
from pathlib import Path
from inspect import signature
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json
import numpy as np
from matplotlib.backend_bases import MouseButton, MouseEvent, NavigationToolbar2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from viewer import SignalViewer
from test_phase_viewer import synthetic, FIT
from core import Settings


class Variable:
    def __init__(self,value=""):self.value=value
    def get(self):return self.value
    def set(self,value):self.value=value


class Combo:
    def configure(self,**kwargs):pass
    def grid(self,**kwargs):pass
    def grid_remove(self):pass


def make_viewer():
    v=SignalViewer.__new__(SignalViewer)
    v.app=SimpleNamespace(settings=Settings(),psd=Variable(False),draw_signal=lambda:None)
    v.layout=Variable("1枚");v.mode=Variable("拡大ドラッグ")
    v.choices=[Variable() for _ in range(4)];v.combos=[Combo() for _ in range(4)]
    v.figure=Figure(figsize=(9,6));v.canvas=FigureCanvasAgg(v.figure)
    v.toolbar=NavigationToolbar2(v.canvas)
    v.info=Variable();v.limits=[Variable() for _ in range(4)];v.start=Variable("0");v.end=Variable("0")
    v.axes=[];v.keys=[];v.source=None;v.graphs={};v.spans=[];v.pair=None;v.active=0;v.clear_next=True;v.selection=None
    v.update(synthetic("force.CSV",25),FIT,v.app.settings,False)
    return v


def drag(viewer,start,end):
    ax=viewer.axes[viewer.active]
    x1,y1=ax.transData.transform(start);x2,y2=ax.transData.transform(end)
    for name,x,y in (("button_press_event",x1,y1),("motion_notify_event",x2,y2),("button_release_event",x2,y2)):
        held={"buttons":{MouseButton.LEFT}} if name=="motion_notify_event" and "buttons" in signature(MouseEvent).parameters else {}
        event=MouseEvent(name,viewer.canvas,x,y,button=1,**held)
        viewer.canvas.callbacks.process(name,event)


class InteractionTests(unittest.TestCase):
    def test_unzoomed_view_expands_as_data_arrive(self):
        v=make_viewer()
        previous=v.axes[0].get_xlim()[1]
        data=synthetic("force.CSV",25)
        data.values=np.tile(data.values,(2,1));data.trigger=np.tile(data.trigger,2)
        v.update(data,FIT,v.app.settings,False)
        self.assertGreater(v.axes[0].get_xlim()[1],previous*1.5)

    def test_real_rectangle_zoom_and_live_update_retains_view(self):
        v=make_viewer();ax=v.axes[0]
        original=ax.get_xlim()
        drag(v,(3,-.03),(7,.07))
        selected=ax.get_xlim()
        self.assertLess(selected[1]-selected[0],original[1]-original[0])
        v.update(v.series,FIT,v.app.settings,False)
        self.assertEqual(tuple(v.axes[0].get_xlim()),tuple(selected))

    def test_layout_limits_four_second_navigation_and_export(self):
        v=make_viewer()
        v.layout.set("4枚");v.render()
        self.assertEqual(len(v.axes),4)
        v.active=0;v.window(0)
        self.assertEqual(tuple(v.axes[0].get_xlim()),(0.,4.))
        v.window(1)
        self.assertEqual(tuple(v.axes[0].get_xlim()),(4.,8.))
        v.layout.set("2枚");v.render();self.assertEqual(len(v.axes),2)
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/"selected.png"
            with patch("viewer.filedialog.asksaveasfilename",return_value=str(target)):v.save_view()
            self.assertTrue(target.is_file())
            meta=json.loads(target.with_suffix(".view.json").read_text())
            self.assertEqual(len(meta["graphs"]),2)
            self.assertEqual(meta["limits"][0]["x"],[4.,8.])

    def test_real_drag_selection_only_applies_when_requested(self):
        v=make_viewer()
        v.mode.set("解析区間選択");v.set_mode()
        drag(v,(4,-.03),(12,.03))
        self.assertAlmostEqual(float(v.start.get()),4,places=1)
        self.assertAlmostEqual(float(v.end.get()),12,places=1)
        self.assertEqual(v.app.settings.phase_start_s,0)
        v.apply_roi("phase")
        self.assertAlmostEqual(v.app.settings.phase_start_s,4,places=1)
        self.assertAlmostEqual(v.app.settings.phase_end_s,12,places=1)
        self.assertEqual(v.app.settings.fft_start_s,0)


if __name__=="__main__":unittest.main()
