"""GUI integration check. Linux headless: xvfb-run -a python smoke_gui.py"""
import os
from pathlib import Path
import tempfile
import time
import tkinter as tk
import numpy as np

from app import App
from demo import generate_demo, voltage_csv, force_csv


def wait(root, predicate, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return
        time.sleep(0.025)
    raise AssertionError("GUI condition timed out")


with tempfile.TemporaryDirectory() as temp:
    folder = generate_demo(Path(temp) / "data")
    root = tk.Tk()
    app = App(root, folder)
    app.settings.settle_seconds = 0.05
    app.settings.poll_seconds = 0.25
    app.start()
    wait(root, lambda: len(app.calibrations) == 2 and all(c.active for c in app.calibrations.values()) and len(app.stable_before) == 56 and app.future is None)
    assert len(app.series) == 28, len(app.series)
    app.comparison_pane.group.set("calib_force2")
    app.surface_pane.group.set("calib_force")
    app.comparison_pane.focus.set("揚力残差")
    app.draw()
    assert app.comparison_pane.group.get() == "calib_force2"
    assert app.surface_pane.group.get() == "calib_force"
    assert app.comparison_pane.focus.get() == "揚力残差"
    app.method.set("1次元校正")
    app.change_method()
    assert all(c.selected == "linear" for c in app.calibrations.values())
    app.method.set("行列校正")
    app.change_method()
    wait(root, lambda: app.future is None and not app.dirty)
    # A new strain CSV alone is shown as a preview while its reference pair is pending.
    new_voltage = folder / "calib_force" / "Drag" / "9999.CSV"
    voltage_csv(new_voltage, np.tile([0.2, 0.1], (100, 1)))
    wait(root, lambda: len(app.series) == 29 and any("9999" in m and "CSV待ち" in m for m in app.calibrations["calib_force"].messages))
    force_csv(new_voltage.with_name("9999F.csv"), np.full(100, 0.295))
    wait(root, lambda: len(app.calibrations["calib_force"].points) == 15 and app.future is None)
    new_voltage.unlink()
    new_voltage.with_name("9999F.csv").unlink()
    wait(root, lambda: len(app.calibrations["calib_force"].points) == 14 and app.future is None)
    # Main measurement mode retains explicit calibration names and applies correct orientations.
    app.mode.set("本測定")
    app.reset()
    wait(root, lambda: len(app.series) == 4 and app.future is None and all(s == "安定" for s in app.states.values()))
    app.main_model.set("自動（force/force2名で対応）")
    for path in app.series:
        fit, name = app.active_fit(path)
        assert fit is not None
        assert name == ("calib_force2" if path.stem.startswith("force2") else "calib_force")
    app.stop()
    app.signal_pane.processing.set("比較")
    app.signal_pane.cutoff.set("1")
    app.signal_pane.apply_processing()
    assert len(app.signal_pane.graphs["vd_time"].curves)==2
    app.signal_pane.phase_mode.set("アライメント後")
    app.signal_pane.change_phase_mode()
    assert app.signal_pane.keys[0].startswith("corrected_")
    app.signal_pane.select_graph("corrected_cdcl_phase")
    assert app.signal_pane.keys[0]=="corrected_cdcl_phase"
    app.output.set(str(Path(temp) / "export"))
    app.save(False)
    wait(root, lambda: app.save_future is None)
    assert list((Path(temp) / "export").rglob("fft.csv"))
    assert list((Path(temp) / "export").rglob("timeseries_fft.png"))
    assert list((Path(temp) / "export").rglob("lowpass_vd_time.png"))
    assert list((Path(temp) / "export").rglob("phase_average.csv"))
    assert list((Path(temp) / "export").rglob("corrected_cdcl_phase.png"))
    # Test one-shot reload settles without a continuously running watcher.
    app.reset()
    app.reload()
    wait(root, lambda: len(app.series) == 4 and all(s == "安定" for s in app.states.values()) and app.future is None)
    print("GUI integration passed: calibration, new pairs, deletion, 1D switch, mode, orientation, save, one-shot reload")
    app.close()
