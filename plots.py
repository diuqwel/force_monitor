"""Matplotlib views shared by GUI and headless exports (English figure labels)."""
from __future__ import annotations
import numpy as np
from matplotlib.figure import Figure

from core import DataError, analysis_voltage, series_settings, spectrum
from plot_style import layout_figure, outside_legend


def finish(fig, title):
    fig.suptitle(title, fontsize=11)
    layout_figure(fig)


def signal_figure(series, fit, settings, gauge=False, fig=None, psd=False):
    settings = series_settings(series, settings)
    fig = fig if fig is not None else Figure(figsize=(11, 7))
    fig.clear()
    axes = fig.subplots(2, 2)
    voltage, processing = analysis_voltage(series, settings)
    t = np.arange(len(series.values)) / settings.sample_rate_hz
    converted = None if fit is None else fit.predict(voltage) * (1.0 if gauge else settings.force_ratio)
    unit = "gauge" if gauge else settings.measurement_location
    # Drawing may be decimated; spectra and CSV always use every selected sample.
    step = max(1, len(t) // 20000)
    for c, name in enumerate((f"VD (CSV col {settings.drag_column})", f"VL (CSV col {settings.lift_column})")):
        axes[0, 0].plot(t[::step], voltage[::step, c], label=name, linewidth=0.8)
    axes[0, 0].set(xlabel="Time [s]", ylabel="Voltage [V]", title="Before calibration")
    try:
        raw_fft = spectrum(voltage, settings)
        for c, name in enumerate(("VD", "VL")):
            y = raw_fft.psd[:, c] if psd else raw_fft.amplitude[:, c]
            axes[0, 1].plot(raw_fft.frequency, y, label=name, linewidth=0.8)
        axes[0, 1].set(xlabel="Frequency [Hz]", ylabel="PSD [V^2/Hz]" if psd else "Peak amplitude [V]",
                       title=f"N={raw_fft.n}, df={raw_fft.df_hz:.5g} Hz; {settings.fft_window}")
        left = raw_fft.start_index / settings.sample_rate_hz
        right = (raw_fft.end_index - 1) / settings.sample_rate_hz
        axes[0, 0].axvspan(left, right, alpha=0.08, color="green")
        if converted is not None:
            force_fft = spectrum(converted, settings)
            for c, name in enumerate(("Drag", "Lift")):
                axes[1, 1].plot(force_fft.frequency, force_fft.psd[:, c] if psd else force_fft.amplitude[:, c], label=name, linewidth=0.8)
            axes[1, 1].set(xlabel="Frequency [Hz]", ylabel="PSD [N^2/Hz]" if psd else "Peak amplitude [N]",
                           title=f"After calibration ({unit}); mean {'removed' if settings.remove_mean else 'retained'}")
        for ax in axes[:, 1]:
            ax.set_xlim(0, settings.max_frequency_hz or settings.sample_rate_hz / 2)
    except DataError as error:
        for ax in axes[:, 1]:
            ax.text(0.5, 0.5, "FFT requires at least 4 samples in range", transform=ax.transAxes, ha="center")
    if converted is not None:
        for c, name in enumerate(("Drag", "Lift")):
            axes[1, 0].plot(t[::step], converted[::step, c], label=name, linewidth=0.8)
        axes[1, 0].set(xlabel="Time [s]", ylabel="Force [N]", title=f"After calibration ({unit}); {fit.method}")
    else:
        for ax in axes[1]:
            ax.text(0.5, 0.5, "Select a valid calibration to convert", transform=ax.transAxes, ha="center")
    for ax in axes.ravel():
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            outside_legend(ax)
    finish(fig, series.path.name + (f" | LPF {settings.lowpass_cutoff_hz:g} Hz, zero phase" if processing["enabled"] else " | raw"))
    return fig


def surface_figure(calibration, fig=None):
    fig = fig if fig is not None else Figure(figsize=(11, 6))
    fig.clear()
    if not calibration.points:
        fig.text(0.5, 0.5, "Waiting for calibration pairs", ha="center")
        return fig
    v = np.asarray([p.voltage for p in calibration.points])
    f = np.asarray([p.applied for p in calibration.points])
    fit = calibration.active
    lo, hi = v.min(axis=0), v.max(axis=0)
    padding = np.maximum((hi - lo) * 0.05, 1e-6)
    xx, yy = np.meshgrid(np.linspace(lo[0] - padding[0], hi[0] + padding[0], 14),
                         np.linspace(lo[1] - padding[1], hi[1] + padding[1], 14))
    for c, axis in enumerate(("Drag", "Lift")):
        ax = fig.add_subplot(1, 2, c + 1, projection="3d")
        if fit:
            z = fit.predict(np.column_stack((xx.ravel(), yy.ravel())))[:, c].reshape(xx.shape)
            ax.plot_surface(xx, yy, z, color="#51a7bc", alpha=0.3, linewidth=0)
            predicted = fit.predict(v)
            for i in range(len(v)):
                ax.plot([v[i, 0]] * 2, [v[i, 1]] * 2, [f[i, c], predicted[i, c]], color="#333333", linewidth=0.8)
        for loaded_axis, color, marker in (("Drag", "#2575ad", "o"), ("Lift", "#e69138", "^")):
            mask = np.array([p.axis == loaded_axis for p in calibration.points])
            ax.scatter(v[mask, 0], v[mask, 1], f[mask, c], color=color, marker=marker, s=28, label=loaded_axis + " loading")
        for i, p in enumerate(calibration.points):
            ax.text(v[i, 0], v[i, 1], f[i, c], p.prefix, fontsize=6)
        ax.set(xlabel="VD [V]", ylabel="VL [V]", zlabel=f"{axis} [N]", title=axis)
        outside_legend(ax, fontsize=7)
    finish(fig, f"Calibration planes: {calibration.name} | {calibration.selected or 'insufficient points'} | gauge force [N]")
    return fig


def comparison_figure(calibration, fig=None):
    fig = fig if fig is not None else Figure(figsize=(11, 7))
    fig.clear()
    axes = fig.subplots(2, 2)
    if not calibration.points:
        finish(fig, "Waiting for calibration pairs")
        return fig
    target = np.asarray([p.applied for p in calibration.points])
    v = np.asarray([p.voltage for p in calibration.points])
    x = np.arange(len(v))
    labels = [p.axis[0] + "/" + p.prefix for p in calibration.points]
    for c, axis in enumerate(("Drag", "Lift")):
        for method, fit in calibration.fits.items():
            predicted = fit.predict(v)[:, c]
            color = "#2575ad" if method == "matrix" else "#dc7a20"
            axes[0, c].scatter(target[:, c], predicted, s=23, alpha=0.8, color=color, label=method)
            axes[1, c].plot(x, predicted - target[:, c], ".-", color=color, linewidth=0.7, label=method)
        low, high = float(target[:, c].min()), float(target[:, c].max())
        axes[0, c].plot([low, high], [low, high], "k--", linewidth=0.8, label="ideal")
        axes[0, c].set(xlabel=f"Applied {axis} [N]", ylabel=f"Predicted {axis} [N]", title=axis)
        axes[1, c].axhline(0, color="black", linewidth=0.8)
        axes[1, c].set(xlabel="Calibration point", ylabel="Predicted - applied [N]", title=axis+" residual")
        if len(x) <= 50:
            axes[1, c].set_xticks(x)
            axes[1, c].set_xticklabels(labels, rotation=90, fontsize=6)
    for ax in axes.ravel():
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            outside_legend(ax)
    finish(fig, calibration.name+" | Fit and residuals (in-sample; unloaded component assumed 0 N)")
    return fig


def linear_figure(calibration, fig=None):
    fig = fig if fig is not None else Figure(figsize=(11, 5))
    fig.clear()
    axes = fig.subplots(1, 2)
    for c, axis in enumerate(("Drag", "Lift")):
        points = [p for p in calibration.points if p.axis == axis]
        if not points:
            continue
        x = np.array([p.voltage[c] for p in points])
        y = np.array([p.applied[c] for p in points])
        axes[c].errorbar(x, y, xerr=np.nan_to_num([p.voltage_std[c] for p in points]),
                        yerr=np.nan_to_num([p.force_std for p in points]), fmt="o", ms=4, capsize=2, label="mean +/- sample SD")
        for p, xx, yy in zip(points, x, y):
            axes[c].annotate(p.prefix, (xx, yy), fontsize=7)
        if "linear" in calibration.fits:
            fit = calibration.fits["linear"]
            xx = np.linspace(x.min(), x.max(), 100)
            axes[c].plot(xx, fit.matrix[c, c] * xx + fit.matrix[c, 2], label="1D fit", color="#dc7a20")
        axes[c].set(xlabel=("VD" if c == 0 else "VL") + " [V]", ylabel="Applied force [N]", title=axis + " loading only")
        axes[c].grid(alpha=0.25)
        outside_legend(axes[c])
    finish(fig, calibration.name+" | Independent linear calibration; error bars are spread, not confidence intervals")
    return fig


def reference_figure(point, fig=None):
    fig = fig if fig is not None else Figure(figsize=(10, 5))
    fig.clear()
    ax = fig.add_subplot()
    x = np.arange(1, len(point.force.values) + 1)
    raw = point.force.values[:, 0]
    ax.plot(x, raw, linewidth=0.9, label="raw force CSV")
    reference = point.force.logger_metadata.get("calibration_force_reference")
    if reference:
        ax.plot(x, raw - reference["mean_n"], linewidth=0.9, label="additional force from 0000F")
    ax.axhline(point.applied[0 if point.axis == "Drag" else 1], color="#dc7a20", label="mean used for calibration")
    ax.set(xlabel="Force logger sample (sampling interval not assumed)", ylabel="Applied force [N]")
    ax.grid(alpha=0.25)
    outside_legend(ax)
    finish(fig, point.force.path.name + " | independent force logger, not time-synchronized")
    return fig
