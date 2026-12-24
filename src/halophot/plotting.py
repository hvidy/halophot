"""The diagnostic figure of a halo light curve."""

from __future__ import annotations

import os
from typing import Any

import astropy.units as u
import lightkurve as lk
import numpy as np
from astropy.timeseries import LombScargle

from .observation import nan_reduce
from .tpf import bare_array

_DAY_TO_MUHZ: float = 1e6 / 86400.0


def _log10_positive(image: np.ndarray) -> np.ndarray:
    """``log10`` of the positive pixels, NaN elsewhere."""
    positive = np.isfinite(image) & (image > 0.0)
    return np.where(positive, np.log10(np.where(positive, image, 1.0)), np.nan)


def _show_stamp(ax: Any, image: np.ndarray, cmap: str, label: str, **limits: Any) -> None:
    import matplotlib as mpl

    colours = mpl.colormaps[cmap].with_extremes(bad="0.15")
    shown = ax.imshow(image, origin="lower", cmap=colours, aspect="auto", **limits)
    ax.figure.colorbar(shown, ax=ax, label=label)


def _plot_flux(ax: Any, tpf: Any) -> None:
    flux = bare_array(getattr(tpf, "flux", tpf))
    some = np.asarray(flux[:: max(1, flux.shape[0] // 256)], dtype=np.float64)
    image = _log10_positive(nan_reduce(np.nanmedian, some))  # some pixels have no data
    _show_stamp(ax, image, "inferno", r"$\log_{10}$ Median Flux (e$^-$/s)")
    ax.set(xlabel="Column (pix)", ylabel="Row (pix)", title="Median Stamp Flux")


def _plot_weights(ax: Any, weightmap: Any) -> None:
    title = "Halo Weightmap"
    if weightmap is None or np.ndim(weightmap) not in (2, 3):
        ax.text(0.5, 0.5, "No WEIGHTMAP", ha="center", va="center", transform=ax.transAxes)
    else:
        weights = np.asarray(weightmap, dtype=np.float64)
        if weights.ndim == 3:
            if len(weights) > 1:
                title = f"Mean Halo Weightmap ({len(weights)} splits)"
            weights = np.nanmean(weights, axis=0)
        image = _log10_positive(weights)
        limits = {}
        if np.any(np.isfinite(image)):
            top = float(np.nanmax(image))
            limits = {"vmin": max(float(np.nanmin(image)), top - 6.0), "vmax": top}
        _show_stamp(ax, image, "viridis", r"$\log_{10}$ Weight", **limits)
    ax.set(xlabel="Column (pix)", ylabel="Row (pix)", title=title)


def _plot_power(ax: Any, times: np.ndarray, flux: np.ndarray) -> None:
    """Lomb-Scargle power density, from one cycle in the light curve up to Nyquist."""
    ax.set(
        xlabel=r"Frequency ($\mu$Hz)",
        ylabel=r"PSD (ppm$^2/\mu$Hz)",
        title="Lomb-Scargle Power Spectrum",
    )
    if times.size < 8:
        return
    middle = float(np.median(flux))
    flux = (flux / middle - 1.0) if abs(middle) > 1e-30 else (flux - middle)
    span = max(float(times[-1] - times[0]), 1e-3)
    nyquist = 0.5 / max(float(np.median(np.diff(times))), 1e-5)
    frequency, power = LombScargle(times, flux, normalization="psd").autopower(
        minimum_frequency=1.0 / span,
        maximum_frequency=nyquist,
        samples_per_peak=2 if span * nyquist > 5000.0 else 5,
    )
    if frequency.size > 1 and np.sum(power) > 0.0:
        # Parseval: the power density adds up to the variance of the light curve.
        step = float(np.mean(np.diff(frequency * _DAY_TO_MUHZ)))
        variance = float(np.std(flux * 1e6)) ** 2
        density = power * (variance / (float(np.sum(power)) * max(step, 1e-30)))
        ax.plot(frequency * _DAY_TO_MUHZ, density, lw=0.8, color="0.3")
        ax.set_yscale("log")


def plot_diagnostics(
    lc: lk.LightCurve,
    tpf: Any | None = None,
    *,
    save_path: str | os.PathLike[str] | None = None,
):
    """Plot a multi-panel diagnostic figure for an extracted halo light curve.

    Displays the median flux stamp (when ``tpf`` is supplied), the native
    ``(ny, nx)`` halo ``WEIGHTMAP`` with colour bar, the extracted light curve
    (highlighting ``sigclip`` outliers from ``lc['inlier_mask']``), and its
    Lomb-Scargle power density in ppm^2 per muHz.
    """
    import matplotlib.pyplot as plt

    if tpf is not None:
        fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), constrained_layout=True)
        ax_flux, ax_weights, ax_lc, ax_power = axes.ravel()
        _plot_flux(ax_flux, tpf)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
        ax_weights, ax_lc, ax_power = axes
    _plot_weights(ax_weights, lc.meta.get("WEIGHTMAP"))

    times = np.asarray(lc.time.value, dtype=np.float64)
    flux = np.asarray(bare_array(lc.flux), dtype=np.float64)
    fitted = np.isfinite(times) & np.isfinite(flux)
    clipped = np.zeros_like(fitted)
    if "inlier_mask" in lc.colnames:
        inlier = np.asarray(lc["inlier_mask"], dtype=bool)
        fitted, clipped = fitted & inlier, fitted & ~inlier
    if np.any(fitted):
        ax_lc.plot(times[fitted], flux[fitted], ".", ms=2.5, alpha=0.8, label="Inliers")
    if np.any(clipped):
        style = {"color": "tab:red", "ms": 4.5, "label": "Clipped (opt)"}
        ax_lc.plot(times[clipped], flux[clipped], "x", **style)
        ax_lc.legend(loc="best", fontsize=8)
    unit = getattr(lc.flux, "unit", None)
    relative = unit is None or unit == u.dimensionless_unscaled
    ax_lc.set(
        xlabel=f"Time ({lc.time.format.upper()}, d)",
        ylabel="Flux (relative)" if relative else f"Flux ({unit})",
        title=f"Halo Light Curve ({lc.meta.get('HALO_OBJ', 'tv')})",
    )
    _plot_power(ax_power, times[fitted], flux[fitted])

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
