"""The least noise that the detector allows: photons, dark sky, smear and read-out.

``FLUX_ERR`` is stored in ``float32``. Where the errors shared by many pixels make up nearly
all of it, the pixel's own noise is lost to rounding, and :mod:`halophot.noise` uses the
variance worked out here instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .noise import BLOCK
from .observation import Cube, with_sky
from .tpf import (
    cosmic_rays_mitigated,
    header_value,
    integration_seconds,
    positive_number,
    tpf_attribute,
)

#: Frames per block used for the column sums, which only set the small smear term.
_FRAMES_PER_BLOCK: int = 32


def _smear_fraction(tpf: Any | None, mission: str) -> float:
    """Share of a column's summed flux that lands in each of its pixels during read-out."""
    if mission == "TESS":
        read_time = positive_number(header_value(tpf, "READTIME")) or 0.02
        integration = positive_number(header_value(tpf, "INT_TIME")) or 1.98
        # There is no shutter: on its way to the store, the charge of a pixel also collects light
        # in the other rows of its column, for read_time / 2058 in each.
        return read_time / (integration * 2058.0)
    if mission in ("KEPLER", "K2"):
        live = positive_number(header_value(tpf, "DEADC"))
        if live is not None and live < 1.0:
            # DEADC is the fraction of the time spent integrating; the rest smears over 1024 rows.
            return (1.0 - live) / (1024.0 * live)
    return 0.0


def _cosmic_ray_factor(tpf: Any | None, frames: float) -> float:
    """Extra variance from on-board mitigation, which drops 2 of every 10 frames."""
    if not cosmic_rays_mitigated(tpf):
        return 1.0
    try:
        block = int(header_value(tpf, "CRBLKSZ"))
    except (TypeError, ValueError):
        block = 10
    block = min(max(block, 3), max(int(round(frames)), 3))
    # The mean of (block - 2) frames has block / (block - 2) times the variance of that of all.
    return float(block) / float(block - 2)


def shot_noise_variance(
    tpf: Any | None,
    flux: Cube,
    sky: Cube | None,
    cadences: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    dt_days: float,
    mean_rates: np.ndarray | None = None,
) -> np.ndarray:
    """Variance per cadence, (e-/s)^2, of the pixels ``(rows, cols)``; zero in all others.

    Args:
        tpf: Target pixel file, for the read noise and exposure in its header.
        flux: Fluxes, and ``sky``: the background subtracted from them, if any.
        cadences: Numbers of the cadences to average over.
        dt_days: Time between cadences.
        mean_rates: Mean fluxes to use for the last ``mean_rates.size`` pixels. Pass those of
            the repaired pixels, so that the noise belongs to the same data as the light curve.
    """
    _, ny, nx = flux.shape
    total, sky_total = np.zeros(rows.size), np.zeros(rows.size)
    n_sky = np.zeros(rows.size, dtype=np.int64)
    column_total, n_frames = np.zeros(nx), 0
    for where, values in flux.blocks(cadences, rows, cols, BLOCK):
        total += np.sum(values, axis=0)
        some = cadences[where][:: max(1, values.shape[0] // _FRAMES_PER_BLOCK)]
        frames = flux.read(some)
        if sky is not None:
            sky_values = sky.read(cadences[where], rows, cols)
            known = np.isfinite(sky_values)
            sky_total += np.sum(np.where(known, sky_values, 0.0), axis=0)
            n_sky += np.sum(known, axis=0)
            frames = with_sky(frames, sky.read(some))
        frames = np.where(np.isfinite(frames), np.maximum(frames, 0.0), 0.0)
        column_total += np.sum(frames, axis=(0, 1))
        n_frames += some.size

    rate = total / max(float(cadences.size), 1.0)
    if mean_rates is not None:
        rate[rate.size - mean_rates.size :] = mean_rates
    sky_rate = np.where(n_sky > 0, sky_total / np.maximum(n_sky, 1), 0.0)
    mission = str(tpf_attribute(tpf, "mission") or "").upper()
    smear_rate = _smear_fraction(tpf, mission) * (column_total / max(float(n_frames), 1.0))[cols]
    rate = np.maximum(rate, 0.0) + np.maximum(sky_rate, 0.0) + np.maximum(smear_rate, 0.0)

    exposure = integration_seconds(tpf, dt_days)
    frames_per_cadence = positive_number(header_value(tpf, "NUM_FRM", "NREADOUT"))
    if frames_per_cadence is None or frames_per_cadence < 1.0:
        frames_per_cadence = max(round(exposure / 2.0), 1.0) if mission == "TESS" else 1.0
    read_noise = positive_number(header_value(tpf, "READNOIS", "READNOISE")) or 0.0
    # Every frame adds the read noise (electrons) once. Dividing by the exposure^2 gives (e-/s)^2.
    read_variance = (frames_per_cadence * read_noise**2) / max(exposure**2, 1.0)

    # Poisson: a rate measured for the time t has variance rate / t.
    image = np.zeros((ny, nx))
    image[rows, cols] = _cosmic_ray_factor(tpf, frames_per_cadence) * (
        rate / max(exposure, 1.0) + read_variance
    )
    return image
