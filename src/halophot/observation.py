"""The pixel data of one stamp, read in e-/s without ever copying a whole cube.

A 20-s *TESS* cube is tens of gigabytes in ``float64``, so every step of the masking reads
the cadences and pixels it needs through :class:`Cube`. :class:`Observation` puts the cubes
together with the facts about the exposure that the steps share. The functions at the end
turn a cube into 2-D images.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS

#: Time between cadences to assume when the times do not say: the 30 minutes of *Kepler*.
DEFAULT_SPACING_DAYS: float = 1.0 / 48.0
#: Cadences whose pointing is further than this from the median are not trusted.
MAX_POINTING_OFFSET_PIX: float = 5.0
#: Standard deviation of Gaussian noise divided by its median absolute deviation.
#: :func:`robust_sigma` uses the shorter 1.4826. The two are kept apart on purpose: using
#: one everywhere would change results in the fifth digit.
GAUSS_MAD: float = 1.482602218505602
#: Most cadences read at once.
BLOCK_CADENCES: int = 4096
#: ``sqrt(2) * Phi^-1(3/4)``: the median absolute deviation of the difference of two samples
#: of unit Gaussian noise.
_STEP_MAD_OF_UNIT_NOISE: float = 0.95387255


@dataclass(frozen=True)
class Detector:
    """Full-well rate (e-/s) of a pixel, and the magnitude of a 1 e-/s source."""

    saturation_rate: float
    zero_point: float

    def count_rate(self, mag: float | np.ndarray) -> float | np.ndarray:
        """Flux (e-/s) of a star of magnitude ``mag``."""
        return 10.0 ** (-0.4 * (mag - self.zero_point))


#: 1.5e5 e- per 2 s (Vanderspek et al. 2018).
TESS = Detector(saturation_rate=1.5e5 / 2.0, zero_point=20.44)
#: 1e6 e- per 6.02 s (Van Cleve & Caldwell 2016).
KEPLER = Detector(saturation_rate=1.0e6 / 6.02, zero_point=25.3)

TESS_SAT_RATE_E_PER_S: float = TESS.saturation_rate
KEPLER_SAT_RATE_E_PER_S: float = KEPLER.saturation_rate


def detector_for(mission: str | None, pixel_scale_arcsec: float | None = None) -> Detector:
    """Return the detector of ``mission``; without a name, pixels under 10 arcsec mean *Kepler*."""
    name = str(mission or "").strip().upper()
    if not name and pixel_scale_arcsec is not None:
        return KEPLER if pixel_scale_arcsec < 10.0 else TESS
    return KEPLER if name in ("KEPLER", "K2") else TESS


@dataclass(frozen=True)
class Cube:
    """A ``(cadence, row, column)`` array and the factor that converts it to e-/s."""

    data: np.ndarray
    scale: float = 1.0

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(n_cadences, n_rows, n_columns)``."""
        return self.data.shape

    def read(
        self,
        cadences: np.ndarray | slice,
        rows: np.ndarray | None = None,
        cols: np.ndarray | None = None,
    ) -> np.ndarray:
        """Copy the chosen cadences (numbers, or a slice) as ``float64`` e-/s.

        Without ``rows`` and ``cols`` the result is whole frames, ``(cadence, row, column)``;
        with them it is ``(cadence, pixel)`` for the pixels ``(rows[k], cols[k])``.
        """
        if rows is None or cols is None:
            values = self.data[cadences]
        elif isinstance(cadences, slice):
            values = self.data[cadences, rows, cols]
        else:
            values = self.data[cadences[:, None], rows[None, :], cols[None, :]]
        values = np.asarray(values, dtype=np.float64)
        return values if self.scale == 1.0 else values * float(self.scale)

    def blocks(
        self,
        cadences: np.ndarray,
        rows: np.ndarray | None = None,
        cols: np.ndarray | None = None,
        size: int = BLOCK_CADENCES,
    ) -> Iterator[tuple[slice, np.ndarray]]:
        """Yield ``(positions, values)``: successive slices of ``cadences`` and what they hold."""
        for start in range(0, cadences.size, size):
            where = slice(start, min(start + size, cadences.size))
            yield where, self.read(cadences[where], rows, cols)


@dataclass(frozen=True)
class Observation:
    """One stamp: its cubes, its pixel flags, and what is known about the exposure."""

    flux: Cube
    #: ``FLUX_BKG``, if there is one.
    background: Cube | None
    #: Whether ``background`` has already been subtracted from ``flux``.
    background_subtracted: bool
    #: ``PIXEL_QUALITY`` bits of every pixel (all zero when the file has none).
    pixel_quality: np.ndarray
    wcs: WCS | None = None
    target_coord: SkyCoord | None = None
    target_mag: float | None = None
    obs_time: Time | str | float | None = None
    mission: str | None = None
    #: Time between cadences, days.
    dt_days: float | None = None
    #: Time of every cadence, days.
    times: np.ndarray | None = None
    #: The FITS keyword ``CRMITEN``: whether cosmic rays were removed on board.
    cosmic_rays_mitigated: bool | None = None

    @property
    def sky_to_restore(self) -> Cube | None:
        """The background that must be added back to ``flux`` to get what the detector saw."""
        return self.background if self.background_subtracted else None

    def has_flag(self, flags: int) -> np.ndarray:
        """Pixels with any of the :class:`~halophot.PixelQuality` bits ``flags`` set."""
        return (self.pixel_quality & np.uint16(int(flags))) != 0


@dataclass(frozen=True)
class PixelStats:
    """Per-pixel summary over a set of cadences."""

    n_finite: np.ndarray
    n_low: np.ndarray  # finite cadences below the level given to :func:`pixel_stats`
    maximum: np.ndarray  # -inf where nothing is finite
    mean: np.ndarray  # -inf where nothing is finite

    @property
    def has_data(self) -> np.ndarray:
        """Pixels that are finite in at least one cadence."""
        return self.n_finite > 0


def pixel_stats(flux: Cube, cadences: np.ndarray, low_level: float) -> PixelStats:
    """Count finite and low cadences, and take the maximum and mean, of every pixel."""
    shape = flux.shape[1:]
    n_finite, n_low = np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.int64)
    maximum, total = np.full(shape, -np.inf), np.zeros(shape)
    for _, frames in flux.blocks(cadences):
        finite = np.isfinite(frames)
        n_finite += np.sum(finite, axis=0)
        n_low += np.sum(finite & (frames < low_level), axis=0)
        maximum = np.maximum(maximum, np.max(np.where(finite, frames, -np.inf), axis=0))
        total += np.sum(np.where(finite, frames, 0.0), axis=0)
    mean = np.where(n_finite > 0, total / np.maximum(n_finite, 1), -np.inf)
    return PixelStats(n_finite, n_low, maximum, mean)


def nan_reduce(function, values: np.ndarray, *args) -> np.ndarray:
    """Apply ``np.nanmedian`` or ``np.nanpercentile`` down the columns; all-NaN columns give NaN."""
    out = np.full(values.shape[1:], np.nan)
    finite = np.any(np.isfinite(values), axis=0)
    if np.any(finite):
        out[finite] = function(values[:, finite], *args, axis=0)
    return out


def with_sky(values: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Add the positive, finite part of ``sky`` to ``values``."""
    return np.where(np.isfinite(sky), values + np.maximum(sky, 0.0), values)


def median_image(flux: Cube, cadences: np.ndarray, *, add_sky: Cube | None = None) -> np.ndarray:
    """Median image (e-/s) of about 256 evenly spaced ``cadences``.

    ``add_sky`` is a background to put back, so that the image is the surface brightness the
    detector saw.
    """
    cadences = cadences[:: max(1, cadences.size // 256)]
    frames = flux.read(cadences)
    if add_sky is not None:
        frames = with_sky(frames, add_sky.read(cadences))
    return nan_reduce(np.nanmedian, frames)


def percentile_image(
    flux: Cube, cadences: np.ndarray, percentile: float, *, add_sky: Cube | None = None
) -> np.ndarray:
    """Exact ``percentile`` over all ``cadences`` of every pixel, one row at a time."""
    _, ny, nx = flux.shape
    out, cols = np.empty((ny, nx)), np.arange(nx)
    for row in range(ny):
        rows = np.full(nx, row)
        series = flux.read(cadences, rows, cols)
        if add_sky is not None:
            series = with_sky(series, add_sky.read(cadences, rows, cols))
        out[row] = nan_reduce(np.nanpercentile, series, percentile)
    return out


def noise_from_steps(steps: np.ndarray) -> np.ndarray:
    """White noise of each column, from the differences between neighbouring samples.

    ``MAD(x[t+1] - x[t]) / 0.95387``. The median ignores the rare cosmic ray, and slow
    stellar variability cancels in the difference. NaN where a column has no finite step.
    """
    centre = nan_reduce(np.nanmedian, steps)
    return nan_reduce(np.nanmedian, np.abs(steps - centre)) / _STEP_MAD_OF_UNIT_NOISE


def robust_sigma(values: np.ndarray) -> float:
    """``1.4826`` times the median absolute deviation of the finite ``values``, or NaN."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def mean_or_one(flux: np.ndarray) -> float:
    """The mean to divide a light curve by; 1 if the mean is not finite, or zero."""
    mean = float(np.mean(flux))
    return mean if np.isfinite(mean) and abs(mean) > 1e-30 else 1.0


def typical_step(times: np.ndarray, default: float = DEFAULT_SPACING_DAYS) -> float:
    """The median step between successive ``times``, or ``default`` if none is positive."""
    steps = np.diff(times)
    steps = steps[steps > 0.0]
    return float(np.median(steps)) if steps.size > 0 else default


def exposure_seconds(dt_days: float | None, default: float) -> float:
    """Cadence length in seconds (at least 1), or ``default`` when it is unknown."""
    if dt_days is None or not math.isfinite(dt_days) or dt_days <= 0.0:
        return default
    return max(float(dt_days) * 86400.0, 1.0)
