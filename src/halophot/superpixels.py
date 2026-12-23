"""Use the light in saturated columns: ``superpixels="contained"`` or ``"all"``.

Charge from a saturated pixel spills along its column but is not lost, so the sum over the
column still follows the star. If all the charge of a column stays on the stamp (the column is
*contained*), that sum becomes one more time series, a *unit*, with a weight of its own.
:func:`build_superpixel_units` finds these columns, and :func:`solve_in_contribution_space`
finds the weights of the units and the halo pixels together.

Used by ``extract_halo_lightcurve(..., superpixels="contained")`` or ``"all"`` (TESS 20-s and
2-min data only). All rates are in e-/s per pixel; ``fw`` is the full-well rate
(:func:`resolve_full_well_rate`, default :data:`DEFAULT_TESS_FULL_WELL_RATE_E_PER_S`).

Units
-----
For each column, ``p99[r]`` is the 99th percentile over good cadences of the
calibrated (background added back) flux in row ``r``. A pixel is *saturated* where
``p99 >= SAT_WELL_FRACTION * fw``. Only columns that cross the target's own saturated
blob are candidates: the 8-connected saturated component with the most flux (other
saturated stars in the stamp are ignored). A candidate column's saturated rows span
``[core_lo, core_hi]``. Rule E1 walks outward from each end of the core until
``E1_CONSECUTIVE_LOW_ROWS`` rows in a row fall below ``TRAIL_LOW_WELL_FRACTION * fw``,
then adds ``E1_MARGIN_ROWS`` more rows, giving the inclusive envelope
``[row_lo, row_hi]``. The column is ``"EDGE"`` (not offered) if any of the
``EDGE_ZONE_ROWS`` rows at either end of the stamp exceeds the low threshold or the
walk ran off the stamp. With at least 4 good cadences the same test is repeated on
the p99 of each half of the light curve (first and second half of the good
cadences, each giving its own envelope); the column is ``"CONTAINED"`` only if it is
contained in the full light curve and in both halves (a column not saturated in one
half is ``"EDGE"``). A column whose envelope reaches CCD row 1 or 2048 is also
``"EDGE"``.

Every candidate column is reported; it becomes an *offered unit* unless
``SuperpixelUnit.drop_reason`` gives a reason: ``"ccd_edge"`` or ``"edge"`` (above),
``"multiple_runs"`` (more than one saturated run), ``"pixel_quality"`` (flagged
pixels), ``"too_few_finite_cadences"`` (``MIN_FINITE_CADENCE_FRACTION``),
``"invalid_cadence_fraction"`` (``MAX_INVALID_CADENCE_FRACTION``, see below) or
``"non_positive_flux"``.

Columns that run off an edge
----------------------------
``superpixels="all"`` also offers the ``"EDGE"`` columns. A saturated pixel holds one full well,
and the surplus charge moves away from the star's row, up and down the column. A brighter star
makes a longer trail, so a change in its light shows only at the two ends of the trail. If one
end is off the stamp or the CCD, the rows between the star's row and that edge are full in every
cadence. They would add a constant to the sum, and dividing by the mean would then make the
signal too small. So such a column is summed only from the star's row to the end that is on the
stamp (a column that reaches CCD row 1 or 2048 counts as running off that end):

* The star's row is the median of the middles of the saturated rows of the
  ``STAR_ROW_COLUMNS`` shortest contained columns. The middle of a long trail drifts away from
  the star, because more charge goes one way than the other.
* The two halves of a trail do not respond exactly alike. For each contained column with at
  least ``RESPONSE_MIN_ROWS`` saturated rows, the response ``r`` of each half to the whole
  column is fitted (with ``POS_CORR2``, because the star's motion moves charge from one half to
  the other). With the median ``r`` of the half that is kept, the start of the sum moves towards
  the end that is on the stamp by ``(1 - r)`` times the number of rows from the star's row to the
  end of the saturated rows, without leaving them. With no such column ``r`` is 1.
* A column that runs off both ends is dropped as ``"both_ends"``. One that runs off one end is
  dropped as ``"no_star_row"`` if no contained column gives the star's row.

An ``"EDGE"`` column that runs off neither end (saturated in only one half of the light curve)
keeps all its rows. For every ``"EDGE"`` column ``"ccd_edge"``, ``"edge"`` and
``"invalid_cadence_fraction"`` do not apply, and every cadence with a finite sum is used. A sum
that varies less from one cadence to the next than its photon noise has no signal, and is
dropped as ``"pinned"``. ``"CONTAINED"`` columns are treated as with ``"contained"``.

If a column summed from the star's row is used, ``SPGAINM`` is ``"assumed_star_row"``,
``SPGAIN`` is 1.0 and ``SPGAINER`` is the approximate error of that gain:
``GAIN_ERROR_PER_SHARE`` (``GAIN_ERROR_PER_SHARE_UNMEASURED`` with no column to measure ``r``
from) times the share of the light curve from these columns.

Each offered unit is one fixed superpixel, the background-subtracted column sum::

    U_k(t) = sum_{r = row_lo .. row_hi} F(t, r, col)

A cadence is invalid for unit ``k`` (flagged ``SUPERPIXEL_INVALID``) when, in
calibrated flux, any of the outer ``VALIDITY_END_ROWS`` rows at either end of the
envelope ``[row_lo, row_hi]`` reaches ``TRAIL_LOW_WELL_FRACTION * fw``, i.e. charge
may have bled out of the sum. With the half split, the same test is also applied
out of sample: a cadence in one half must also pass it on the envelope built from
the other half.

Solve
-----
The design matrix stacks the ``K`` offered unit series above the ``M`` halo pixel
series, shape ``(K + M, N)``. :func:`solve_in_contribution_space` divides each
row by its mean (its rms where the mean is not positive), runs
:func:`~halophot.optimise.optimise_halo` on that matrix with the Charbonnier
``epsilon`` rescaled to match the unscaled problem, and maps the weights back to
the physical rows. Its second return value is each row's share of the light
curve's mean flux (``SPWCONT`` / ``SPWHALO`` in the header).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple

import numpy as np
from scipy import ndimage
from scipy.signal import savgol_filter

from ._contract import PixelQuality
from ._warn import warn_user
from .config import SUPERPIXEL_MODES
from .lp import lp_option_error
from .noise import BLOCK, NoiseData, blocks, light_curve_error
from .objectives import resolve_objective
from .observation import (
    GAUSS_MAD,
    TESS_SAT_RATE_E_PER_S,
    Cube,
    exposure_seconds,
    mean_or_one,
    nan_reduce,
    typical_step,
)
from .optimise import (
    HaloFitResult,
    OptimConfig,
    _compute_charbonnier_eps_eff,
    cadence_scaled_savgol_window,
    fit_weights,
)
from .superpixel_report import SuperpixelReport, SuperpixelUnit
from .tpf import header_numbers, tpf_attribute

__all__ = [
    "DEFAULT_TESS_FULL_WELL_RATE_E_PER_S",
    "E1_CONSECUTIVE_LOW_ROWS",
    "E1_MARGIN_ROWS",
    "EDGE_ZONE_ROWS",
    "ENVELOPE_PERCENTILE",
    "GAIN_ERROR_PER_SHARE",
    "GAIN_ERROR_PER_SHARE_UNMEASURED",
    "MAX_INVALID_CADENCE_FRACTION",
    "MIN_FINITE_CADENCE_FRACTION",
    "MIN_PLATEAU_PIXELS",
    "RESPONSE_CLIP_SIGMA",
    "RESPONSE_MIN_ROWS",
    "SAT_WELL_FRACTION",
    "STAR_ROW_COLUMNS",
    "SUPERPIXEL_MAX_CADENCE_SEC",
    "SUPERPIXEL_MODES",
    "TESS_CCD_ROWS",
    "TRAIL_LOW_WELL_FRACTION",
    "VALIDITY_END_ROWS",
    "SuperpixelReport",
    "SuperpixelUnit",
    "build_superpixel_units",
    "finalize_superpixel_report",
    "resolve_ccd_row_origin",
    "resolve_full_well_rate",
    "solve_in_contribution_space",
    "unit_series",
    "validate_superpixel_mode",
]

#: Longest cadence that is accepted (s): 20-s and 2-min data.
SUPERPIXEL_MAX_CADENCE_SEC: float = 180.0
#: Full well of a pixel as a rate (e-/s), if neither the file nor the data give one.
DEFAULT_TESS_FULL_WELL_RATE_E_PER_S: float = 1.0e5
#: Saturated pixels needed to measure the full well from the data.
MIN_PLATEAU_PIXELS: int = 10
#: Percentile in time that shows how far the charge reaches.
ENVELOPE_PERCENTILE: float = 99.0
#: Saturated: above this fraction of the full well.
SAT_WELL_FRACTION: float = 0.80
#: No bled charge: below this fraction of the full well.
TRAIL_LOW_WELL_FRACTION: float = 0.10
#: The bleed ends where this many rows in a row have no bled charge ...
E1_CONSECUTIVE_LOW_ROWS: int = 3
#: ... and this many more rows are added, to be safe.
E1_MARGIN_ROWS: int = 10
#: Bled charge this close to the top or bottom of the stamp may have left it.
EDGE_ZONE_ROWS: int = 10
#: Rows at each end of the sum that must have no bled charge in a cadence.
VALIDITY_END_ROWS: int = 5
#: A column is dropped if more than this fraction of the cadences fail that test ...
MAX_INVALID_CADENCE_FRACTION: float = 0.05
#: ... or if fewer than this fraction are finite.
MIN_FINITE_CADENCE_FRACTION: float = 0.85
TESS_CCD_ROWS: int = 2048
#: The star's row is taken from this many of the shortest contained columns.
STAR_ROW_COLUMNS: int = 3
#: Saturated rows that a contained column needs, to measure how its two halves respond ...
RESPONSE_MIN_ROWS: int = 45
#: ... leaving out cadences where the column is this many robust sigma from its median.
RESPONSE_CLIP_SIGMA: float = 5.0
#: Error of the gain per share of the light curve from cut columns (typical for bright stars) ...
GAIN_ERROR_PER_SHARE: float = 0.05
#: ... and the same when no contained column was long enough to measure the two halves.
GAIN_ERROR_PER_SHARE_UNMEASURED: float = 0.08

_BAD_PIXELS = PixelQuality.SMEAR_UNRESOLVED | PixelQuality.SOURCE_MASK


def validate_superpixel_mode(
    mode: str, *, mission: str | None, dt_days: float, solver: str | None = None
) -> str:
    """Return the cleaned superpixel mode, raising ``ValueError`` if it cannot run here.

    ``"contained"`` and ``"all"`` need TESS data (``mission`` of ``None`` or empty is accepted),
    a cadence ``dt_days`` of at most :data:`SUPERPIXEL_MAX_CADENCE_SEC` (20-s or
    2-min data), and the default L-BFGS solver (``solver="lp"`` is refused, with the
    wording shared with :func:`halophot.optimise.optimise_halo` and the command line).
    ``"none"`` is always accepted.
    """
    cleaned = str(mode).strip().lower()
    if cleaned not in SUPERPIXEL_MODES:
        raise ValueError(f"superpixels must be one of {SUPERPIXEL_MODES}, got {mode!r}.")
    if cleaned == "none":
        return "none"

    if mission is not None and str(mission).strip().upper() not in ("", "TESS"):
        raise ValueError(
            f"superpixels={cleaned!r} is only supported for TESS observations, "
            f"got mission={mission!r}."
        )
    if solver == "lp":
        raise ValueError(lp_option_error(None, superpixels=cleaned))
    dt_sec = float(dt_days) * 86400.0
    if not np.isfinite(dt_sec) or dt_sec <= 0.0 or dt_sec > SUPERPIXEL_MAX_CADENCE_SEC:
        raise ValueError(
            f"superpixels={cleaned!r} supports TESS 20-s and 2-min cadences "
            f"(<= {SUPERPIXEL_MAX_CADENCE_SEC:.0f} s), got dt={dt_sec:.1f} s."
        )
    return cleaned


# --------------------------------------------------------------------- facts from the file


def resolve_ccd_row_origin(tpf_obj: Any | None) -> int | None:
    """The CCD row (counted from 1) of the lowest row of the stamp, if the file gives it."""
    row = tpf_attribute(tpf_obj, "row")
    if isinstance(row, int | np.integer) and not isinstance(row, bool) and int(row) >= 1:
        return int(row)
    hdus = getattr(tpf_obj, "hdu", None)
    if hdus is None:
        return None
    for extension in (1, "APERTURE" if "APERTURE" in hdus else 2, 0):
        with contextlib.suppress(IndexError):
            for value in header_numbers(hdus[extension].header, "2CRV5P", "2CRV4P", "CRVAL2P"):
                if value >= 1.0:
                    return int(round(value))
    return None


def resolve_full_well_rate(
    tpf_obj: Any | None, p99_cal: np.ndarray, *, config_full_well: float | None = None
) -> tuple[float, str]:
    """Full-well rate of a pixel (e-/s) and where it comes from.

    In order: the option ``full_well_rate``, the header card ``FULLWELL``, the median of the
    saturated pixels in ``p99_cal``, and the default for *TESS*.
    """
    if config_full_well is not None:
        rate = float(config_full_well)
        if not np.isfinite(rate) or rate <= 0.0:
            raise ValueError(f"full_well_rate must be finite and > 0, got {config_full_well!r}.")
        return rate, "config"
    for hdu in (getattr(tpf_obj, "hdu", None) or [])[:2]:
        for value in header_numbers(hdu.header, "FULLWELL"):
            if value > 0.0:
                return value, "header"
    plateau = p99_cal[np.isfinite(p99_cal) & (p99_cal >= TESS_SAT_RATE_E_PER_S)]
    if plateau.size >= MIN_PLATEAU_PIXELS:
        return float(np.median(plateau)), "measured_plateau"
    return DEFAULT_TESS_FULL_WELL_RATE_E_PER_S, "default_tess"


# --------------------------------------------------------------- brightness of every pixel


class _Pixels(NamedTuple):
    """The stamp as extracted (``net``) and as the detector saw it (``total``, with the sky)."""

    flux: Cube
    background: Cube | None
    sky: float

    def read(self, cadences: np.ndarray, rows: np.ndarray, cols: np.ndarray):
        """``(total, net)`` flux of some pixels, each ``(cadence, pixel)``."""
        net = self.flux.read(cadences, rows, cols)
        if self.background is None:
            return (net + self.sky if self.sky != 0.0 else net), net
        sky = self.background.read(cadences, rows, cols)
        return np.where(np.isfinite(sky), net + sky, net), net


class _Images(NamedTuple):
    """Images of the stamp (e-/s)."""

    #: 99th percentile of the total flux: in all cadences, and in each half of them.
    high: np.ndarray
    high_halves: tuple[np.ndarray, ...]
    median_total: np.ndarray
    median_net: np.ndarray


def _make_images(pixels: _Pixels, good: np.ndarray) -> _Images:
    """Take the images one row at a time. The halves are left out with under 4 cadences."""
    _, ny, nx = pixels.flux.shape
    half = good.size // 2
    parts = [slice(None)]
    if good.size >= 4:
        parts += [slice(0, half), slice(half, None)]
    high = np.empty((len(parts), ny, nx))
    median_total, median_net = np.empty((ny, nx)), np.empty((ny, nx))
    for row in range(ny):
        total, net = pixels.read(good, np.full(nx, row), np.arange(nx))
        for k, part in enumerate(parts):
            high[k, row] = nan_reduce(np.nanpercentile, total[part], ENVELOPE_PERCENTILE)
        median_total[row] = nan_reduce(np.nanmedian, total)
        median_net[row] = nan_reduce(np.nanmedian, net)
    return _Images(high[0], tuple(high[1:]), median_total, median_net)


def _positive(values: np.ndarray) -> np.ndarray:
    """``values`` with everything that is not a positive number set to zero."""
    return np.where(np.isfinite(values) & (values > 0.0), values, 0.0)


def _target_columns(saturated: np.ndarray, median_net: np.ndarray) -> np.ndarray:
    """Columns that the target saturates.

    The target is the connected group of saturated pixels (diagonals count) with the most
    flux. Other saturated stars on the stamp are never offered.
    """
    groups, n_groups = ndimage.label(saturated, structure=np.ones((3, 3), dtype=int))
    if n_groups == 0:
        return np.empty(0, dtype=np.intp)
    flux = ndimage.sum(_positive(median_net), groups, index=np.arange(1, n_groups + 1))
    return np.flatnonzero(np.any(groups == int(np.argmax(flux)) + 1, axis=0))


# ------------------------------------------------------------------------ rows of a column


class _Levels(NamedTuple):
    """Fluxes (e-/s) above which a pixel is saturated, and below which it holds no bled charge."""

    saturated: float
    low: float


class _Envelope(NamedTuple):
    """The rows ``lo`` to ``hi`` (included) that hold all the bled charge of a column."""

    lo: int
    hi: int
    core_lo: int
    core_hi: int
    n_runs: int
    #: Charge may reach beyond the lowest or the highest row of the stamp.
    open_below: bool
    open_above: bool

    @property
    def contained(self) -> bool:
        return not (self.open_below or self.open_above)


def _walk_out(is_low: np.ndarray, start: int, step: int) -> int | None:
    """Walk away from the saturated core until the charge has ended, and add a margin.

    Returns ``None`` if the stamp ends first.
    """
    n_low, row = 0, start + step
    while 0 <= row < is_low.size:
        n_low = n_low + 1 if is_low[row] else 0
        if n_low == E1_CONSECUTIVE_LOW_ROWS:
            return int(np.clip(row + step * E1_MARGIN_ROWS, 0, is_low.size - 1))
        row += step
    return None


def _envelope(high: np.ndarray, levels: _Levels) -> _Envelope | None:
    """The envelope of one column of a 99th percentile image; ``None`` if nothing saturates."""
    saturated = high >= levels.saturated
    rows = np.flatnonzero(saturated)
    if rows.size == 0:
        return None
    is_low = ~(high >= levels.low)
    lo, hi = _walk_out(is_low, int(rows[0]), -1), _walk_out(is_low, int(rows[-1]), +1)
    bright = high > levels.low
    return _Envelope(
        lo=0 if lo is None else lo,
        hi=high.size - 1 if hi is None else hi,
        core_lo=int(rows[0]),
        core_hi=int(rows[-1]),
        n_runs=1 + int(np.count_nonzero(np.diff(rows) > 1)),
        open_below=lo is None or bool(np.any(bright[:EDGE_ZONE_ROWS])),
        open_above=hi is None or bool(np.any(bright[-EDGE_ZONE_ROWS:])),
    )


def _reaches_ccd_edge(envelope: _Envelope, first_row: int | None, ny: int) -> tuple[bool, bool]:
    """Whether the charge may have reached the first, and the last, row of the CCD."""
    if first_row is None:
        return False, False
    below = first_row <= 1 and (envelope.open_below or envelope.lo == 0)
    above = first_row + ny - 1 >= TESS_CCD_ROWS and (envelope.open_above or envelope.hi == ny - 1)
    return below, above


class _Column(NamedTuple):
    """A saturated column: its rows, and the ends where charge may leave the stamp or CCD."""

    envelope: _Envelope
    #: The envelopes found in each half of the light curve.
    halves: tuple[_Envelope, _Envelope]
    open_below: bool
    open_above: bool
    ccd_edge: bool
    #: Class ``"EDGE"``: open at an end, or not saturated in both halves of the light curve.
    at_edge: bool


def _look_at_column(images: _Images, col: int, levels: _Levels, first_row: int | None) -> _Column:
    """Find the rows of a saturated column, and which of its ends are open."""
    envelope = _envelope(images.high[:, col], levels)
    assert envelope is not None
    in_halves = [_envelope(high[:, col], levels) for high in images.high_halves]
    if not in_halves:  # too few cadences to split
        in_halves = [envelope, envelope]
    found = [envelope, *(e for e in in_halves if e is not None)]
    ccd_below, ccd_above = _reaches_ccd_edge(envelope, first_row, images.high.shape[0])
    # A column that saturates in only one half is changing too much to be called contained.
    contained = all(e is not None and e.contained for e in (envelope, *in_halves))
    return _Column(
        envelope=envelope,
        halves=tuple(envelope if e is None else e for e in in_halves),
        open_below=ccd_below or any(e.open_below for e in found),
        open_above=ccd_above or any(e.open_above for e in found),
        ccd_edge=ccd_below or ccd_above,
        at_edge=ccd_below or ccd_above or not contained,
    )


# ------------------------------------------------------------ columns that run off one end


def _star_row(columns: Iterable[_Column]) -> int | None:
    """The row that the star is on, or ``None`` if no contained column tells it.

    It is the middle of the saturated rows of a short contained column. More charge goes one
    way than the other, so the middle of a long trail drifts away from the star.
    """
    runs = [c.envelope for c in columns if not c.at_edge and c.envelope.n_runs == 1]
    runs.sort(key=lambda e: e.core_hi - e.core_lo)  # shortest first
    middles = [0.5 * (e.core_lo + e.core_hi) for e in runs[:STAR_ROW_COLUMNS]]
    return int(round(float(np.median(middles)))) if middles else None


def _response(whole: np.ndarray, half: np.ndarray, row_offset: np.ndarray | None) -> float:
    """By what fraction ``half`` brightens when the ``whole`` column brightens by one.

    This is the slope of a straight-line fit of ``half`` to ``whole``, each divided by its mean.
    The star's motion along the column (``row_offset``) moves charge from one half to the other,
    so it is fitted too. NaN if there are too few cadences.
    """
    if row_offset is not None and not np.any(np.isfinite(row_offset)):
        row_offset = None
    centre, sigma = _median_and_mad(whole)
    use = np.isfinite(half) & (np.abs(whole - centre) <= RESPONSE_CLIP_SIGMA * sigma)
    if row_offset is not None:
        use &= np.isfinite(row_offset)
    if np.sum(use) < 4:  # one more than the number of terms fitted
        return float("nan")
    terms = [np.ones(int(np.sum(use))), whole[use] / np.mean(whole[use])]
    if row_offset is not None:
        terms.append(row_offset[use] - np.median(row_offset[use]))
    fitted = np.linalg.lstsq(np.column_stack(terms), half[use] / np.mean(half[use]), rcond=None)
    return float(fitted[0][1])


def _half_responses(
    flux: Cube,
    cadences: np.ndarray,
    col: int,
    envelope: _Envelope,
    star_row: int,
    whole: np.ndarray,
    row_offset: np.ndarray | None,
) -> tuple[float, float]:
    """:func:`_response` of the rows below and above the star's row (which is in both)."""
    lower = _row_sum(flux, cadences, col, envelope.lo, star_row)
    upper = _row_sum(flux, cadences, col, star_row, envelope.hi)
    return _response(whole, lower, row_offset), _response(whole, upper, row_offset)


def _small_shift(
    envelope: _Envelope, open_below: bool, star_row: int, responses: list[tuple[float, float]]
) -> int:
    """Rows to add to the star's row, to allow for the two halves of a trail responding unequally.

    ``responses`` are those of the lower and upper half of the long contained columns. If the
    half that is kept responds by ``r < 1``, a fraction ``1 - r`` of it is constant, so that
    fraction of its rows is left out at the star's end (with ``r > 1`` rows are added). These
    rows are full in every cadence, so only the constant in the sum changes.
    """
    if not responses:  # no long contained column to measure the halves on
        return 0
    kept = 1 if open_below else 0  # the half on the stamp: 0 is below the star's row, 1 above
    response = float(np.median([pair[kept] for pair in responses]))
    end = envelope.core_hi if open_below else envelope.core_lo
    # (end - star_row) has a sign, so r < 1 moves the start towards the end that is on the stamp.
    return round((1.0 - response) * (end - star_row))


def _from_star_row(
    envelope: _Envelope, open_below: bool, star_row: int, responses: list[tuple[float, float]]
) -> _Envelope:
    """The rows to sum of a column that runs off one end: the star's row to the other end."""
    start = star_row + _small_shift(envelope, open_below, star_row, responses)
    start = int(np.clip(start, envelope.core_lo, envelope.core_hi))
    return envelope._replace(lo=start) if open_below else envelope._replace(hi=start)


# --------------------------------------------------------------------- the sum of a column


class _Sum(NamedTuple):
    """The sum of an envelope in every cadence, and whether it can be trusted."""

    finite: np.ndarray
    flux: np.ndarray
    #: The outer rows hold no bled charge, so none has left the sum.
    valid: np.ndarray
    #: Share of the flux in the outer rows.
    leak: np.ndarray


def _sum_envelope(total: np.ndarray, net: np.ndarray, envelope: _Envelope, levels: _Levels) -> _Sum:
    """Sum the envelope in ``(cadence, row)`` fluxes of its column."""
    inside = np.arange(envelope.lo, envelope.hi + 1)
    outer = np.union1d(inside[:VALIDITY_END_ROWS], inside[-VALIDITY_END_ROWS:])
    finite = np.all(np.isfinite(net[:, inside]), axis=1)
    finite &= np.all(np.isfinite(total[:, outer]), axis=1)
    flux = np.where(finite, np.sum(net[:, envelope.lo : envelope.hi + 1], axis=1), np.nan)
    leak = np.sum(net[:, outer], axis=1) / np.where(np.abs(flux) > 1e-12, flux, np.nan)
    return _Sum(finite, flux, finite & np.all(total[:, outer] < levels.low, axis=1), leak)


def _column_sums(
    pixels: _Pixels,
    good: np.ndarray,
    col: int,
    envelope: _Envelope,
    halves: tuple[_Envelope, _Envelope],
    levels: _Levels,
) -> tuple[_Sum, _Sum]:
    """The sum over ``envelope``, and the out-of-sample sum.

    Out of sample, each half of the light curve uses the envelope found in the other half.
    """
    ny = pixels.flux.shape[1]
    rows, cols = np.arange(ny), np.full(ny, col)
    sums: list[_Sum] = []
    out_of_sample: list[_Sum] = []
    for where in blocks(good.size):
        total, net = pixels.read(good[where], rows, cols)
        sums.append(_sum_envelope(total, net, envelope, levels))
        in_first_half = np.arange(good.size)[where] < good.size // 2
        first, second = (_sum_envelope(total, net, e, levels) for e in halves)
        pairs = zip(second, first, strict=True)
        out_of_sample.append(_Sum(*(np.where(in_first_half, s, f) for s, f in pairs)))
    whole, other = (
        _Sum(*(np.concatenate(values) for values in zip(*parts, strict=True)))
        for parts in (sums, out_of_sample)
    )
    return whole, other


# ----------------------------------------------------------------------- noise and scatter


def _median_or(values: np.ndarray, default: float) -> float:
    """Median of the finite values, or ``default`` if there are none."""
    return float(np.nanmedian(values)) if np.any(np.isfinite(values)) else default


def _median_and_mad(values: np.ndarray) -> tuple[float, float]:
    """Median and Gaussian-equivalent scatter of the finite values."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    centre = float(np.median(values))
    return centre, float(GAUSS_MAD * np.median(np.abs(values - centre)))


def _consecutive(times: np.ndarray) -> np.ndarray:
    """``True`` at ``k`` if cadence ``k + 1`` follows ``k`` within 1.25 median steps."""
    step = np.diff(times)
    return (step > 0.0) & (step <= 1.25 * typical_step(times))


def _step_scatter(series: np.ndarray, consecutive: np.ndarray) -> float:
    """White noise of ``series`` from the differences between consecutive cadences."""
    steps = np.diff(series)
    return _median_and_mad(steps[consecutive & np.isfinite(steps)])[1] / math.sqrt(2.0)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if float(np.std(a)) > 0.0 and float(np.std(b)) > 0.0:
        return float(np.corrcoef(a, b)[0, 1])
    return float("nan")


def _pointing_correlations(
    series: np.ndarray, pos_corr: np.ndarray | None, dt_days: float
) -> tuple[float, float]:
    """Correlation with a pointing offset: as measured, and without trends over 0.5 day."""
    if pos_corr is None:
        return float("nan"), float("nan")
    use = np.isfinite(series) & np.isfinite(pos_corr)
    if int(np.sum(use)) < 3:
        return float("nan"), float("nan")
    pair = [series[use], pos_corr[use]]
    window = cadence_scaled_savgol_window(dt_days, window_days=0.5)
    if pair[0].size >= window:
        # Without slow trends the correlation shows jitter, not drifts that happen to agree.
        fast = [x - savgol_filter(x, window_length=window, polyorder=2) for x in pair]
    else:
        fast = [np.diff(x) for x in pair]
    return _correlation(*pair), _correlation(*fast)


def _predicted_errors(
    noise: NoiseData,
    good: np.ndarray,
    envelope: _Envelope,
    col: int,
    flux: float,
    median_total: np.ndarray,
    exposure: float,
) -> dict[str, float]:
    """Relative error of a column sum: photon noise, background, smear, and all together."""
    rows = slice(envelope.lo, envelope.hi + 1)
    column = np.zeros(median_total.shape)
    column[rows, col] = 1.0

    def error(default: float, **without: None) -> float:
        """Median relative error with the parts of the noise in ``without`` left out."""
        part = dataclasses.replace(noise, **without)
        return _median_or(light_curve_error(part, column, norm=flux)[good], default)

    no_background = {"background_cov": None, "background_err": None}
    if noise.flux_err is not None:
        photon = error(float("nan"), smear_err=None, **no_background)
    else:
        variance = 0.0
        if noise.shot_var is not None:
            variance = float(np.sum(_positive(noise.shot_var[rows, col])))
        if variance <= 0.0:
            variance = float(np.sum(_positive(median_total[rows, col]))) / exposure
        photon = math.sqrt(variance) / flux
    background = smear = 0.0
    if noise.background_cov is not None or noise.background_err is not None:
        background = error(0.0, flux_err=None, smear_err=None)
    if noise.smear_err is not None:
        smear = error(0.0, flux_err=None, **no_background)
    # With FLUX_ERR the full noise model is used, which also has the covariances between the parts.
    total = math.hypot(photon, background, smear)
    if noise.flux_err is not None:
        total = error(total)
    return {
        "photon_err_rel": photon,
        "bkg_err_rel": background,
        "smear_err_rel": smear,
        "total_model_err_rel": total,
    }


# ------------------------------------------------------------------------ all the columns


def build_superpixel_units(
    flux_view: np.ndarray | Cube,
    *,
    good_cadence_mask: np.ndarray,
    halo_pixel_mask: np.ndarray,
    tpf_obj: Any | None = None,
    background: Cube | None = None,
    noise: NoiseData | None = None,
    bkgsub: bool = True,
    dt_days: float = 120.0 / 86400.0,
    sky_level: float | None = None,
    full_well_rate: float | None = None,
    pos_corr: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
    pixel_quality_2d: np.ndarray | None = None,
    use_edge_columns: bool = False,
) -> tuple[SuperpixelReport, np.ndarray, np.ndarray, np.ndarray]:
    """Look at every column that the target saturates, and decide which can be summed.

    Args:
        flux_view: ``(cadence, row, column)`` flux with the background subtracted.
        good_cadence_mask, halo_pixel_mask: What the masking left.
        tpf_obj: Target pixel file, for the times, the full well and the CCD row.
        background: The background that was subtracted, or else its level ``sky_level``.
        noise: Uncertainties, with the detector's ``shot_var`` if that is known.
        bkgsub: Whether the background was subtracted (it must be, for a target pixel file).
        dt_days: Time between cadences.
        full_well_rate: Overrides the full-well rate of a pixel (e-/s).
        pos_corr: Pointing offsets along columns and rows.
        pixel_quality_2d: :class:`~halophot.PixelQuality` bits of every pixel.
        use_edge_columns: Also sum the columns that lose charge at the edge
            (``superpixels="all"``).

    Returns:
        The report; the halo pixels without the offered columns; and two masks of cadences to
        drop: those where charge may have left a sum, and those where a sum is not finite.
    """
    mode = "all" if use_edge_columns else "contained"
    if not bkgsub and (tpf_obj is not None or background is not None):
        raise ValueError(
            f"superpixels={mode!r} requires a background-subtracted FLUX (BKGSUB=True): "
            "the coherent background variance of a column sum is only propagated for "
            "background-subtracted input."
        )
    flux = flux_view if isinstance(flux_view, Cube) else Cube(np.asarray(flux_view))
    n_cad, ny, nx = flux.shape
    good_mask = np.asarray(good_cadence_mask, dtype=bool)
    if good_mask.shape != (n_cad,):
        raise ValueError(f"good_cadence_mask shape {good_mask.shape} does not match ({n_cad},).")
    good = np.flatnonzero(good_mask)
    if good.size == 0:
        raise ValueError("good_cadence_mask contains no valid cadences.")
    halo = np.array(halo_pixel_mask, dtype=bool)
    if halo.shape != (ny, nx):
        raise ValueError(f"halo_pixel_mask shape {halo.shape} does not match {(ny, nx)}.")
    if noise is None:
        noise = NoiseData(n_cad)
    if pixel_quality_2d is None:
        pixel_quality_2d = np.zeros((ny, nx), dtype=np.uint16)

    pixels = _Pixels(flux, background, float(sky_level or 0.0))
    images = _make_images(pixels, good)
    full_well, source = resolve_full_well_rate(
        tpf_obj, images.high, config_full_well=full_well_rate
    )
    levels = _Levels(SAT_WELL_FRACTION * full_well, TRAIL_LOW_WELL_FRACTION * full_well)
    first_row = resolve_ccd_row_origin(tpf_obj)
    stamp_flux = float(np.sum(_positive(images.median_net)))
    flagged = (np.asarray(pixel_quality_2d) & np.uint16(_BAD_PIXELS)) != 0
    consecutive = _consecutive(_times_of(tpf_obj, good, n_cad, dt_days))
    pointing = [at_cadences(p, good, n_cad) for p in pos_corr]

    columns = {
        col: _look_at_column(images, col, levels, first_row)
        for col in _target_columns(images.high >= levels.saturated, images.median_net).tolist()
    }
    # A column that runs off one end is summed from the star's row to the other end.
    one_end = any(c.open_below != c.open_above for c in columns.values())
    star_row = _star_row(columns.values()) if use_edge_columns and one_end else None
    responses: list[tuple[float, float]] = []  # of the halves of the long contained columns

    units: list[SuperpixelUnit] = []
    not_finite, not_valid = np.zeros(good.size, dtype=bool), np.zeros(good.size, dtype=bool)
    # Columns that run off an end come last: their rows depend on what the others show.
    for col in sorted(columns, key=lambda c: columns[c].open_below or columns[c].open_above):
        envelope, halves, open_below, open_above, ccd_edge, at_edge = columns[col]
        lossy = use_edge_columns and at_edge  # summed although some charge may be lost
        cut = lossy and open_below != open_above and star_row is not None
        if cut:
            envelope = _from_star_row(envelope, open_below, star_row, responses)
            halves = (envelope, envelope)  # one fixed range of rows

        whole, other = _column_sums(pixels, good, col, envelope, halves, levels)
        if lossy:  # charge may be lost in any cadence, so every finite sum is used
            whole, other = (x._replace(valid=x.finite) for x in (whole, other))
        valid = whole.valid if lossy else whole.valid & other.valid
        valid_fraction = float(np.mean(valid))
        flux_mean = float(np.mean(whole.flux[whole.finite])) if np.any(whole.finite) else np.nan
        norm = abs(flux_mean) if abs(flux_mean) > 1e-30 else 1.0
        exposure = exposure_seconds(dt_days, 1.0)
        errors = _predicted_errors(noise, good, envelope, col, norm, images.median_total, exposure)
        series = whole.flux / norm
        scatter, photon = _step_scatter(series, consecutive), errors["photon_err_rel"]
        over_photon = scatter / photon if photon > 0.0 else float("nan")
        # The first rule that applies is the one reported.
        rules = {
            "ccd_edge": ccd_edge and not lossy,
            "edge": at_edge and not lossy,
            "both_ends": lossy and open_below and open_above,
            "pinned": lossy and over_photon < 1.0,  # no signal
            "no_star_row": lossy and star_row is None and (open_below or open_above),
            "multiple_runs": envelope.n_runs > 1,
            "pixel_quality": bool(np.any(flagged[envelope.lo : envelope.hi + 1, col])),
            "too_few_finite_cadences": np.mean(whole.finite) < MIN_FINITE_CADENCE_FRACTION,
            "invalid_cadence_fraction": not lossy
            and 1.0 - valid_fraction > MAX_INVALID_CADENCE_FRACTION,
            "non_positive_flux": not flux_mean > 0.0,
        }
        reason = next((name for name, applies in rules.items() if applies), "")
        if not reason:
            halo[:, col] = False
            not_finite |= ~whole.finite
            not_valid |= whole.finite & ~valid
        rows_long = envelope.core_hi - envelope.core_lo + 1
        if not reason and not at_edge and star_row is not None and rows_long >= RESPONSE_MIN_ROWS:
            if envelope.core_lo <= star_row <= envelope.core_hi:
                pair = _half_responses(
                    flux, good, col, envelope, star_row, whole.flux, pointing[1]
                )
                if np.all(np.isfinite(pair)):
                    responses.append(pair)

        raw, fast = zip(
            *(_pointing_correlations(series, p, dt_days) for p in pointing), strict=True
        )
        leak, leak_mad = _median_and_mad(whole.leak[whole.valid])
        oos_leak, oos_leak_mad = _median_and_mad(other.leak[other.valid])
        units.append(
            SuperpixelUnit(
                col=col,
                row_lo=envelope.lo,
                row_hi=envelope.hi,
                core_lo=envelope.core_lo,
                core_hi=envelope.core_hi,
                n_rows=envelope.hi - envelope.lo + 1,
                n_runs=envelope.n_runs,
                classification="EDGE" if at_edge else "CONTAINED",
                reaches_ccd_edge=ccd_edge,
                offered=not reason,
                drop_reason=reason,
                mean_flux_e_per_s=flux_mean,
                flux_fraction=flux_mean / stamp_flux
                if np.isfinite(flux_mean) and stamp_flux > 0.0
                else 0.0,
                valid_cadence_fraction=valid_fraction,
                oos_valid_cadence_fraction=float(np.mean(other.valid)),
                leak_fraction_median=leak,
                leak_fraction_mad=leak_mad,
                oos_leak_fraction_median=oos_leak,
                oos_leak_fraction_mad=oos_leak_mad,
                sigma_hf_rel=scatter,
                sigma_hf_over_photon=over_photon,
                pos_corr1_r_raw=raw[0],
                pos_corr2_r_raw=raw[1],
                pos_corr1_r_hp=fast[0],
                pos_corr2_r_hp=fast[1],
                from_star_row=cut,
                **errors,
            )
        )
    units.sort(key=lambda unit: unit.col)

    several = [unit.col for unit in units if unit.drop_reason == "multiple_runs"]
    if several:
        warn_user(f"Skipping saturated column(s) {several} with multiple saturated runs.")

    offered = [unit for unit in units if unit.offered]
    n_lossy = sum(unit.classification == "EDGE" for unit in offered)

    invalid, glitch = np.zeros(n_cad, dtype=bool), np.zeros(n_cad, dtype=bool)
    # A cadence is lost if a sum is not finite (glitch) or charge may have left it (invalid).
    glitch[good[not_finite]] = True
    invalid[good[not_valid & ~not_finite]] = True
    edge = [unit for unit in units if unit.classification == "EDGE"]
    left_out = [unit for unit in edge if not unit.offered]
    n_contained = len(offered) - n_lossy
    halo_flux = float(np.sum(_positive(np.where(halo, images.median_net, 0.0))))
    report = SuperpixelReport(
        mode=mode,
        full_well_rate_e_per_s=full_well,
        full_well_source=source,
        sat_rate_e_per_s=levels.saturated,
        low_rate_e_per_s=levels.low,
        ccd_row0=first_row,
        units=tuple(units),
        n_saturated_cols=len(units),
        n_contained_offered=n_contained,
        n_contained_dropped=len(units) - len(edge) - n_contained,
        n_edge_cols=len(edge),
        n_ccd_edge_cols=sum(unit.reaches_ccd_edge for unit in units),
        n_halo_pixels=int(np.sum(halo)),
        n_good_cadences_before=int(good.size),
        n_invalid_cadences_dropped=int(np.sum(invalid)),
        n_glitch_cadences_dropped=int(np.sum(glitch)),
        stamp_flux_e_per_s=stamp_flux,
        contained_flux_fraction=float(sum(max(u.flux_fraction, 0.0) for u in offered)),
        edge_flux_fraction=float(sum(max(u.flux_fraction, 0.0) for u in left_out)),
        halo_flux_fraction=halo_flux / stamp_flux if stamp_flux > 0.0 else 0.0,
        n_response_cols=len(responses),
    )
    if any(unit.from_star_row for unit in offered):
        report = dataclasses.replace(report, gain_method="assumed_star_row")
    return report, halo, invalid, glitch


def _times_of(tpf: Any | None, good: np.ndarray, n_cad: int, dt_days: float) -> np.ndarray:
    """Times of the cadences ``good``, from the file or else evenly spaced."""
    times = tpf_attribute(tpf, "time")
    if times is not None:
        times = np.asarray(getattr(times, "value", times), dtype=np.float64)
        if times.shape == (n_cad,):
            return times[good]
    return good.astype(np.float64) * float(dt_days)


def at_cadences(series: np.ndarray | None, cadences: np.ndarray, n_cad: int) -> np.ndarray | None:
    """``series[cadences]``, or ``None`` if there is no value for each of ``n_cad`` cadences."""
    if series is None or np.shape(series) != (n_cad,):
        return None
    return np.asarray(series, dtype=np.float64)[cadences]


def unit_series(
    flux: Cube, units: tuple[SuperpixelUnit, ...], cadences: np.ndarray
) -> Iterator[np.ndarray]:
    """The column sum of each unit in the given cadences."""
    for unit in units:
        yield _row_sum(flux, cadences, unit.col, unit.row_lo, unit.row_hi)


def _row_sum(flux: Cube, cadences: np.ndarray, col: int, lo: int, hi: int) -> np.ndarray:
    """The sum of the rows ``lo`` to ``hi`` (included) of one column, in the given cadences."""
    rows = np.arange(lo, hi + 1)
    total = np.empty(cadences.size)
    for where, values in flux.blocks(cadences, rows, np.full(rows.size, col), BLOCK):
        total[where] = np.sum(values, axis=1)
    return total


# ----------------------------------------------------------------------------- the solver


def flux_shares(design: np.ndarray, weights: np.ndarray, default: np.ndarray) -> np.ndarray:
    """Share of the light curve's mean flux from each row of ``design``.

    ``default`` is returned if the mean flux is not positive.
    """
    mean = np.maximum(np.mean(design, axis=1), 0.0)
    total = float(np.dot(weights, mean))
    return (weights * mean) / total if np.isfinite(total) and total > 0.0 else default.copy()


def _unscaled(weights: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Weights of the original rows, from the weights of the rows divided by ``scales``."""
    weights = weights / scales
    total = float(np.sum(weights))
    ok = np.isfinite(total) and total > 0.0
    return weights / total if ok else np.full_like(weights, np.nan)


def _scaled_start(w_init: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Initial weights of the scaled rows, from those of the original rows."""
    w_init = np.asarray(w_init, dtype=np.float64)
    if w_init.shape != scales.shape:
        raise ValueError(f"w_init_phys must have shape ({scales.size},), got {w_init.shape}.")
    if not np.all(np.isfinite(w_init)) or np.any(w_init < 0.0):
        raise ValueError("w_init_phys must be finite and non-negative.")
    if float(np.sum(w_init)) <= 0.0:
        raise ValueError("w_init_phys must have a positive sum.")
    # A row divided by its mean needs a weight that is larger by the same factor.
    start = w_init * scales
    if float(np.sum(start)) <= 0.0:
        raise ValueError("Scaled initial weights must have a positive sum.")
    return start / float(np.sum(start))


def solve_in_contribution_space(
    design_active: np.ndarray,
    times_active: np.ndarray,
    *,
    w_init_phys: np.ndarray | None = None,
    config: OptimConfig | None = None,
) -> tuple[HaloFitResult, np.ndarray]:
    """:func:`~halophot.optimise.fit_weights` for rows of very different brightness.

    A column sum can be 10^4 times brighter than a halo pixel. The rows of ``design_active``
    are therefore divided by their means before the fit, so that the solver works with shares
    of the flux, and the weights are converted back afterwards. The smoothing ``epsilon`` is
    adjusted so that the function that is minimised stays the same.

    Returns the fit, in terms of the original rows, and each row's share of the flux.
    """
    design = np.asarray(design_active, dtype=np.float64)
    if design.ndim != 2 or design.shape[0] < 1 or design.shape[1] < 2:
        raise ValueError(
            f"design_active must be 2D (K + M, N_act) with >= 1 feature and >= 2 cadences, "
            f"got shape {design.shape}."
        )
    if not np.all(np.isfinite(design)):
        raise ValueError("design_active contains non-finite values.")
    times = np.asarray(times_active, dtype=np.float64)
    if times.shape != (design.shape[1],):
        raise ValueError(f"times_active shape {times.shape} does not match ({design.shape[1]},).")
    config = config or OptimConfig()

    mean = np.mean(design, axis=1)
    rms = np.sqrt(np.mean(np.square(design), axis=1))
    scales = np.where(mean > 0.0, mean, np.maximum(rms, 1e-12))
    scaled = design / scales[:, None]

    name, _ = resolve_objective(config.objective)

    def smoothing(rows: np.ndarray, epsilon: float) -> float:
        return _compute_charbonnier_eps_eff(
            rows,
            times,
            typical_step(times),
            obj_name=name,
            lag=int(config.lag),
            epsilon=epsilon,
            gap_tol=float(config.gap_tol),
        )

    # The smoothing is epsilon times the typical step of the starting light curve, and scaling the
    # rows changes that light curve. So find the epsilon that gives the smoothing of the original
    # rows.
    wanted, per_epsilon = smoothing(design, float(config.epsilon)), smoothing(scaled, 1.0)
    epsilon = float(config.epsilon)
    if wanted > 0.0 and per_epsilon > 0.0:
        epsilon = float(wanted / max(per_epsilon, 1e-30))
    fit = fit_weights(
        scaled,
        times,
        w_init=None if w_init_phys is None else _scaled_start(w_init_phys, scales),
        config=dataclasses.replace(config, epsilon=epsilon),
    )

    weights = _unscaled(fit.weights, scales)
    raw_flux = weights @ design
    use = fit.inlier_mask if np.any(fit.inlier_mask) else slice(None)
    weight_std, jackknife = fit.weight_std, None
    if fit.jackknife_weights is not None:
        jackknife = np.array([_unscaled(row, scales) for row in fit.jackknife_weights])
        weight_std = _equal_blocks_std(jackknife)
    converted = dataclasses.replace(
        fit,
        weights=weights,
        raw_flux=raw_flux,
        norm_flux=raw_flux / mean_or_one(raw_flux[use]),
        weight_std=weight_std,
        jackknife_weights=jackknife,
    )
    return converted, flux_shares(design, weights, default=fit.weights)


def _equal_blocks_std(jackknife: np.ndarray) -> np.ndarray:
    """Delete-one jackknife standard deviation of the weights, over the fits that worked."""
    worked = jackknife[np.all(np.isfinite(jackknife), axis=1)]
    n = worked.shape[0]
    if n < 2:
        return np.full(jackknife.shape[1], np.nan)
    spread = np.sum(np.square(worked - np.mean(worked, axis=0)), axis=0)
    return np.sqrt(((n - 1.0) / float(n)) * spread)


# ------------------------------------------------------------------------ after the fit


def _out_of_sample_scatter(
    design: np.ndarray, times: np.ndarray, config: OptimConfig
) -> tuple[float, float]:
    """Scatter of each half of the light curve, with weights fitted to the other half."""
    half = times.size // 2
    halves = slice(0, half), slice(half, None)
    config = dataclasses.replace(config, compute_uncertainty=False, sigclip=False)
    scatter = []
    for fitted, tested in (halves, halves[::-1]):
        fit, _ = solve_in_contribution_space(design[:, fitted], times[fitted], config=config)
        flux = fit.weights @ design[:, tested]
        flux = flux / mean_or_one(flux)
        scatter.append(_step_scatter(flux, _consecutive(times[tested])))
    return scatter[0], scatter[1]


def _gain_error(units: list[SuperpixelUnit], *, measured: bool) -> float:
    """Approximate error of the gain from the columns summed from the star's row, and warn.

    It is NaN if no such column is used. ``measured`` says whether the two halves of a trail
    could be compared on contained columns.
    """
    cut = [unit for unit in units if unit.offered and unit.from_star_row]
    if not cut:
        return float("nan")
    per_share = GAIN_ERROR_PER_SHARE if measured else GAIN_ERROR_PER_SHARE_UNMEASURED
    error = per_share * sum(abs(unit.flux_contribution) for unit in cut)
    warn_user(
        f"Column(s) {[unit.col for unit in cut]} run off the edge of the stamp or CCD, so each is "
        "summed from the star's row to the end that is on the stamp. Amplitudes have an extra "
        f"error of about {100.0 * error:.2g}% from this (SPGAINER)."
    )
    return error


def finalize_superpixel_report(
    report: SuperpixelReport,
    *,
    design: np.ndarray,
    times: np.ndarray,
    weights: np.ndarray,
    shares: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    config: OptimConfig,
    pos_corr: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
    dt_days: float = 120.0 / 86400.0,
) -> SuperpixelReport:
    """Add what the fit found to the ``report``.

    Args:
        design: The fitted series: the offered columns, then the halo pixels.
        times: Times of the fitted cadences, as for ``flux``, ``flux_err`` and ``pos_corr``.
        weights, shares: Weight, and share of the flux, of each row of ``design``.
        flux, flux_err: The light curve and its predicted error, divided by the mean flux.
        config: Solver options, for two more fits to half the light curve each.
        pos_corr: Pointing offsets.
        dt_days: Time between cadences.
    """
    units, n_offered = [], 0
    for unit in report.units:
        if unit.offered:
            unit = dataclasses.replace(
                unit,
                raw_weight=float(weights[n_offered]),
                flux_contribution=float(shares[n_offered]),
            )
            n_offered += 1
        units.append(unit)
    gain_error = _gain_error(units, measured=report.n_response_cols > 0)

    halo = design[n_offered:]
    halo_flux = float(np.sum(np.maximum(np.median(halo, axis=1), 0.0)))
    scatter = _step_scatter(flux, _consecutive(times))
    predicted = _median_or(flux_err, float("nan"))
    (raw1, fast1), (raw2, fast2) = (_pointing_correlations(flux, p, dt_days) for p in pos_corr)
    out_of_sample = (float("nan"), float("nan"))
    if n_offered >= 1 and times.size >= 20:
        out_of_sample = _out_of_sample_scatter(design, times, config)
    return dataclasses.replace(
        report,
        units=tuple(units),
        gain_error=gain_error,
        n_halo_pixels=int(halo.shape[0]),
        halo_flux_fraction=halo_flux / report.stamp_flux_e_per_s
        if report.stamp_flux_e_per_s > 0.0
        else 0.0,
        contained_weight_contribution=float(np.sum(shares[:n_offered])),
        halo_weight_contribution=float(np.sum(shares[n_offered:])),
        lc_sigma_hf_rel=scatter,
        lc_model_err_rel=predicted,
        scatter_factor=scatter / predicted if predicted > 0.0 else float("nan"),
        half1_to_half2_oos_sigma_hf_rel=out_of_sample[0],
        half2_to_half1_oos_sigma_hf_rel=out_of_sample[1],
        lc_pos_corr1_r_raw=raw1,
        lc_pos_corr2_r_raw=raw2,
        lc_pos_corr1_r_hp=fast1,
        lc_pos_corr2_r_hp=fast2,
    )
