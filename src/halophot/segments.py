"""Splitting an observation at given times, and joining the light curves of the parts.

Each part gets its own weights, so the parts need a common flux scale before they are joined.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import astropy.units as u
import lightkurve as lk
import numpy as np

from ._contract import read_bkgsub_state
from .config import MaskConfig
from .noise import BLOCK
from .observation import MAX_POINTING_OFFSET_PIX, Cube, detector_for, nan_reduce
from .output import SOLVER_CARDS, HaloLightCurve
from .stamp import Stamp
from .superpixel_report import SUPERPIXEL_CARDS

#: Worst first, to pick which segment's solver cards describe a joined light curve.
_EXIT_SEVERITY: tuple[str, ...] = (
    "failed",
    "maxiter",
    "line_search",
    "stagnation",
    "kkt",
    "lp_optimal",
)


def split_cadences(
    times: np.ndarray, split_times: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, list[slice]]:
    """The sorted split times, and the cadences of each part."""
    splits = np.sort(np.asarray(split_times, dtype=np.float64).ravel())
    if splits.size < 1 or not np.all(np.isfinite(splits)):
        raise ValueError("split_times must contain at least one finite timestamp.")
    first, last = float(np.nanmin(times)), float(np.nanmax(times))
    if splits[0] <= first or splits[-1] >= last:
        raise ValueError(
            f"All split_times {splits.tolist()} must lie strictly inside ({first}, {last}), the "
            "first and last time of the data. Give them in the same time system (such as BTJD)."
        )
    starts = [int(np.flatnonzero(np.isfinite(times) & (times > split))[0]) for split in splits]
    if starts[0] <= 0 or starts[-1] >= times.size:
        raise ValueError(f"split_times map to boundary indices {starts} outside (0, {times.size}).")
    if len(set(starts)) != len(starts):
        raise ValueError(f"split_times map to duplicate cadence indices {starts}.")
    edges = [None, *starts, None]
    return splits, [slice(*pair) for pair in zip(edges[:-1], edges[1:], strict=True)]


# ----------------------------------------------------------------- a common flux scale


def _steady_cadences(stamp: Stamp) -> np.ndarray:
    """Numbers of the cadences with a time, and pointing within 5 pixels of the median."""
    timed = np.isfinite(stamp.times)
    if all(x is not None and x.shape == timed.shape for x in stamp.pointing):
        x, y = stamp.pointing
        known = timed & np.isfinite(x) & np.isfinite(y)
        if np.sum(known) >= 0.8 * np.sum(timed):
            offset = np.hypot(x - np.nanmedian(x[timed]), y - np.nanmedian(y[timed]))
            steady = known & (offset < MAX_POINTING_OFFSET_PIX)
            if np.any(steady):
                return np.flatnonzero(steady)
    return np.flatnonzero(timed)


def _saturation_level(stamp: Stamp, cadences: np.ndarray, config: MaskConfig) -> float:
    """Flux above which a pixel is left out of the reference image."""
    if config.auto_sat_level is not None:
        level = float(config.auto_sat_level)
        return level if level > 0.0 else np.inf
    if config.thresh is None or config.thresh < 0.0:
        return detector_for(stamp.mission).saturation_rate
    maximum = -np.inf
    for _, frames in stamp.flux.blocks(cadences, size=BLOCK):
        maximum = max(maximum, float(np.max(frames, where=np.isfinite(frames), initial=-np.inf)))
    return float(config.thresh) * maximum if np.isfinite(maximum) else np.inf


def _reference_image(stamp: Stamp, config: MaskConfig) -> np.ndarray:
    """Median image of the whole observation, without saturated samples.

    Saturated pixels are kept if saturated columns are summed.
    """
    cadences = _steady_cadences(stamp)
    level = _saturation_level(stamp, cadences, config)
    sky: Cube | None = None
    if stamp.tpf is not None and read_bkgsub_state(stamp.tpf, warn_legacy_mundey=False):
        sky = stamp.background
    _, ny, nx = stamp.flux.shape
    image, cols = np.zeros((ny, nx)), np.arange(nx)
    for row in range(ny):
        rows = np.full(nx, row)
        values = stamp.flux.read(cadences, rows, cols)
        if config.superpixels == "none" and np.isfinite(level):
            total = values
            if sky is not None:
                sky_values = sky.read(cadences, rows, cols)
                total = np.where(np.isfinite(sky_values), values + sky_values, values)
            values = np.where(total >= level, np.nan, values)
        median = nan_reduce(np.nanmedian, values)
        image[row] = np.where(np.isnan(median), 0.0, median)
    return image


def match_flux_scales(
    stamp: Stamp, segments: list[HaloLightCurve], config: MaskConfig
) -> tuple[list[HaloLightCurve], list[float]]:
    """Scale each part so that its weights give all parts the same median flux.

    Returns the scaled light curves and the factors.
    """
    image = _reference_image(stamp, config)
    # What the weights of each part give on one and the same image.
    levels = [float(np.sum(segment.meta["WEIGHTMAP"] * image)) for segment in segments]
    usable = [np.isfinite(level) and level > 1e-30 for level in levels]
    if not any(usable):
        return segments, [1.0] * len(segments)
    target = float(np.mean([level for level, ok in zip(levels, usable, strict=True) if ok]))
    scales = [target / level if ok else 1.0 for level, ok in zip(levels, usable, strict=True)]
    scaled = []
    for segment, scale, ok in zip(segments, scales, usable, strict=True):
        segment = segment.copy()
        if ok:
            segment.flux = segment.flux * scale
            segment.flux_err = segment.flux_err * scale
            if "flux_err_empirical" in segment.colnames:
                segment["flux_err_empirical"] = segment["flux_err_empirical"] * scale
        scaled.append(segment)
    return scaled, scales


# --------------------------------------------------------------------------- joining them


def _solver_cards(segments: list[HaloLightCurve]) -> dict[str, Any]:
    """Solver cards for a joined light curve: those of its least-converged segment.

    ``HALOCONV`` is true only if every segment converged, ``HALONSEG`` counts
    the segments and ``NCRPIX`` is their total. The other cards are copied from
    the segment with the worst exit reason (ties broken by the larger ratio of
    KKT gap to tolerance), so a poor segment cannot hide behind a good one.
    """

    def badness(meta: Mapping[str, Any]) -> tuple[int, float]:
        reason = str(meta["HALOEXIT"])
        rank = _EXIT_SEVERITY.index(reason) if reason in _EXIT_SEVERITY else 0
        tolerance = float(meta.get("HALOKTOL", 0.0) or 0.0)
        gap = float(meta.get("HALOKKT", 0.0) or 0.0)
        # max() then finds the worst exit reason and, among equals, the largest gap.
        return -rank, gap / tolerance if tolerance > 0.0 else 0.0

    metas = [segment.meta for segment in segments]
    worst = max(metas, key=badness)
    cards = {key: worst[key] for key in SOLVER_CARDS if key in worst}
    cards["HALOCONV"] = all(bool(meta["HALOCONV"]) for meta in metas)
    cards["HALONSEG"] = len(segments)
    if any("NCRPIX" in meta for meta in metas):
        cards["NCRPIX"] = sum(int(meta.get("NCRPIX", 0)) for meta in metas)
    return cards


def _superpixel_cards(segments: list[HaloLightCurve]) -> dict[str, Any]:
    """``SP*`` cards for a joined light curve: the first segment's, with the largest errors."""
    metas = [segment.meta for segment in segments]
    cards = {key: metas[0][key] for key in SUPERPIXEL_CARDS if key in metas[0]}
    for key in ("SPSIGHF", "SPSIGPH", "SPOOS12", "SPOOS21"):
        values = [float(meta[key]) for meta in metas if np.isfinite(meta.get(key, np.nan))]
        if values:
            cards[key] = max(values)
    if "SPSIGHF" in cards and cards.get("SPSIGPH", 0.0) > 0.0:
        cards["SPSCATF"] = cards["SPSIGHF"] / cards["SPSIGPH"]
    cards["SPNINV"] = sum(int(meta["SPNINV"]) for meta in metas)
    # One part with a column summed from the star's row gives the whole light curve its error.
    if any(meta.get("SPGAINM") == "assumed_star_row" for meta in metas):
        cards["SPGAINM"] = "assumed_star_row"
    errors = [float(meta["SPGAINER"]) for meta in metas if "SPGAINER" in meta]
    if errors:
        cards["SPGAINER"] = max(errors)
    return cards


def join_segments(
    segments: list[HaloLightCurve], split_times: np.ndarray, scales: list[float] | None
) -> HaloLightCurve:
    """One light curve out of several, with one weight map per segment in ``meta``."""
    joined = lk.LightCurveCollection([s.copy() for s in segments]).stitch(corrector_func=None)
    if not isinstance(joined, HaloLightCurve):
        joined.__class__ = type(segments[0])
    # stitch() loses the units and types of the columns that lightkurve does not know.
    for name in ("inlier_mask", "halo_quality", "flux_err_empirical"):
        if name in segments[0].colnames:
            columns = [segment[name] for segment in segments]
            values = np.concatenate([np.asarray(getattr(c, "value", c)) for c in columns])
            unit = getattr(columns[0], "unit", None)
            has_unit = unit is not None and unit != u.dimensionless_unscaled
            joined[name] = u.Quantity(values, unit=unit) if has_unit else values

    joined.meta = {key: v for key, v in joined.meta.items() if key not in SOLVER_CARDS}
    for name in ("WEIGHTMAP", "WEIGHTMAP_ERR"):
        maps = [segment.meta[name] for segment in segments if name in segment.meta]
        if maps:
            joined.meta[name] = np.stack(maps)
    joined.meta["SPLIT_TIMES"] = split_times.tolist()
    if scales is not None:
        joined.meta["SEGMENT_SCALES"] = scales
    joined.meta |= _solver_cards(segments)
    if "SPMODE" in segments[0].meta:
        joined.meta |= _superpixel_cards(segments)
        joined.meta["SUPERPIXEL_SEGMENT_REPORTS"] = tuple(
            segment.meta["SUPERPIXEL_REPORT"] for segment in segments
        )
        del joined.meta["SUPERPIXEL_REPORT"]
    return joined
