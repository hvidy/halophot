"""The sky background: its level, the pixels that hold nothing else, and scattered light.

* :func:`_sky_level` gives the sky brightness that sets how far out the halo is usable.
* :func:`sky_only_pixels` finds background-subtracted pixels with no measurable starlight.
* :func:`glare_cadences` finds the cadences spoiled by scattered Earthlight.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ._contract import PixelQuality
from .observation import (
    BLOCK_CADENCES,
    Cube,
    Observation,
    nan_reduce,
    noise_from_steps,
    robust_sigma,
)

# ------------------------------------------------------------------------------- level

_LEVEL_MAX_CADENCES = 2048  # cadences sampled for the sky level
_LEVEL_QUIET_SIGMA = 3.0  # cadences within this many robust sigma of the median are "quiet"


def _sky_level(
    background: np.ndarray | None, cadences: np.ndarray, scale: float, configured: float | None
) -> tuple[float, int, str]:
    """Sky level (e-/s per pixel) as ``(value, n_quiet_cadences, source)``.

    From ``FLUX_BKG`` when present: the spatial median of each sampled cadence, then the
    median over the *quiet* cadences, those within 3 robust sigma of the median, which leaves
    out scattered light. Otherwise the configured ``sky_level`` (``n_quiet_cadences`` is 0).
    """
    if background is not None and cadences.size:
        cube = Cube(background, scale)
        sampled = cadences[:: max(1, cadences.size // _LEVEL_MAX_CADENCES)]
        series = np.concatenate(
            [
                nan_reduce(np.nanmedian, _infinite_to_nan(frames).reshape(len(frames), -1).T)
                for _, frames in cube.blocks(sampled, size=256)
            ]
        )
        series = series[np.isfinite(series)]
        if series.size:
            centre = float(np.median(series))
            deviation = np.abs(series - centre)
            # 1.4826 times the median deviation is one standard deviation of Gaussian noise.
            spread = max(1.4826 * float(np.median(deviation)), 1e-6 * abs(centre))
            quiet = series[deviation <= _LEVEL_QUIET_SIGMA * spread]
            if quiet.size and float(np.median(quiet)) > 0.0:
                return float(np.median(quiet)), int(quiet.size), "FLUX_BKG quiet-cadence median"
    if configured is not None and float(configured) > 0.0:
        return float(configured), 0, "sky_level argument"
    raise ValueError(
        "Choosing the pixels that hold enough halo light needs the sky level, which a target "
        "pixel file gives in its FLUX_BKG column (with a positive median). Pass sky_level= in "
        "e-/s per pixel, or halo_fraction=None to do without this choice."
    )


def _infinite_to_nan(values: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(values), values, np.nan)


# ------------------------------------------------------------------- pixels with only sky

_SKY_PIXEL_BLOCK = 512
#: Cap on the effective integration, in 2-minute cadences (30 h). Without it a tiny constant
#: residual of the background fit would count as starlight in a long observation.
_SKY_MAX_2MIN_CADENCES = 900.0


def _looks_like_sky(series: np.ndarray, steps: np.ndarray, exposure_s: float) -> np.ndarray:
    """Columns of ``series`` whose median is not significantly above zero.

    ``steps`` holds differences of neighbouring samples, which measure the white noise.
    """
    to_2min = math.sqrt(exposure_s / 120.0)
    n_finite = np.sum(np.isfinite(series), axis=0)
    median = nan_reduce(np.nanmedian, series)
    # The noise as it would be in a 2-minute exposure, so the rule is the same for every cadence.
    noise = noise_from_steps(steps) * to_2min
    # Without neighbouring samples: median deviation / 0.6745, one sigma of Gaussian noise.
    scatter = nan_reduce(np.nanmedian, np.abs(series - median)) / 0.67448975
    noise = np.where(noise > 0.0, noise, scatter * to_2min)
    # Standard error of the median of n samples: sqrt(pi / 2n) sigma.
    error = np.sqrt(np.pi / (2.0 * np.maximum(n_finite, 1))) * (noise / to_2min)
    # The limit of 3.5 errors is never taken below that of a 30-hour observation.
    smallest_error = 3.5 * math.sqrt(math.pi / (2.0 * _SKY_MAX_2MIN_CADENCES)) * noise
    faint = np.where(noise > 0.0, median < np.maximum(3.5 * error, smallest_error), median <= 0.0)
    return (n_finite > 0) & np.isfinite(median) & faint


def sky_only_pixels(
    flux: Cube, cadences: np.ndarray, candidates: np.ndarray, exposure_s: float
) -> np.ndarray:
    """Candidate pixels of a background-subtracted cube that hold no measurable starlight.

    A pixel is sky if its median flux is below 3.5 times its error. The noise is scaled to
    2-minute exposures, so 20-s, 2-min and 30-min data select the same pixels.
    """
    out = np.zeros(candidates.shape, dtype=bool)
    if cadences.size < 20 or not np.any(candidates):
        return out
    rows, cols = np.nonzero(candidates)

    # Neighbouring pairs of cadences: all of them, or an even sample in a long series.
    n_pairs = max(1024, math.ceil(0.5 * _SKY_MAX_2MIN_CADENCES * 120.0 / exposure_s))
    sampling = cadences.size > 2 * n_pairs
    if sampling:
        first = np.linspace(0, cadences.size - 2, n_pairs, dtype=int)
        sampled, place = np.unique(np.concatenate([first, first + 1]), return_inverse=True)
        first, second = place[:n_pairs], place[n_pairs:]
        sampled = cadences[sampled]
    else:
        sampled = cadences
        first = np.arange(cadences.size - 1)
        second = first + 1
    adjacent = sampled[second] - sampled[first] == 1
    if np.any(adjacent):
        first, second = first[adjacent], second[adjacent]

    for start in range(0, rows.size, _SKY_PIXEL_BLOCK):
        r, c = rows[start : start + _SKY_PIXEL_BLOCK], cols[start : start + _SKY_PIXEL_BLOCK]
        series = flux.read(sampled, r, c)
        is_sky = _looks_like_sky(series, series[second] - series[first], exposure_s)
        if sampling:  # the sample can miss the few finite cadences of a sparse pixel: read it all
            n_finite = np.sum(np.isfinite(series), axis=0)
            for k in np.flatnonzero(n_finite < 128):
                whole = flux.read(cadences, r[[k]], c[[k]])
                finite = np.flatnonzero(np.isfinite(whole[:, 0]))[: 2 * n_pairs]
                steps = np.diff(whole[finite], axis=0)
                next_to = np.diff(cadences[finite]) == 1
                if np.any(next_to):
                    steps = steps[next_to]
                is_sky[k] = _looks_like_sky(whole[finite], steps, exposure_s)[0]
        out[r, c] = is_sky
    return out


# ------------------------------------------------------------------------------- glare

_GLARE_SPREAD_PIXELS = 4096  # pixels sampled for the spread of the sky across the stamp
_GLARE_BLOCK_VALUES = 4_000_000  # about 32 MB of float64 at a time
_GLARE_GAP_REACH = 8  # cadences either side of a data gap that count as "near" it
_GLARE_GAP_DAYS = 0.20
_GLARE_MAX_FRACTION = 0.45  # never let the shoulders grow over more of the data than this


def glare_cadences(
    obs: Observation,
    cadences: np.ndarray,
    pixels: np.ndarray,
    unflagged: np.ndarray,
    mean_image: np.ndarray,
    saturation_rate: float,
) -> np.ndarray:
    """Which of ``cadences`` are spoiled by scattered Earthlight, including the slow rise and fall.

    The sky is measured in ``FLUX_BKG`` when it has been subtracted, else in the pixels
    flagged ``BKG_USED``. Two numbers are followed: the median sky near the target, and its
    spread across the stamp (scattered light has a steep gradient that a flat background
    model cannot remove). With neither source, only the faintest pixels of the stamp are
    watched, for very strong glare. ``pixels`` are the pixels with data and ``unflagged``
    those without a fatal quality flag.
    """
    none = np.zeros(cadences.size, dtype=bool)
    if cadences.size == 0 or not np.any(pixels):
        return none
    subtracted = obs.background_subtracted
    if subtracted and obs.background is None:
        return none
    source = obs.background if subtracted else obs.flux
    sky_pixels = pixels if subtracted else pixels & obs.has_flag(PixelQuality.BKG_USED)
    if not np.any(sky_pixels):
        clean = pixels & unflagged
        return _glare_from_floor(
            obs.flux, cadences, clean if np.any(clean) else pixels, saturation_rate
        )

    near = sky_pixels & _rows_near_target(pixels, mean_image)
    level, spread = _sky_level_and_spread(
        source, cadences, near if np.any(near) else sky_pixels, sky_pixels
    )
    finite = level[np.isfinite(level)]
    if finite.size == 0 or (subtracted and not np.any(finite > 0.0)):
        return none
    quiet_level = float(np.percentile(finite, 5.0))
    if not subtracted and quiet_level >= 0.15 * saturation_rate:
        return none  # these "sky" pixels are full of starlight
    near_gap = _near_data_gap(obs, cadences, pixels)
    return _hysteretic_glare_mask(
        level, spread, near_gap, sat_val=saturation_rate, p05_sky=quiet_level
    )


def _glare_from_floor(
    flux: Cube, cadences: np.ndarray, pixels: np.ndarray, saturation_rate: float
) -> np.ndarray:
    """Cadences whose 10th-percentile pixel is far above its usual level."""
    rows, cols = np.nonzero(pixels)
    floor = np.concatenate(
        [
            nan_reduce(np.nanpercentile, block.T, 10.0)
            for _, block in flux.blocks(cadences, rows, cols)
        ]
    )
    finite = np.isfinite(floor)
    if not np.any(finite):
        return finite
    quiet_level = float(np.percentile(floor[finite], 5.0))
    if quiet_level >= 0.15 * saturation_rate:
        return np.zeros(floor.size, dtype=bool)
    # These pixels hold starlight too, so only a flood of light counts: near half of full well.
    limit = max(0.45 * saturation_rate, quiet_level + 0.30 * saturation_rate)
    return finite & (floor >= limit)


def _rows_near_target(pixels: np.ndarray, mean_image: np.ndarray) -> np.ndarray:
    """Pixels within 20 rows of the brightest one in the mean image."""
    brightness = np.where(pixels & np.isfinite(mean_image), mean_image, -np.inf)
    peak_row = int(np.argmax(np.max(brightness, axis=1)))
    return pixels & (np.abs(np.arange(pixels.shape[0])[:, None] - peak_row) <= 20)


def _sky_level_and_spread(
    source: Cube, cadences: np.ndarray, level_pixels: np.ndarray, spread_pixels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Median over ``level_pixels`` and 5-95% range over ``spread_pixels``, at every cadence."""
    level_rows, level_cols = np.nonzero(level_pixels)
    rows, cols = np.nonzero(spread_pixels)
    stride = max(1, math.ceil(rows.size / _GLARE_SPREAD_PIXELS))
    rows = np.concatenate([level_rows, rows[::stride]])
    cols = np.concatenate([level_cols, cols[::stride]])
    level, spread = np.full(cadences.size, np.nan), np.full(cadences.size, np.nan)
    size = int(np.clip(_GLARE_BLOCK_VALUES // rows.size, 16, BLOCK_CADENCES))
    for where, block in source.blocks(cadences, rows, cols, size=size):
        level[where] = nan_reduce(np.nanmedian, block[:, : level_rows.size].T)
        across = block[:, level_rows.size :]
        finite = np.any(np.isfinite(across), axis=1)
        if np.any(finite):
            low, high = np.nanpercentile(across[finite], [5.0, 95.0], axis=1)
            spread[where][finite] = high - low
    return level, spread


def _near_data_gap(obs: Observation, cadences: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Cadences within 8 of the ends of the series or of a gap in the data.

    A gap is a jump of more than 4 cadences or 0.2 days, or a frame with no finite value in
    a sample of ``pixels``.
    """
    n = cadences.size
    near = np.zeros(n, dtype=bool)
    near[:_GLARE_GAP_REACH] = True
    near[max(n - _GLARE_GAP_REACH, 0) :] = True
    jumps = np.diff(cadences) > 4
    if obs.times is not None:
        with np.errstate(invalid="ignore"):
            jumps |= np.diff(obs.times[cadences]) > _GLARE_GAP_DAYS
    gap = np.zeros(n, dtype=bool)
    gap[:-1] |= jumps
    gap[1:] |= jumps
    rows, cols = np.nonzero(pixels)
    sample = np.linspace(0, rows.size - 1, min(64, rows.size)).astype(np.int64)
    for where, block in obs.flux.blocks(cadences, rows[sample], cols[sample]):
        gap[where] |= ~np.any(np.isfinite(block), axis=1)
    if np.any(gap):
        near |= ndimage.binary_dilation(gap, structure=np.ones(2 * _GLARE_GAP_REACH + 1, bool))
    return near


def _quiet_baseline(values: np.ndarray) -> tuple[float, float]:
    """Median and robust scatter of the quietest 75% of the finite ``values``."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.inf, 0.0
    # Leave out the brightest quarter, so that glare does not raise its own threshold.
    low = finite[finite <= np.percentile(finite, 75.0)]
    median = float(np.median(low))
    return median, robust_sigma(low)


def _hysteretic_glare_mask(
    cad_sky: np.ndarray,
    cad_span: np.ndarray,
    near_gap: np.ndarray,
    *,
    sat_val: float,
    p05_sky: float,
) -> np.ndarray:
    """Find strong glare, then grow each event into its fainter shoulders.

    A *seed* is a cadence whose sky level or spread is far above the quiet baseline; next to a
    data gap, where the core of the event is often already missing, a lower bar is enough.
    Seeds then spread through every contiguous cadence that is still moderately high.
    """
    level_base, level_noise = _quiet_baseline(cad_sky)
    spread_base, spread_noise = _quiet_baseline(cad_span)
    finite = np.isfinite(cad_sky)
    level = np.where(finite, cad_sky, -np.inf)
    spread = np.where(np.isfinite(cad_span), cad_span, -np.inf)

    def level_above(n_sigma: float, saturation_fraction: float) -> np.ndarray:
        return level >= level_base + max(n_sigma * level_noise, saturation_fraction * sat_val)

    def spread_above(n_sigma: float, saturation_fraction: float) -> np.ndarray:
        return spread >= spread_base + max(n_sigma * spread_noise, saturation_fraction * sat_val)

    # Certain glare: a very bright sky, or a steep gradient across the stamp.
    seed = finite & (level >= max(0.20 * sat_val, p05_sky + 0.15 * sat_val))
    seed |= spread_above(15.0, 0.015)
    seed |= near_gap & (level_above(8.0, 0.012) | spread_above(8.0, 0.004))
    # Slightly raised cadences, which count only if they join on to a seed.
    shoulder = finite & (level_above(5.0, 0.006) | spread_above(5.0, 0.0025))
    if not np.any(seed):
        return seed
    grown = ndimage.binary_propagation(seed, mask=shoulder | seed)
    # Growth over so much of the data means that the baseline is wrong: keep the seeds alone.
    if np.mean(grown) > _GLARE_MAX_FRACTION and np.mean(seed) <= _GLARE_MAX_FRACTION:
        return seed
    return grown
