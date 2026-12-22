"""Find cosmic-ray hits in fast cadences, where the spacecraft does not remove them.

A cosmic ray brightens a few pixels in one cadence (sometimes two); a flare or an eclipse
changes all of them together. :func:`cosmic_ray_cadences` picks the few cadences where a hit
dominates the whole stamp, which are dropped. Smaller hits are repaired pixel by pixel in
:func:`~halophot.lightcurve.extract_halo_lightcurve`.
"""

from __future__ import annotations

import math

import numpy as np

from .observation import BLOCK_CADENCES, Observation, noise_from_steps

#: Exposures up to 45 s have no on-board cosmic-ray removal.
FAST_CADENCE_DAYS: float = 45.0 / 86400.0
#: Pairs of neighbouring cadences used to measure the noise of a pixel.
NOISE_PAIRS: int = 2048
#: Values read at once (about 16 MB of ``float64``).
BLOCK_VALUES: int = 2_000_000
_DROP_IMPULSE_FRACTION = 0.01  # drop a cadence only if the hit adds over 1% of the stamp's flux
_DROP_MAX_FRACTION = 0.03  # and never more than 3% of the cadences


def contiguous_steps(
    cadences: np.ndarray, times: np.ndarray | None, dt_days: float | None
) -> np.ndarray:
    """``True`` at ``k`` if ``cadences[k]`` and ``cadences[k + 1]`` follow each other in time.

    With ``times`` the step may be up to 2.5 cadences long; without, up to 2 index steps.
    """
    if cadences.size < 2:
        return np.zeros(0, dtype=bool)
    if times is not None and dt_days is not None and dt_days > 0.0:
        step = np.diff(times[cadences])
        with np.errstate(invalid="ignore"):
            return (step > 0.0) & (step <= 2.5 * dt_days)
    return np.diff(cadences) <= 2


def noise_pairs(contiguous: np.ndarray) -> np.ndarray:
    """At most :data:`NOISE_PAIRS` positions ``k`` where ``k`` and ``k + 1`` are contiguous."""
    pairs = np.flatnonzero(contiguous)
    if pairs.size > NOISE_PAIRS:
        pairs = pairs[np.linspace(0, pairs.size - 1, NOISE_PAIRS).astype(np.int64)]
    return pairs


def _impulse_hits(
    before: np.ndarray, now: np.ndarray, after: np.ndarray, noise: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Which cadences (rows) have a hit, and how much flux (e-/s) it added.

    A hit has at least one pixel above the mean of its neighbours in time by 10 sigma,
    120 e-/s and 25%, while fewer than 25% of the pixels rise by 4 sigma.
    """
    rise = now - 0.5 * (before + after)
    neighbours = np.maximum(np.abs(before), np.abs(after))
    with np.errstate(invalid="ignore"):
        struck = rise > np.maximum(np.maximum(10.0 * noise, 120.0), 0.25 * neighbours)
        rising = rise > 4.0 * noise
    n_finite = np.sum(np.isfinite(rise), axis=1)
    localized = np.sum(rising, axis=1) / np.maximum(n_finite, 1) < 0.25
    hit = np.any(struck, axis=1) & localized
    return hit, np.where(hit, np.sum(np.where(struck, rise, 0.0), axis=1), 0.0)


def _scan_for_hits(
    obs: Observation, cadences: np.ndarray, rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every cadence: was it hit, the flux the hit added, and the summed stamp flux.

    Single hits are tested on three contiguous cadences. A hit split over two cadences is
    tested with the smaller of the two against the cadences on either side.
    """
    flux, n = obs.flux, cadences.size
    hit, impulse, stamp_flux = np.zeros(n, dtype=bool), np.zeros(n), np.full(n, np.nan)
    if n < 4 or rows.size == 0:
        return hit, impulse, stamp_flux
    contiguous = contiguous_steps(cadences, obs.times, obs.dt_days)

    noise = np.zeros(rows.size)
    pairs = noise_pairs(contiguous)
    if pairs.size:
        size = max(1, BLOCK_VALUES // (2 * pairs.size))
        for start in range(0, rows.size, size):
            r, c = rows[start : start + size], cols[start : start + size]
            steps = flux.read(cadences[pairs + 1], r, c) - flux.read(cadences[pairs], r, c)
            noise[start : start + size] = noise_from_steps(steps)
        noise = np.nan_to_num(noise, nan=0.0)

    single, split = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    single[1:-1] = contiguous[:-1] & contiguous[1:]
    split[1:-2] = contiguous[:-2] & contiguous[1:-1] & contiguous[2:]
    size = int(np.clip(BLOCK_VALUES // rows.size, 16, BLOCK_CADENCES))
    for start in range(0, n, size):
        stop = min(start + size, n)
        first = max(start - 1, 0)  # read one cadence before the block and two after it
        block = flux.read(cadences[first : min(stop + 2, n)], rows, cols)
        stamp_flux[start:stop] = np.nansum(block[start - first : stop - first], axis=1)
        t = start - first + np.flatnonzero(single[start:stop])
        if t.size:
            found, added = _impulse_hits(block[t - 1], block[t], block[t + 1], noise)
            hit[t + first] |= found
            impulse[t + first] = np.maximum(impulse[t + first], added)
        t = start - first + np.flatnonzero(split[start:stop])
        if t.size:
            smaller = np.minimum(block[t], block[t + 1])
            found, added = _impulse_hits(block[t - 1], smaller, block[t + 2], noise)
            for struck in (t[found] + first, t[found] + first + 1):
                hit[struck] = True
                impulse[struck] = np.maximum(impulse[struck], added[found])
    return hit, impulse, stamp_flux


def cosmic_ray_cadences(
    obs: Observation, cadences: np.ndarray, rows: np.ndarray, cols: np.ndarray
) -> np.ndarray:
    """Which of ``cadences`` are dominated by a cosmic ray in the pixels ``(rows, cols)``.

    In a large 20-s stamp nearly every frame has a hit somewhere, so dropping them all would
    lose up to 60% of the data. Only hits that add more than 1% of the median stamp flux
    count, and at most the strongest 3% of the cadences.
    """
    hit, impulse, stamp_flux = _scan_for_hits(obs, cadences, rows, cols)
    dominated = np.zeros(cadences.size, dtype=bool)
    finite = stamp_flux[np.isfinite(stamp_flux)]
    typical = float(np.median(finite)) if finite.size else 0.0
    if typical <= 0.0:
        return dominated
    strong = np.flatnonzero(hit & (impulse > _DROP_IMPULSE_FRACTION * typical))
    n_max = math.floor(_DROP_MAX_FRACTION * cadences.size)
    if strong.size > n_max:
        strong = strong[np.argsort(-impulse[strong], kind="stable")[:n_max]]
    dominated[strong] = True
    return dominated
