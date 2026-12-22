"""Find cosmic-ray hits in fast cadences, where the spacecraft does not remove them.

A cosmic ray brightens a few pixels in one cadence (sometimes two); a flare or an eclipse
changes all of them together. In a large stamp nearly every 20-s frame has a hit somewhere, so
hits are treated in two ways:

* :func:`cosmic_ray_cadences` picks the few cadences where a hit dominates the whole stamp.
  The masking drops them.
* :func:`repair_cosmic_rays` mends the other hits pixel by pixel, just before the fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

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


def cosmic_rays_expected(dt_days: float | None, mitigated: bool | None) -> bool:
    """Whether hits are still in the data: a fast cadence, or ``CRMITEN`` is ``False``."""
    fast = dt_days is not None and 0.0 < dt_days <= FAST_CADENCE_DAYS
    return fast or mitigated is False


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


def _struck_pixels(
    before: np.ndarray, now: np.ndarray, after: np.ndarray, noise: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(cadence, pixel)`` samples hit by a cosmic ray, and how far every sample rises (e-/s).

    A hit rises above the mean of its neighbours in time by 10 sigma, 120 e-/s and 25%, while
    fewer than 25% of the pixels rise by 4 sigma. So a flare or an eclipse is never a hit.
    """
    # A steady trend cancels in this difference; a hit of one cadence does not.
    rise = now - 0.5 * (before + after)
    neighbours = np.maximum(np.abs(before), np.abs(after))
    with np.errstate(invalid="ignore"):
        struck = rise > np.maximum(np.maximum(10.0 * noise, 120.0), 0.25 * neighbours)
        rising = rise > 4.0 * noise
    n_finite = np.sum(np.isfinite(rise), axis=1)
    localized = np.sum(rising, axis=1) / np.maximum(n_finite, 1) < 0.25
    return struck & localized[:, None], rise


def _impulse_hits(
    before: np.ndarray, now: np.ndarray, after: np.ndarray, noise: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Which cadences (rows) have a hit, and how much flux (e-/s) it added."""
    struck, rise = _struck_pixels(before, now, after, noise)
    return np.any(struck, axis=1), np.sum(np.where(struck, rise, 0.0), axis=1)


def _single_and_split(contiguous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cadences ``t`` that can be tested for a single hit, and for a hit on ``t`` and ``t + 1``."""
    n = contiguous.size + 1
    single, split = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    single[1:-1] = contiguous[:-1] & contiguous[1:]
    # A pair of cadences needs a neighbour on each side.
    split[1:-2] = contiguous[:-2] & contiguous[1:-1] & contiguous[2:]
    return single, split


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

    single, split = _single_and_split(contiguous)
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

    Dropping every hit could lose up to 60% of the data, so only hits that add more than 1% of
    the median stamp flux count, and at most the strongest 3% of the cadences.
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


# ------------------------------------------------------------------------------- repairs


@dataclass(frozen=True)
class PixelRepairs:
    """The pixel samples that were replaced by a straight line between two cadences.

    Entry ``k`` says that pixel ``pixel[k]`` at cadence ``cadence[k]`` was set to
    ``coef_a[k] * x[src_a[k]] + coef_b[k] * x[src_b[k]]``, where ``x`` is the same pixel. The
    numbers refer to the array that was repaired, or to the full cube after :meth:`in_cube`
    (pixel number ``row * n_columns + column``).
    """

    pixel: np.ndarray
    cadence: np.ndarray
    src_a: np.ndarray
    src_b: np.ndarray
    coef_a: np.ndarray
    coef_b: np.ndarray

    @property
    def count(self) -> int:
        """Number of repaired pixel samples."""
        return int(self.pixel.size)

    def in_cube(
        self, rows: np.ndarray, cols: np.ndarray, cadence_index: np.ndarray, nx: int
    ) -> PixelRepairs:
        """The same repairs, numbered as in the full cube.

        ``rows`` and ``cols`` give the position of each pixel on the stamp, and
        ``cadence_index`` the number of each cadence in the cube.
        """
        return PixelRepairs(
            pixel=rows[self.pixel] * int(nx) + cols[self.pixel],
            cadence=cadence_index[self.cadence],
            src_a=cadence_index[self.src_a],
            src_b=cadence_index[self.src_b],
            coef_a=self.coef_a,
            coef_b=self.coef_b,
        )

    def on_pixels(
        self, rows: np.ndarray, cols: np.ndarray, shape: tuple[int, int]
    ) -> PixelRepairs | None:
        """From full-cube numbers back to positions in ``(rows, cols)``; ``None`` if none is left."""
        position = np.full(shape, -1, dtype=np.int64)
        position[rows, cols] = np.arange(rows.size)
        pixel = position.ravel()[np.asarray(self.pixel, dtype=np.int64)]
        keep = pixel >= 0
        if not np.any(keep):
            return None
        others = (self.cadence, self.src_a, self.src_b, self.coef_a, self.coef_b)
        return PixelRepairs(pixel[keep], *(np.asarray(values)[keep] for values in others))


def _join_repairs(parts: list[PixelRepairs]) -> PixelRepairs:
    """One record out of several (or an empty one)."""
    names = [f.name for f in fields(PixelRepairs)]
    if not parts:
        whole, real = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        return PixelRepairs(whole, whole, whole, whole, real, real)
    return PixelRepairs(*(np.concatenate([getattr(p, name) for p in parts]) for name in names))


def repair_cosmic_rays(pixels: np.ndarray, times: np.ndarray, dt_days: float) -> PixelRepairs:
    """Replace the hits in ``(pixel, cadence)`` fluxes, in place; return what was replaced.

    In a large 20-s stamp a cosmic ray hits some pixel in most frames, so only the pixel that
    was hit is mended, with the straight line between its neighbours in time. The errors and
    centroids of the light curve then use the same :class:`PixelRepairs`.
    """
    n_pixels, n = pixels.shape
    if n < 4 or n_pixels == 0:
        return _join_repairs([])
    contiguous = contiguous_steps(np.arange(n), times, dt_days)
    pairs = noise_pairs(contiguous)
    if pairs.size == 0:
        return _join_repairs([])
    noise = noise_from_steps((pixels[:, pairs + 1] - pixels[:, pairs]).T)
    noise = np.nan_to_num(noise, nan=0.0)
    single, split = _single_and_split(contiguous)
    size = int(np.clip(BLOCK_VALUES // n_pixels, 16, 2 * BLOCK_CADENCES))
    found: list[PixelRepairs] = []

    def mend(candidates: np.ndarray, width: int) -> None:
        """Mend hits that last ``width`` cadences, starting at any of ``candidates``."""
        for start in range(0, n, size):
            t = start + np.flatnonzero(candidates[start : start + size])
            if t.size == 0:
                continue
            before, after = pixels[:, t - 1], pixels[:, t + width]
            # Both cadences of a split hit must stand out, so test the fainter one.
            now = np.minimum(pixels[:, t], pixels[:, t + width - 1])
            struck = _struck_pixels(before.T, now.T, after.T, noise)[0].T
            pixel, column = np.nonzero(struck)
            if pixel.size == 0:
                continue
            first, one = t[column], np.ones(pixel.size)
            for k in range(width):
                if width == 1:
                    line = 0.5 * (before + after)
                else:
                    line = before + (k + 1.0) * ((after - before) / 3.0)
                pixels[:, t + k] = np.where(struck, line, pixels[:, t + k])
                # The same line, written as near * before + far * after: noise.py needs these
                # factors.
                near, far = (width - k) / (width + 1.0), (k + 1.0) / (width + 1.0)
                found.append(
                    PixelRepairs(pixel, first + k, first - 1, first + width, near * one, far * one)
                )

    mend(split, 2)  # first, so that half of a split hit is never used to mend the other half
    mend(single, 1)
    return _join_repairs(found)
