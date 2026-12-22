"""Predict the light of the field stars in every pixel, and drop the pixels with too much of it.

:func:`cut_contaminants` does the work, in four steps:

1. shift the catalogue onto the image (:func:`register_catalogue`), because the WCS can be
   off by a pixel or more on a long stamp;
2. measure the width of a star's core from the same stars (:func:`fit_core_width`);
3. predict each star's flux in every pixel, as a Gaussian core plus a copy of the target's
   own halo scaled by the flux ratio (:func:`predict_contaminant_terms`);
4. compare that with the predicted halo of the target, and refit the halo with the star
   light removed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy import optimize

from ._warn import warn_user
from .catalogue import Stars
from .config import MaskConfig
from .halo_profile import HaloProfile, TargetHalo, fit_or_warn
from .observation import Detector, robust_sigma

#: Start value for the Gaussian core width of a catalogue star (pixels).
DEFAULT_CORE_SIGMA_PIX: float = 0.9
#: Catalogue stars this close to the target are blends of it, not contaminants (pixels).
_BLEND_RADIUS_PIX = 3.0
#: Pixels with more star light than this fraction of the target's halo are left out when the
#: halo is fitted again. From the others the predicted star light is subtracted.
_REFIT_MAX_FRACTION = 0.3
#: The contaminants may add this fraction of the photon-noise power.
_VARIABILITY_POWER_FRACTION = 0.2

_MIN_STARS = 3
_MAX_STARS = 100
_MIN_PEAK = 50.0  # e-/s, predicted peak needed to centroid a star
_MAX_OFFSET_PIX = 5.0
_MIN_GOOD_PIXELS = 20  # of the 49 in a 7x7 window
_MAX_FLUX_FACTOR = 1.6  # measured/catalogue flux must agree with the median to this factor
_MIN_SNR = 10.0  # peak over background noise needed to trust a centroid
_SCALE_MIN_LENGTH = 100  # a longer stamp (pixels) gets a scale along its long axis as well


# --------------------------------------------------------------------- registration


@dataclass(frozen=True)
class CatalogueRegistration:
    """Shift (and, for long stamps, scale) that moves the projected catalogue onto the image.

    ``long_axis`` is ``"row"`` or ``"col"``. The corrected position along it is
    ``x + shift_long + scale * (x - mid)``; across it ``y + shift_short``.
    ``from_wcs`` is true when too few stars were usable and the WCS was kept.
    """

    shift_row: float = 0.0
    shift_col: float = 0.0
    scale: float = 0.0
    long_axis: str = "row"
    n_stars: int = 0
    rms_pix: float = float("nan")
    from_wcs: bool = True

    def apply(
        self, col: np.ndarray, row: np.ndarray, shape: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the registered ``(col, row)`` of catalogue positions on a ``shape`` stamp."""
        col = np.asarray(col, dtype=np.float64)
        row = np.asarray(row, dtype=np.float64)
        if self.long_axis == "row":
            mid = 0.5 * (shape[0] - 1)
            return col + self.shift_col, row + self.shift_row + self.scale * (row - mid)
        mid = 0.5 * (shape[1] - 1)
        return col + self.shift_col + self.scale * (col - mid), row + self.shift_row


def _unit_gaussian(dy: np.ndarray, dx: np.ndarray, sigma: float) -> np.ndarray:
    """Circular Gaussian with unit integral."""
    return np.exp(-(dy**2 + dx**2) / (2.0 * sigma**2)) / (2.0 * math.pi * sigma**2)


def _edge_ring(good: np.ndarray) -> np.ndarray:
    """The good pixels on the edge of a window, where the local background is measured."""
    ring = good.copy()
    ring[1:-1, 1:-1] = False
    return ring


def _centroid(
    image: np.ndarray, blocked: np.ndarray, row: float, col: float, sigma: float, sat_rate: float
) -> tuple[float, float, float] | None:
    """Position and flux of the star near ``(row, col)``, from a Gaussian fit in a 7x7 window.

    Only finite, unblocked pixels are used, so a star beside a NaN column is still measured.
    Returns ``None`` if too few pixels are good or the star is not detected.
    """
    half = 3
    r0, c0 = int(round(row)) - half, int(round(col)) - half
    ny, nx = image.shape
    if r0 < 0 or c0 < 0 or r0 + 2 * half >= ny or c0 + 2 * half >= nx:
        return None
    window = (slice(r0, r0 + 2 * half + 1), slice(c0, c0 + 2 * half + 1))
    win = image[window]
    good = np.isfinite(win) & ~blocked[window]
    if np.any(win[np.isfinite(win)] > 0.5 * sat_rate):
        return None  # a saturated core or bleed trail is in the window: not a clean star
    ring = _edge_ring(good)
    n_centre = int(good[half - 1 : half + 2, half - 1 : half + 2].sum())
    if int(good.sum()) < _MIN_GOOD_PIXELS or n_centre < 6 or int(ring.sum()) < 6:
        return None
    background = float(np.median(win[ring]))
    noise = max(robust_sigma(win[ring]), 1e-3)
    flux0 = max(float(np.where(good, win - background, 0.0).sum()), 1.0)
    row0, col0 = float(row) - r0, float(col) - c0
    yy, xx = np.indices(win.shape, dtype=np.float64)

    def residual(p: np.ndarray) -> np.ndarray:
        model = p[2] * _unit_gaussian(yy - p[0], xx - p[1], sigma) + p[3]
        return ((model - win)[good]) / noise

    fit = optimize.least_squares(
        residual,
        [row0, col0, flux0, background],
        bounds=([row0 - 3.0, col0 - 3.0, 0.0, -np.inf], [row0 + 3.0, col0 + 3.0, np.inf, np.inf]),
        x_scale=[1.0, 1.0, flux0, noise],
    )
    flux = float(fit.x[2])
    # flux / (2 pi sigma^2) is the height of the fitted Gaussian; compare that with the noise.
    if not fit.success or flux < _MIN_SNR * noise * 2.0 * math.pi * sigma**2:
        return None
    return float(fit.x[0]) + r0, float(fit.x[1]) + c0, flux


def _measure_stars(
    col: np.ndarray,
    row: np.ndarray,
    rate: np.ndarray,
    image: np.ndarray,
    blocked: np.ndarray,
    sigma_pix: float,
    sat_rate: float,
) -> np.ndarray:
    """Centroid the bright, isolated, unsaturated stars.

    One line per star: catalogue row and column, observed row and column, catalogue rate,
    predicted peak, and observed over catalogue flux.
    """
    peak = rate / (2.0 * math.pi * sigma_pix**2)
    usable = np.isfinite(col) & np.isfinite(row) & (peak >= _MIN_PEAK) & (peak < 0.5 * sat_rate)
    candidates = np.flatnonzero(usable)
    candidates = candidates[np.argsort(-rate[candidates])][: 4 * _MAX_STARS]
    measured: list[tuple[float, ...]] = []
    for k in candidates:
        others = np.hypot(col - col[k], row - row[k]) < 5.0
        others[k] = False
        if np.any(rate[others] > 0.1 * rate[k]):
            continue  # blended with a comparable neighbour
        found = _centroid(image, blocked, row[k], col[k], sigma_pix, sat_rate)
        if found is None:
            continue
        r, c, flux = found
        if math.hypot(r - row[k], c - col[k]) > _MAX_OFFSET_PIX:
            continue
        measured.append((row[k], col[k], r, c, rate[k], peak[k], flux / rate[k]))
        if len(measured) >= _MAX_STARS:
            break
    return np.array(measured, dtype=np.float64).reshape(-1, 7)


def register_catalogue(
    col: np.ndarray,
    row: np.ndarray,
    rate: np.ndarray,
    image: np.ndarray,
    blocked: np.ndarray,
    *,
    sigma_pix: float = DEFAULT_CORE_SIGMA_PIX,
    sat_rate: float = np.inf,
) -> tuple[CatalogueRegistration, np.ndarray]:
    """Fit the shift (and long-axis scale) that registers catalogue positions to ``image``.

    Unsaturated, isolated catalogue stars bright enough to centroid are measured in the
    median image; a shift is fitted per axis and, when the stamp is longer than about 100
    pixels, a scale along the long axis (a TESS 471-row stamp shows 0.5 px of shift and a
    scale of 1.003: 1.4 px at the far end). Outliers are clipped at 3 sigma. With fewer than
    three usable stars the WCS is kept, unchanged, and ``from_wcs`` is set.

    Returns the registration and an ``(n_used, 4)`` array of
    ``(observed_row, observed_col, catalogue_rate, predicted_peak)`` for the stars used.
    """
    shape = image.shape
    long, short = (0, 1) if shape[0] >= shape[1] else (1, 0)  # 0 is the row axis
    long_axis = ("row", "col")[long]
    unregistered = CatalogueRegistration(long_axis=long_axis), np.empty((0, 4))
    stars = _measure_stars(col, row, rate, image, blocked, sigma_pix, sat_rate)
    if len(stars) < _MIN_STARS:
        return unregistered

    predicted, offset = stars[:, 0:2], stars[:, 2:4] - stars[:, 0:2]
    # A star measured at much more (a blend) or less (a wrong match) than its catalogue
    # flux, relative to the other stars, is not a clean registration point.
    ratio = stars[:, 6]
    keep = np.abs(np.log(ratio / np.median(ratio))) < math.log(_MAX_FLUX_FACTOR)
    # Along the long axis fit a shift, and on a long stamp also a change of scale. Along the short
    # axis take the median shift.
    design = np.ones((len(stars), 1))
    if max(shape) >= _SCALE_MIN_LENGTH:
        design = np.column_stack([design, predicted[:, long] - 0.5 * (shape[long] - 1)])
    for _ in range(4):
        if int(keep.sum()) < _MIN_STARS:
            return unregistered
        coef = np.linalg.lstsq(design[keep], offset[keep, long], rcond=None)[0]
        shift_short = float(np.median(offset[keep, short]))
        residual = np.hypot(offset[:, long] - design @ coef, offset[:, short] - shift_short)
        scatter = max(1.4826 * float(np.median(residual[keep])), 0.05)
        new_keep = residual < 3.0 * scatter
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    if int(keep.sum()) < _MIN_STARS:
        return unregistered
    shift = {long: float(coef[0]), short: shift_short}
    registration = CatalogueRegistration(
        shift_row=shift[0],
        shift_col=shift[1],
        scale=float(coef[1]) if coef.size > 1 else 0.0,
        long_axis=long_axis,
        n_stars=int(keep.sum()),
        rms_pix=float(np.sqrt(np.mean(residual[keep] ** 2))),
        from_wcs=False,
    )
    return registration, stars[keep, 2:6]


def fit_core_width(
    image: np.ndarray, stars: np.ndarray, *, sigma0: float = DEFAULT_CORE_SIGMA_PIX
) -> tuple[float, float]:
    """Fit the Gaussian core width and a global flux scale from measured catalogue stars.

    ``stars`` is the second return of :func:`register_catalogue`. Each star's 7x7 cutout,
    minus its edge-ring median, is modelled as a Gaussian at the measured centroid; the width
    minimises the summed squared residual relative to the measured flux. The flux scale is
    the median of measured over catalogue flux (it absorbs a zero-point error in the
    catalogue magnitudes). With fewer than three stars returns ``(sigma0, 1.0)``.
    """
    if len(stars) < _MIN_STARS:
        return float(sigma0), 1.0

    def fit_all(sigma: float) -> tuple[float, list[float]]:
        """Total cost, and measured over catalogue flux of each star, at one width."""
        cost, ratios = 0.0, []
        for r_obs, c_obs, rate, _ in stars:
            r0, c0 = int(round(r_obs)), int(round(c_obs))
            r_lo, c_lo = max(r0 - 3, 0), max(c0 - 3, 0)
            win = image[r_lo : r0 + 4, c_lo : c0 + 4]
            good = np.isfinite(win)
            if int(good.sum()) < _MIN_GOOD_PIXELS:
                continue
            yy = (r_lo + np.arange(win.shape[0]))[:, None] - r_obs
            xx = (c_lo + np.arange(win.shape[1]))[None, :] - c_obs
            ring = _edge_ring(good)
            background = float(np.median(win[ring])) if int(ring.sum()) >= 6 else 0.0
            g, e = _unit_gaussian(yy, xx, sigma)[good], (win - background)[good]
            amplitude = float(g @ e / (g @ g))
            if amplitude > 0.0:
                # Residual relative to the measured flux (not the fitted amplitude, which
                # a free background lets grow without bound as the model widens).
                cost += float(np.sum((e - amplitude * g) ** 2)) / max(float(e.sum()), 1e-9) ** 2
                ratios.append(amplitude / rate)
        return cost, ratios

    best = optimize.minimize_scalar(lambda s: fit_all(s)[0], bounds=(0.5, 2.5), method="bounded")
    sigma = float(best.x)
    _, ratios = fit_all(sigma)
    return sigma, float(np.median(ratios)) if ratios else 1.0


# ----------------------------------------------------------------------- prediction


def predict_contaminant_terms(
    col: np.ndarray,
    row: np.ndarray,
    rate: np.ndarray,
    *,
    shape: tuple[int, int],
    profile: HaloProfile | None,
    target_rate: float,
    sigma_pix: float = DEFAULT_CORE_SIGMA_PIX,
    flux_scale: float = 1.0,
    variability: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel ``(sum_j c_ij, sum_j (a_j c_ij)^2)`` over the catalogue stars.

    ``c_ij`` (e-/s) is the predicted flux of star ``j`` in pixel ``i``: a Gaussian core of
    width ``sigma_pix`` carrying ``flux_scale * rate``, plus a wing equal to the *target's
    own fitted halo* scaled by the flux ratio ``rate / target_rate``. This assumes the wing
    of the PSF is the same for every star, so a bright neighbour hundreds of rows away is
    included too. Without a ``profile`` only the core is used.

    ``a_j = variability[j]`` is the star's assumed fractional variability; the second array
    is zero when it is not given.
    """
    total, var_sq = np.zeros(shape), np.zeros(shape)
    yy, xx = np.indices(shape, dtype=np.float64)
    block = max(1, 4_000_000 // max(shape[0] * shape[1], 1))  # keeps the star-by-pixel cube small
    ratio = rate / float(target_rate)
    for start in range(0, col.size, block):
        sl = slice(start, start + block)
        dy = yy[None] - row[sl, None, None]
        dx = xx[None] - col[sl, None, None]
        r2 = dx * dx + dy * dy
        peak = (flux_scale * rate[sl])[:, None, None] / (2.0 * math.pi * sigma_pix**2)
        flux = peak * np.exp(-r2 / (2.0 * sigma_pix**2))
        if profile is not None:
            flux = flux + ratio[sl, None, None] * profile.wing(np.sqrt(r2))
        total += np.sum(flux, axis=0)
        if variability is not None:
            # Different stars vary independently, so their squares add.
            var_sq += np.einsum("j,jyx->yx", np.square(variability[sl]), np.square(flux))
    return total, var_sq


def contaminant_fraction(
    predicted: np.ndarray, observed: np.ndarray, target_halo: np.ndarray | None = None
) -> np.ndarray:
    """``phi``: predicted catalogue flux over the target's halo flux in each pixel.

    The denominator is the *predicted* halo ``A r^-alpha``, so ``phi`` is a ratio of two model
    quantities and does not move with a background bias: the observed flux can be close to
    zero, or negative, where the halo is faint. ``observed`` only marks pixels with no data
    (``NaN``), unless there is no halo model: then it is the denominator. ``phi`` is infinite
    where star light falls on a pixel without target light.
    """
    denominator = observed if target_halo is None else target_halo
    positive = np.isfinite(denominator) & (denominator > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(positive, predicted / np.where(positive, denominator, 1.0), np.inf)
    phi[predicted <= 0.0] = 0.0
    phi[~np.isfinite(observed)] = np.nan
    return phi


# --------------------------------------------------------------------------- limits


def contaminant_tolerance(sigma_phot: float, a_eff: float) -> float:
    """Science-based contaminant fraction ``eps = sqrt(0.2) * sigma_phot / a_eff``.

    A pixel whose catalogue-star flux is ``phi`` times the target's modelled halo there puts
    ``phi * a_eff`` of fractional variability into the weighted sum, where ``a_eff`` is the
    contaminant's fractional variability in the target's oscillation band *including*
    pointing-induced changes of a wing pixel. Requiring the power this adds to stay below 20%
    of the photon-noise power of the light curve (under 10% loss of detection
    signal-to-noise) gives ``phi <= sqrt(0.2) * sigma_phot / a_eff``, where ``sigma_phot`` is
    the photon-limited fractional noise per cadence. Both are supplied by the caller. When
    ``a_eff`` cannot be measured use the default of ``4e-3``.
    """
    if not (sigma_phot > 0.0 and a_eff > 0.0):
        raise ValueError(f"sigma_phot and a_eff must be positive, got {sigma_phot!r}, {a_eff!r}.")
    return math.sqrt(_VARIABILITY_POWER_FRACTION) * float(sigma_phot) / float(a_eff)


def estimate_sigma_phot(flux_rate: np.ndarray, usable: np.ndarray, exposure_s: float) -> float:
    """Photon-limited fractional noise per cadence of the best weighted sum of ``usable`` pixels.

    A weighted sum ``sum_i w_i f_i`` has photon noise ``sqrt(sum_i w_i^2 f_i t) / (t sum_i w_i f_i)``;
    it is smallest for equal weights, where it is ``1 / sqrt(t sum_i f_i)``. The light curve
    cannot beat this, so it is the strictest value for the variability limit.
    """
    flux = np.where(usable & np.isfinite(flux_rate), np.maximum(flux_rate, 0.0), 0.0)
    total = float(flux.sum()) * float(exposure_s)
    if not total > 0.0:
        raise ValueError("No positive flux among the usable pixels; cannot estimate sigma_phot.")
    return 1.0 / math.sqrt(total)


# ------------------------------------------------------------------------------ cut


@dataclass(frozen=True)
class ContaminantCut:
    """Predicted contamination of every pixel, and the pixels that have too much."""

    rule: str
    #: The pixels to drop.
    contaminated: np.ndarray
    #: Summed star flux over the target's halo.
    phi: np.ndarray
    #: The same, each star weighted by its variability and added in quadrature ("per_star" only).
    psi: np.ndarray | None
    #: Predicted halo of the target, e-/s.
    target_halo: np.ndarray
    #: Halo profile fitted with the star light removed.
    profile: HaloProfile | None
    registration: CatalogueRegistration
    n_stars: int
    core_sigma_pix: float
    flux_scale: float
    #: Limits on ``phi`` and ``psi``; the last three fields are for "per_star" only.
    dilution_limit: float
    variability_limit: float | None = None
    sigma_phot: float | None = None
    sigma_phot_source: str = ""
    star_classes: dict[str, int] = field(default_factory=dict)

    @property
    def too_diluted(self) -> np.ndarray:
        """Pixels over the limit on ``phi``."""
        return self.phi > self.dilution_limit

    @property
    def too_variable(self) -> np.ndarray:
        """Pixels over the limit on ``psi``."""
        if self.psi is None:
            return np.zeros(self.phi.shape, dtype=bool)
        return self.psi > self.variability_limit

    def smallest_ratios(self, pixels: np.ndarray) -> tuple[float, float] | None:
        """Smallest ``phi`` and smallest ``psi`` among ``pixels``: the best any pixel can do."""
        if self.psi is None:
            return None
        known = pixels & np.isfinite(self.phi) & np.isfinite(self.psi)
        if not np.any(known):
            return None
        return float(np.min(self.phi[known])), float(np.min(self.psi[known]))


def _photon_noise(halo: TargetHalo, config: MaskConfig, exposure_s: float) -> tuple[float, str]:
    """Fractional photon noise per cadence of the light curve, and where the number is from."""
    if config.sigma_phot is not None:
        return float(config.sigma_phot), "argument"
    pixels = halo.usable
    if config.halo_fraction is not None and halo.profile is not None:
        pixels = pixels & (halo.radius <= halo.profile.r_halo)
    try:
        sigma = estimate_sigma_phot(halo.image, pixels, exposure_s)
    except ValueError:  # nothing can be eligible whatever the limit
        return math.inf, "none: no positive flux among the usable pixels"
    return sigma, "estimated: 1/sqrt(t * summed flux of the usable halo pixels)"


def _place_stars(
    halo: TargetHalo,
    stars: Stars,
    saturated: np.ndarray,
    detector: Detector,
    config: MaskConfig,
) -> tuple[Stars, dict[str, Any]]:
    """Move the stars to where the image shows them, and measure the width of their cores.

    Stars on top of the target are left out: they are the target, or blended with it.
    Returns the stars, and the ``registration``, ``core_sigma_pix`` and ``flux_scale`` used.
    """
    fixed_sigma = config.prf_sigma_pix
    core_sigma = DEFAULT_CORE_SIGMA_PIX if fixed_sigma is None else float(fixed_sigma)
    flux_scale = 1.0
    registration, measured = CatalogueRegistration(), np.empty((0, 4))
    if config.register_catalogue:
        registration, measured = register_catalogue(
            stars.col,
            stars.row,
            detector.count_rate(stars.mag),
            halo.image,
            saturated | ~np.isfinite(halo.image),
            sigma_pix=core_sigma,
            sat_rate=detector.saturation_rate,
        )
        if registration.from_wcs:
            warn_user(
                "Fewer than three catalogue stars were usable to register the catalogue to "
                "the image; keeping the WCS positions (they can be off by a pixel or more "
                "on a long stamp)."
            )
    if fixed_sigma is None:
        core_sigma, flux_scale = fit_core_width(halo.image, measured, sigma0=core_sigma)
    col, row = registration.apply(stars.col, stars.row, halo.image.shape)
    beside_target = np.hypot(row - halo.centre[0], col - halo.centre[1]) > _BLEND_RADIUS_PIX
    stars = replace(stars, col=col, row=row).select(beside_target)
    return stars, dict(registration=registration, core_sigma_pix=core_sigma, flux_scale=flux_scale)


def cut_contaminants(
    halo: TargetHalo,
    stars: Stars,
    target_mag: float | None,
    saturated: np.ndarray,
    detector: Detector,
    config: MaskConfig,
    exposure_s: float,
) -> ContaminantCut | None:
    """Find the pixels with too much light from catalogue ``stars``.

    ``contaminant_rule="tolerance"`` drops a pixel when ``phi_i = sum_j phi_ij`` exceeds
    ``contaminant_tolerance``, with ``phi_ij`` star ``j``'s predicted flux over the target's
    predicted halo in pixel ``i``. ``"per_star"`` keeps a pixel only if ``phi_i`` is at most
    ``dilution_limit`` and ``psi_i = sqrt(sum_j (phi_ij a_j)^2)`` at most
    ``sqrt(0.2) sigma_phot``, with ``a_j`` the star's assumed variability.

    Testing each pixel is enough. The contamination of the light curve by star ``j`` is
    ``sum_i w_i phi_ij H_i / sum_i w_i H_i``, a weighted average of ``phi_ij`` over the
    pixels, so the dilution cannot exceed the largest ``phi_i``, nor the added variability the
    largest ``psi_i``, whatever non-negative weights the optimiser picks.

    Returns ``None``, with a warning, if the magnitudes are unknown.
    """
    if stars.mag is None or target_mag is None or not np.isfinite(target_mag):
        warn_user(
            "The flux-fraction contaminant cut needs catalogue magnitudes and a target "
            "magnitude; no contaminant cut was applied."
        )
        return None
    image, profile = halo.image, halo.profile
    stars = stars.select(np.isfinite(stars.col) & np.isfinite(stars.row) & np.isfinite(stars.mag))
    stars, core = _place_stars(halo, stars, saturated, detector, config)
    rate = detector.count_rate(stars.mag)
    per_star = config.contaminant_rule == "per_star"
    # The first halo fit still contains the light of other stars. Predict that light, subtract it
    # and fit the halo again; do so twice, then predict once more.
    for step in range(3):
        flux, variable_flux_sq = predict_contaminant_terms(
            stars.col,
            stars.row,
            rate,
            shape=image.shape,
            profile=profile,
            target_rate=detector.count_rate(float(target_mag)),
            sigma_pix=core["core_sigma_pix"],
            flux_scale=core["flux_scale"],
            variability=stars.variability if per_star else None,
        )
        target_halo = image if profile is None else profile.wing(halo.radius)
        phi = contaminant_fraction(flux, image, target_halo)
        if step == 2 or profile is None:
            break
        refit = fit_or_warn(
            image - flux,
            halo.centre,
            halo.usable & ~(phi > _REFIT_MAX_FRACTION),
            halo.sky,
            profile.fraction,
        )
        if refit is None:
            break
        profile = refit

    result = dict(
        rule=config.contaminant_rule,
        phi=phi,
        target_halo=target_halo,
        profile=profile,
        n_stars=int(stars.col.size),
        **core,
    )
    if not per_star:
        limit = float(config.contaminant_tolerance)
        return ContaminantCut(contaminated=phi > limit, psi=None, dilution_limit=limit, **result)
    # psi is like phi, but counts only the part of the light that is expected to vary.
    psi = contaminant_fraction(np.sqrt(variable_flux_sq), image, target_halo)
    sigma_phot, source = _photon_noise(halo, config, exposure_s)
    dilution_limit = float(config.dilution_limit)
    variability_limit = math.sqrt(_VARIABILITY_POWER_FRACTION) * sigma_phot
    labels = [] if stars.label is None else stars.label.tolist()
    return ContaminantCut(
        contaminated=(phi > dilution_limit) | (psi > variability_limit),
        psi=psi,
        dilution_limit=dilution_limit,
        variability_limit=variability_limit,
        sigma_phot=sigma_phot,
        sigma_phot_source=source,
        star_classes={name: labels.count(name) for name in dict.fromkeys(labels)},
        **result,
    )
