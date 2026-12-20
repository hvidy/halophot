"""Physical pixel eligibility for halo photometry.

The optimiser (pure total variation) cannot tell clean starlight from anything
else that happens to be smooth, so *which pixels it is offered* has to be
decided beforehand, from physical criteria, and never by looking at the target's
light curve. This module holds those criteria:

* **Halo-bearing floor** (:func:`fit_halo_profile`). Fit the median
  background-subtracted image with ``h(r) = A r^-alpha + c0`` and keep a pixel
  only if the target's own light there, ``A r^-alpha``, exceeds a fraction
  ``f_h`` of the sky. Pixels beyond that radius carry background, not star.
* **Contaminant cut** (:func:`register_catalogue`, :func:`predict_contaminant_flux`).
  Predict the flux of every catalogue star except the target in each pixel and
  drop pixels where that is more than ``eps`` of the observed flux.
* **Reporting** (:class:`EligibilityReport`, :func:`weight_diagnostics`). What was
  removed and why, and afterwards where the optimiser put its weight. These
  numbers are reported, never used to tune anything.

Everything here is plain NumPy/SciPy on small 2-D images; no cubes are touched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, optimize

__all__ = [
    "ALPHA_BOUNDS",
    "CatalogueRegistration",
    "EligibilityReport",
    "HaloProfile",
    "contaminant_tolerance",
    "fit_core_width",
    "fit_halo_profile",
    "locate_target",
    "estimate_sigma_phot",
    "per_star_ratios",
    "predict_contaminant_flux",
    "predict_contaminant_terms",
    "register_catalogue",
    "weight_diagnostics",
]

#: Allowed range of the halo exponent ``alpha`` in ``A r^-alpha + c0``.
ALPHA_BOUNDS: tuple[float, float] = (0.8, 4.5)
#: Start value for the Gaussian core width of a catalogue star (pixels).
DEFAULT_CORE_SIGMA_PIX: float = 0.9
#: Inside this radius (pixels) the target's profile is a PSF core, not a power-law wing.
_PROFILE_R_MIN_PIX: float = 4.0
#: Adjacent radial bins differ by this factor; each needs ``_MIN_PIXELS_PER_BIN`` pixels.
_PROFILE_BIN_RATIO: float = 1.2
_MIN_PIXELS_PER_BIN: int = 8
#: A bin median is trusted only to this fraction of itself (spikes, anisotropy, strap gain).
_PROFILE_SYSTEMATIC_FRAC: float = 0.03
#: Softening radius of the wing of a *catalogue* star, ``(r^2 + s^2)^(-alpha/2)`` (pixels).
#: The fitted power law is only measured beyond ``_PROFILE_R_MIN_PIX``; this stops it
#: diverging at a star's centre, where the Gaussian core carries the flux.
_WING_SOFTENING_PIX: float = 2.0
#: Catalogue stars this close to the target are blends of it, not contaminants (pixels).
_BLEND_RADIUS_PIX: float = 3.0
_REGISTRATION_MIN_STARS: int = 3
_REGISTRATION_MAX_STARS: int = 100
_REGISTRATION_MIN_PEAK: float = 50.0  # e-/s, predicted peak needed to centroid a star
_REGISTRATION_MAX_OFFSET_PIX: float = 5.0
_REGISTRATION_MIN_GOOD_PIXELS: int = 20  # of the 49 in a 7x7 window
_REGISTRATION_MAX_FLUX_FACTOR: float = 1.6  # measured/catalogue flux must agree with the median to this factor
_REGISTRATION_MIN_SNR: float = 10.0  # peak over background noise needed to trust a centroid
#: A stamp longer than this (pixels) gets a scale along its long axis as well as a shift.
_REGISTRATION_SCALE_MIN_LENGTH: int = 100
_CORE_WIDTH_FRACTION = 0.7  # rows at least this fraction of the widest row belong to the core
_BAND_EDGES_PIX: tuple[float, float] = (10.0, 20.0)


@dataclass(frozen=True)
class HaloProfile:
    """Radial model of the target's light, ``h(r) = amplitude * r**-alpha`` plus a pedestal.

    ``offset`` (``c0``) is not starlight: it is a diagnostic of background-subtraction
    bias (negative when the sky was over-subtracted). ``r_halo`` is the radius at
    which the starlight falls to ``fraction * sky``.
    """

    amplitude: float
    alpha: float
    offset: float
    row: float
    col: float
    sky: float
    fraction: float
    n_bins: int

    @property
    def r_halo(self) -> float:
        """Radius (pixels) where ``amplitude * r**-alpha == fraction * sky``."""
        return float((self.amplitude / (self.fraction * self.sky)) ** (1.0 / self.alpha))

    def radius(self, shape: tuple[int, int]) -> np.ndarray:
        """Distance (pixels) of every pixel of a ``shape`` stamp from the target."""
        rows, cols = np.indices(shape, dtype=np.float64)
        return np.hypot(rows - self.row, cols - self.col)

    def wing(self, radius: np.ndarray) -> np.ndarray:
        """Softened wing ``amplitude * (r^2 + s^2)^(-alpha/2)`` used for catalogue stars."""
        return self.amplitude * (np.square(radius) + _WING_SOFTENING_PIX**2) ** (-0.5 * self.alpha)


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


@dataclass(frozen=True)
class EligibilityReport:
    """What the eligibility stage did, for the result object and the FITS header.

    ``removed`` maps each criterion to the number of pixels it removed when the
    criteria are applied in the order listed (a pixel is counted once, under the
    first criterion that removes it). ``profile`` and ``registration`` are
    ``None`` when that stage did not run. ``contaminant_fraction`` is the
    per-pixel ``phi`` (predicted catalogue flux over the predicted target halo
    flux; ``NaN`` where not computed) and ``median_image`` the background-subtracted median
    image both were measured against. ``sky_source`` says how ``profile.sky`` (the sky
    level that sets ``r_halo``) was obtained and ``sky_cadences`` how many quiet
    cadences its median used.

    With ``contaminant_rule == "per_star"`` the contaminant cut has two limits:
    ``dilution_limit`` on ``phi`` (the summed contaminant-to-halo ratio) and
    ``variability_limit`` on ``psi`` (its variability-weighted quadrature sum, see
    :func:`per_star_ratios`). ``removed_by`` counts the pixels the ``contaminated``
    criterion removed, by which limit failed (``dilution``, ``variability`` or
    ``both``); ``contaminated_band_counts`` splits the same pixels by radius band
    (as ``band_counts``); ``star_classes`` counts catalogue stars by assumed
    variability class and ``n_fallback_stars`` those given the fallback value for lack of a
    Gaia match; ``min_dilution`` and ``min_variability`` are the smallest ``phi`` and
    ``psi`` over the pixels that passed every earlier criterion, i.e. the best any
    pixel could do. ``target_halo`` is the predicted target halo (e-/s) behind ``phi``.
    """

    removed: dict[str, int]
    n_eligible: int
    n_eligible_strap: int
    profile: HaloProfile | None = None
    registration: CatalogueRegistration | None = None
    contaminant_tolerance: float | None = None
    n_catalogue_stars: int = 0
    core_sigma_pix: float | None = None
    flux_scale: float = 1.0
    band_edges_pix: tuple[float, ...] = ()
    band_counts: tuple[int, ...] = ()
    contaminant_fraction: np.ndarray | None = field(default=None, repr=False)
    median_image: np.ndarray | None = field(default=None, repr=False)
    strap_mask: np.ndarray | None = field(default=None, repr=False)
    sky_source: str = ""
    sky_cadences: int = 0
    contaminant_rule: str = ""
    dilution_limit: float | None = None
    variability_limit: float | None = None
    sigma_phot: float | None = None
    sigma_phot_source: str = ""
    removed_by: dict[str, int] = field(default_factory=dict)
    contaminated_band_counts: tuple[int, ...] = ()
    star_classes: dict[str, int] = field(default_factory=dict)
    n_fallback_stars: int = 0
    min_dilution: float | None = None
    min_variability: float | None = None
    target_halo: np.ndarray | None = field(default=None, repr=False)
    contaminant_psi: np.ndarray | None = field(default=None, repr=False)

    def header_cards(self) -> dict[str, float | int]:
        """Scalar summary for ``lc.meta`` and the primary FITS header (finite values only)."""
        cards: dict[str, float | int] = {
            "ELNELIG": self.n_eligible,
            "ELNSTRAP": self.n_eligible_strap,
            "ELNCAT": self.n_catalogue_stars,
        }
        prof = self.profile
        if prof is not None:
            cards.update(
                HALORH=prof.r_halo,
                HALOAMP=prof.amplitude,
                HALOALPH=prof.alpha,
                HALOC0=prof.offset,
                HALOSKY=prof.sky,
                HALOFRAC=prof.fraction,
            )
        reg = self.registration
        if reg is not None:
            cards.update(
                CATDROW=reg.shift_row,
                CATDCOL=reg.shift_col,
                CATSCALE=reg.scale,
                CATNREG=reg.n_stars,
            )
        if self.contaminant_tolerance is not None:
            cards["CONTEPS"] = self.contaminant_tolerance
        if reg is not None:
            cards["CATFROMW"] = int(reg.from_wcs)  # 1: too few stars, WCS positions kept
        if self.core_sigma_pix is not None:
            cards["COREPSIG"] = self.core_sigma_pix
        if self.contaminant_rule == "per_star":
            cards.update(
                DILLIM=self.dilution_limit,
                VARLIM=self.variability_limit,
                SIGPHOT=self.sigma_phot,
                ELCMINDL=self.min_dilution,
                ELCMINVR=self.min_variability,
                ELNFALLB=self.n_fallback_stars,
            )
            for key, name in (("ELCBYDIL", "dilution"), ("ELCBYVAR", "variability"), ("ELCBYBTH", "both")):
                if name in self.removed_by:
                    cards[key] = self.removed_by[name]
            for key, name in (("ELNCVARF", "variable_flag"), ("ELNCSTRP", "instability_strip"),
                              ("ELNCGIANT", "giant_in_band"), ("ELNCQUIET", "quiet")):
                if name in self.star_classes:
                    cards[key] = self.star_classes[name]
        if self.sky_source:
            cards["ELSKYN"] = self.sky_cadences  # quiet cadences in the sky median; 0 = sky_level argument
        for name, count in self.removed.items():
            cards[_REMOVED_CARD[name]] = count
        for i, count in enumerate(self.band_counts):
            cards[f"ELBAND{i + 1}"] = count
        return {k: v for k, v in cards.items() if not isinstance(v, float) or math.isfinite(v)}


# Criteria in the order they are counted, and their FITS keywords.
REMOVED_CRITERIA: tuple[str, ...] = (
    "outside_aperture",
    "no_data",
    "saturated",
    "quality_flags",
    "beyond_halo",
    "contaminated",
    "below_minflux",
    "too_few_cadences",
    "zero_mean_sky",
    "glitchy",
    "low_snr",
)
_REMOVED_CARD: dict[str, str] = {
    "outside_aperture": "ELRAPER",
    "no_data": "ELRNODT",
    "saturated": "ELRSAT",
    "quality_flags": "ELRQUAL",
    "beyond_halo": "ELRHALO",
    "contaminated": "ELRCONT",
    "below_minflux": "ELRMINF",
    "too_few_cadences": "ELRCADS",
    "zero_mean_sky": "ELRSKY",
    "glitchy": "ELRGLIT",
    "low_snr": "ELRSNR",
}


def contaminant_tolerance(sigma_phot: float, a_eff: float) -> float:
    """Science-based contaminant fraction ``eps = sqrt(0.2) * sigma_phot / a_eff``.

    A pixel whose catalogue-star flux is a fraction ``phi`` of the observed flux
    puts ``phi * a_eff`` of fractional variability into the weighted sum, where
    ``a_eff`` is the contaminant's fractional variability in the target's
    oscillation band *including* pointing-induced changes of a wing pixel
    (0.5-1.8% rms at 2 min for the Pollux field stars). Requiring the power this
    adds to stay below 20% of the photon-noise power of the light curve (under
    10% loss of detection signal-to-noise) gives ``phi <= sqrt(0.2) * sigma_phot /
    a_eff``, where ``sigma_phot`` is the photon-limited fractional noise per
    cadence. Both are supplied by the caller; for Pollux S20 the result is about
    1e-2. When ``a_eff`` cannot be measured use the default of ``4e-3``.
    """
    if not (sigma_phot > 0.0 and a_eff > 0.0):
        raise ValueError(f"sigma_phot and a_eff must be positive, got {sigma_phot!r}, {a_eff!r}.")
    return math.sqrt(0.2) * float(sigma_phot) / float(a_eff)


# --------------------------------------------------------------------------- target


def locate_target(
    image: np.ndarray, saturated: np.ndarray, wcs_position: tuple[float, float] | None = None
) -> tuple[float, float]:
    """Return the target's ``(row, col)`` on the stamp.

    The target is the saturated blob with the most flux, centred on the rows where
    the blob is widest (the core, not the bleed trail). With nothing saturated, use the WCS
    position if given, else the brightest pixel of the median image.
    """
    labels, n_blobs = ndimage.label(saturated)
    if n_blobs > 0:
        weight = np.where(np.isfinite(image), np.maximum(image, 0.0), 0.0) + saturated
        sums = ndimage.sum(weight, labels, index=np.arange(1, n_blobs + 1))
        best = 1 + int(np.argmax(sums))
        blob = labels == best
        # A bleed trail is long, thin and can be lopsided; the star sits where the blob is widest.
        width = blob.sum(axis=1)
        core_rows = width >= _CORE_WIDTH_FRACTION * width.max()
        rows, cols = np.nonzero(blob & core_rows[:, None])
        return float(rows.mean()), float(cols.mean())
    if wcs_position is not None and all(np.isfinite(wcs_position)):
        return float(wcs_position[0]), float(wcs_position[1])
    smooth = ndimage.uniform_filter(np.nan_to_num(image, nan=-np.inf, posinf=0.0), size=3)
    row, col = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    return float(row), float(col)


# --------------------------------------------------------------------------- halo floor


def _radial_bins(
    radius: np.ndarray, flux: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median radius, median flux and its uncertainty in geometric radius bins."""
    r_lo, r_hi = float(radius.min()), float(radius.max())
    n_edges = int(math.ceil(math.log(r_hi / r_lo) / math.log(_PROFILE_BIN_RATIO))) + 1
    edges = r_lo * _PROFILE_BIN_RATIO ** np.arange(max(n_edges, 2))
    which = np.digitize(radius, edges) - 1
    out_r, out_f, out_s = [], [], []
    for b in range(edges.size - 1):
        sel = which == b
        if int(sel.sum()) < _MIN_PIXELS_PER_BIN:
            continue
        f_bin = flux[sel]
        med = float(np.median(f_bin))
        mad = 1.4826 * float(np.median(np.abs(f_bin - med)))
        out_r.append(float(np.median(radius[sel])))
        out_f.append(med)
        out_s.append(math.hypot(mad / math.sqrt(sel.sum()), _PROFILE_SYSTEMATIC_FRAC * med))
    return np.array(out_r), np.array(out_f), np.array(out_s)


def fit_halo_profile(
    image: np.ndarray,
    centre: tuple[float, float],
    usable: np.ndarray,
    *,
    sky: float,
    fraction: float = 0.1,
    r_min: float = _PROFILE_R_MIN_PIX,
) -> HaloProfile:
    """Fit ``h(r) = A r^-alpha + c0`` to a background-subtracted median image.

    The fit uses bin *medians* in log-radius over the ``usable`` pixels (finite,
    unsaturated, not contaminated), so diffraction spikes and field-star wings
    are outliers within each bin rather than being fitted. It is deliberately
    not a lower envelope: that was measured to delete the spikes, which are
    real target light. Raises ``ValueError`` when the stamp does not constrain a
    profile (fewer than five radial bins with enough pixels).
    """
    if not (np.isfinite(sky) and sky > 0.0):
        raise ValueError(f"sky level must be positive and finite, got {sky!r}.")
    rows, cols = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(rows - centre[0], cols - centre[1])
    use = usable & np.isfinite(image) & (radius >= r_min)
    if int(use.sum()) < 5 * _MIN_PIXELS_PER_BIN:
        raise ValueError("too few usable pixels outside the core to fit a halo profile")
    r_b, f_b, s_b = _radial_bins(radius[use], image[use])
    if r_b.size < 5:
        raise ValueError(f"only {r_b.size} radial bins have {_MIN_PIXELS_PER_BIN}+ usable pixels")

    def residuals(p: np.ndarray) -> np.ndarray:
        model = 10.0 ** p[0] * r_b ** (-p[1]) + p[2]
        return (model - f_b) / s_b

    best = None
    lower = [-3.0, ALPHA_BOUNDS[0], -20.0 * sky]
    upper = [15.0, ALPHA_BOUNDS[1], 20.0 * sky]
    for alpha0 in (1.5, 2.5, 3.5):
        log_a0 = math.log10(max(f_b[0], 1e-3)) + alpha0 * math.log10(r_b[0])
        sol = optimize.least_squares(
            residuals,
            [min(max(log_a0, -2.9), 14.9), alpha0, 0.0],
            bounds=(lower, upper),
            x_scale=[1.0, 1.0, max(sky, 1.0)],
            loss="soft_l1",
        )
        if best is None or sol.cost < best.cost:
            best = sol
    assert best is not None
    log_a, alpha, c0 = (float(v) for v in best.x)
    return HaloProfile(
        amplitude=10.0**log_a,
        alpha=alpha,
        offset=c0,
        row=float(centre[0]),
        col=float(centre[1]),
        sky=float(sky),
        fraction=float(fraction),
        n_bins=int(r_b.size),
    )


# --------------------------------------------------------------------------- catalogue


def _star_window(image: np.ndarray, blocked: np.ndarray, row: float, col: float, half: int = 3):
    """Cut a ``(2 half + 1)^2`` window around a star; ``None`` if it leaves the stamp.

    Returns ``(r0, c0, window, good)``: ``good`` marks the finite, unblocked pixels. A
    star next to a NaN column or the saturated bleed still has a usable window; only
    its good pixels are used.
    """
    r0, c0 = int(round(row)), int(round(col))
    ny, nx = image.shape
    if r0 - half < 0 or c0 - half < 0 or r0 + half >= ny or c0 + half >= nx:
        return None
    sl = (slice(r0 - half, r0 + half + 1), slice(c0 - half, c0 + half + 1))
    win = image[sl]
    return r0, c0, win, np.isfinite(win) & ~blocked[sl]


def _gaussian_window(shape: tuple[int, int], row: float, col: float, sigma: float) -> np.ndarray:
    """Unit-integral circular Gaussian evaluated on a window's pixel grid."""
    yy, xx = np.indices(shape, dtype=np.float64)
    return np.exp(-((yy - row) ** 2 + (xx - col) ** 2) / (2.0 * sigma**2)) / (2.0 * math.pi * sigma**2)


def _centroid(
    image: np.ndarray, blocked: np.ndarray, row: float, col: float, sigma: float, sat_rate: float = np.inf
):
    """Position and flux of the star near ``(row, col)``, from a masked Gaussian fit.

    A window pixel counts only if it is finite and not blocked, so a star beside a
    NaN column is measured from the pixels it has instead of being discarded (a
    centroid of the remaining pixels would be pulled away from the gap). The model
    is ``flux G(sigma) + background`` with the position free within the window.
    Returns ``None`` if too few pixels are good or the star is not detected.
    """
    cut = _star_window(image, blocked, row, col)
    if cut is None:
        return None
    r0, c0, win, good = cut
    if np.any(win[np.isfinite(win)] > 0.5 * sat_rate):
        return None  # a saturated core or bleed trail is in the window: not a clean star
    half = win.shape[0] // 2
    centre = (slice(half - 1, half + 2),) * 2
    if int(good.sum()) < _REGISTRATION_MIN_GOOD_PIXELS or int(good[centre].sum()) < 6:
        return None
    ring = np.ones(win.shape, dtype=bool)
    ring[1:-1, 1:-1] = False
    ring &= good
    if int(ring.sum()) < 6:
        return None
    background = float(np.median(win[ring]))
    noise = max(1.4826 * float(np.median(np.abs(win[ring] - background))), 1e-3)
    r_nom, c_nom = float(row) - (r0 - half), float(col) - (c0 - half)
    excess = np.where(good, win - background, 0.0)
    flux0 = max(float(excess.sum()), 1.0)

    def residual(p: np.ndarray) -> np.ndarray:
        model = p[2] * _gaussian_window(win.shape, p[0], p[1], sigma) + p[3]
        return ((model - win)[good]) / noise

    lo = [r_nom - 3.0, c_nom - 3.0, 0.0, -np.inf]
    hi = [r_nom + 3.0, c_nom + 3.0, np.inf, np.inf]
    sol = optimize.least_squares(
        residual, [r_nom, c_nom, flux0, background], bounds=(lo, hi), x_scale=[1.0, 1.0, flux0, noise]
    )
    flux = float(sol.x[2])
    if not sol.success or flux < _REGISTRATION_MIN_SNR * noise * 2.0 * math.pi * sigma**2:
        return None
    return float(sol.x[0]) + (r0 - half), float(sol.x[1]) + (c0 - half), flux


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

    Unsaturated, isolated catalogue stars bright enough to centroid are measured
    in the median image; a shift is fitted per axis and, when the stamp is longer
    than about 100 pixels, a scale along the long axis (a TESS 471-row stamp
    shows 0.5 px of shift and a scale of 1.003: 1.4 px at the far end). Outliers
    are clipped at 3 sigma. With fewer than three usable stars the WCS is kept,
    unchanged, and ``from_wcs`` is set so the caller can warn.

    Returns the registration and an ``(n_used, 4)`` array of
    ``(observed_row, observed_col, catalogue_rate, predicted_peak)`` for the stars used.
    """
    shape = image.shape
    long_axis = "row" if shape[0] >= shape[1] else "col"
    fit_scale = max(shape) >= _REGISTRATION_SCALE_MIN_LENGTH
    peak = rate / (2.0 * math.pi * sigma_pix**2)
    candidates = np.flatnonzero(
        np.isfinite(col) & np.isfinite(row) & (peak >= _REGISTRATION_MIN_PEAK) & (peak < 0.5 * sat_rate)
    )
    candidates = candidates[np.argsort(-rate[candidates])][: 4 * _REGISTRATION_MAX_STARS]
    pred_row, pred_col, obs_row, obs_col, used_rate, used_peak = [], [], [], [], [], []
    flux_ratio: list[float] = []
    for k in candidates:
        others = np.hypot(col - col[k], row - row[k]) < 5.0
        others[k] = False
        if np.any(rate[others] > 0.1 * rate[k]):
            continue  # blended with a comparable neighbour
        found = _centroid(image, blocked, row[k], col[k], sigma_pix, sat_rate)
        if found is None:
            continue
        r_obs, c_obs, flux_obs = found
        if math.hypot(r_obs - row[k], c_obs - col[k]) > _REGISTRATION_MAX_OFFSET_PIX:
            continue
        pred_row.append(row[k])
        pred_col.append(col[k])
        flux_ratio.append(flux_obs / rate[k])
        obs_row.append(r_obs)
        obs_col.append(c_obs)
        used_rate.append(rate[k])
        used_peak.append(peak[k])
        if len(pred_row) >= _REGISTRATION_MAX_STARS:
            break
    if len(pred_row) < _REGISTRATION_MIN_STARS:
        return CatalogueRegistration(long_axis=long_axis), np.empty((0, 4))

    pr, pc = np.array(pred_row), np.array(pred_col)
    dr, dc = np.array(obs_row) - pr, np.array(obs_col) - pc
    # A star measured at much more (a blend) or less (a wrong match) than its catalogue
    # flux, relative to the other stars, is not a clean registration point.
    ratio = np.array(flux_ratio)
    keep = np.abs(np.log(ratio / np.median(ratio))) < math.log(_REGISTRATION_MAX_FLUX_FACTOR)
    d_long, x_long = (dr, pr) if long_axis == "row" else (dc, pc)
    d_short = dc if long_axis == "row" else dr
    mid = 0.5 * (shape[0 if long_axis == "row" else 1] - 1)
    design = np.column_stack([np.ones(pr.size), x_long - mid]) if fit_scale else np.ones((pr.size, 1))
    for _ in range(4):
        if int(keep.sum()) < _REGISTRATION_MIN_STARS:
            return CatalogueRegistration(long_axis=long_axis), np.empty((0, 4))
        coef = np.linalg.lstsq(design[keep], d_long[keep], rcond=None)[0]
        res_long = d_long - design @ coef
        shift_short = float(np.median(d_short[keep]))
        res_short = d_short - shift_short
        resid = np.hypot(res_long, res_short)
        scatter = max(1.4826 * float(np.median(resid[keep])), 0.05)
        new_keep = resid < 3.0 * scatter
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    n_used = int(keep.sum())
    if n_used < _REGISTRATION_MIN_STARS:
        return CatalogueRegistration(long_axis=long_axis), np.empty((0, 4))
    shift_long, scale = float(coef[0]), float(coef[1]) if fit_scale else 0.0
    reg = CatalogueRegistration(
        shift_row=shift_long if long_axis == "row" else shift_short,
        shift_col=shift_short if long_axis == "row" else shift_long,
        scale=scale,
        long_axis=long_axis,
        n_stars=n_used,
        rms_pix=float(np.sqrt(np.mean(resid[keep] ** 2))),
        from_wcs=False,
    )
    used = np.column_stack(
        [np.array(obs_row)[keep], np.array(obs_col)[keep], np.array(used_rate)[keep], np.array(used_peak)[keep]]
    )
    return reg, used


def fit_core_width(
    image: np.ndarray, stars: np.ndarray, *, sigma0: float = DEFAULT_CORE_SIGMA_PIX
) -> tuple[float, float]:
    """Fit the Gaussian core width and a global flux scale from measured catalogue stars.

    ``stars`` is the second return of :func:`register_catalogue`. Each star's 7x7
    cutout, minus its edge-ring median, is modelled as ``a G(sigma)`` (unit-integral
    Gaussian at the measured centroid); ``sigma`` minimises the summed squared
    residual relative to the measured flux.
    The flux scale is the median of ``a / catalogue_rate`` (it absorbs a zero-point
    error in the catalogue magnitudes). With fewer than three stars returns
    ``(sigma0, 1.0)``.
    """
    if stars.shape[0] < _REGISTRATION_MIN_STARS:
        return float(sigma0), 1.0
    def per_star(sigma: float) -> tuple[float, np.ndarray]:
        cost, amps = 0.0, []
        for r_obs, c_obs, rate, _ in stars:
            r0, c0 = int(round(r_obs)), int(round(c_obs))
            r_lo, c_lo = max(r0 - 3, 0), max(c0 - 3, 0)
            win = image[r_lo : r0 + 4, c_lo : c0 + 4]
            good = np.isfinite(win)
            if int(good.sum()) < _REGISTRATION_MIN_GOOD_PIXELS:
                continue
            yy = (r_lo + np.arange(win.shape[0]))[:, None] - r_obs
            xx = (c_lo + np.arange(win.shape[1]))[None, :] - c_obs
            gauss = np.exp(-(yy**2 + xx**2) / (2.0 * sigma**2)) / (2.0 * math.pi * sigma**2)
            ring = np.ones(win.shape, dtype=bool)
            ring[1:-1, 1:-1] = False
            ring &= good
            excess = win - (float(np.median(win[ring])) if int(ring.sum()) >= 6 else 0.0)
            g, e = gauss[good], excess[good]
            amp = float(g @ e / (g @ g))
            if amp > 0.0:
                # Residual relative to the measured flux (not the fitted amplitude, which
                # a free background lets grow without bound as the model widens).
                cost += float(np.sum((e - amp * g) ** 2)) / max(float(e.sum()), 1e-9) ** 2
                amps.append(amp / rate)
        return cost, np.array(amps)

    sol = optimize.minimize_scalar(lambda s: per_star(s)[0], bounds=(0.5, 2.5), method="bounded")
    _, ratios = per_star(float(sol.x))
    scale = float(np.median(ratios)) if ratios.size else 1.0
    return float(sol.x), scale


def predict_contaminant_flux(
    col: np.ndarray,
    row: np.ndarray,
    rate: np.ndarray,
    *,
    shape: tuple[int, int],
    profile: HaloProfile,
    target_rate: float,
    sigma_pix: float = DEFAULT_CORE_SIGMA_PIX,
    flux_scale: float = 1.0,
) -> np.ndarray:
    """Predicted e-/s per pixel from catalogue stars other than the target.

    Each star contributes a unit-integral Gaussian core of width ``sigma_pix``
    carrying ``flux_scale * rate`` plus a wing equal to the *target's own fitted
    halo* scaled by the catalogue flux ratio ``rate / target_rate``. This assumes
    the PSF wing is the same for every star (true for the optics; the target's
    saturated core cannot be used, but its wing can). The wing of a bright
    neighbour hundreds of rows away is therefore included, not just its core.
    """
    return predict_contaminant_terms(
        col, row, rate, shape=shape, profile=profile, target_rate=target_rate,
        sigma_pix=sigma_pix, flux_scale=flux_scale,
    )[0]


def predict_contaminant_terms(
    col: np.ndarray,
    row: np.ndarray,
    rate: np.ndarray,
    *,
    shape: tuple[int, int],
    profile: HaloProfile,
    target_rate: float,
    sigma_pix: float = DEFAULT_CORE_SIGMA_PIX,
    flux_scale: float = 1.0,
    variability: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel ``(sum_j c_ij, sum_j (a_j c_ij)^2)`` over the catalogue stars.

    ``c_ij`` is the predicted flux of star ``j`` in pixel ``i`` (see
    :func:`predict_contaminant_flux`) and ``a_j = variability[j]`` its assumed
    fractional variability; the second array is zero when ``variability`` is not
    given. Stars are processed in chunks, so the star-by-pixel matrix is never stored.
    """
    total = np.zeros(shape, dtype=np.float64)
    var_sq = np.zeros(shape, dtype=np.float64)
    yy, xx = np.indices(shape, dtype=np.float64)
    chunk = max(1, 4_000_000 // max(shape[0] * shape[1], 1))
    ratio = rate / float(target_rate)
    for start in range(0, col.size, chunk):
        sl = slice(start, start + chunk)
        dy = yy[None] - row[sl, None, None]
        dx = xx[None] - col[sl, None, None]
        r2 = dx * dx + dy * dy
        core = (flux_scale * rate[sl])[:, None, None] / (2.0 * math.pi * sigma_pix**2)
        core = core * np.exp(-r2 / (2.0 * sigma_pix**2))
        contribution = core + ratio[sl, None, None] * profile.wing(np.sqrt(r2))
        total += np.sum(contribution, axis=0)
        if variability is not None:
            var_sq += np.einsum("j,jyx->yx", np.square(variability[sl]), np.square(contribution))
    return total, var_sq


def contaminant_fraction(
    predicted: np.ndarray, observed: np.ndarray, target_halo: np.ndarray | None = None
) -> np.ndarray:
    """``phi``: predicted catalogue flux over the target's halo flux in each pixel.

    The denominator is the *predicted* target halo ``target_halo`` (the fitted
    ``A r^-alpha`` term, without the offset ``c0``), so ``phi`` is a ratio of two
    model quantities and does not move with a background bias: the observed
    flux is the halo plus sky residual plus contaminants and is close to zero, or
    negative, where the halo is faint. ``observed`` only marks pixels with no data
    (``NaN``). Without a halo model (``target_halo=None``) the observed flux is the
    denominator, infinite where it is not positive.
    """
    denominator = observed if target_halo is None else target_halo
    positive = np.isfinite(denominator) & (denominator > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(positive, predicted / np.where(positive, denominator, 1.0), np.inf)
    phi[predicted <= 0.0] = 0.0
    phi[~np.isfinite(observed)] = np.nan
    return phi


def per_star_ratios(
    flux_sum: np.ndarray, var_sq: np.ndarray, target_halo: np.ndarray, observed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(phi, psi)``: summed contaminant-to-halo ratio and its variability-weighted quadrature sum.

    ``phi_i = sum_j phi_ij`` and ``psi_i = sqrt(sum_j (phi_ij a_j)^2)`` with
    ``phi_ij = c_ij / H_i`` (``H_i`` the predicted target halo). Both are infinite
    where star light falls on a pixel with no predicted target halo, and ``NaN``
    where the pixel has no data.
    """
    phi = contaminant_fraction(flux_sum, observed, target_halo)
    with np.errstate(invalid="ignore"):
        psi = contaminant_fraction(np.sqrt(var_sq), observed, target_halo)
    return phi, psi


def estimate_sigma_phot(flux_rate: np.ndarray, usable: np.ndarray, exposure_s: float) -> float:
    """Photon-limited fractional noise per cadence of the best weighted sum of ``usable`` pixels.

    A weighted sum ``sum_i w_i f_i`` has photon noise ``sqrt(sum_i w_i^2 f_i t) / (t sum_i w_i f_i)``;
    it is smallest for weights proportional to the flux, where it equals
    ``1 / sqrt(t sum_i f_i)``. This is the bound the light curve cannot beat, so it is the
    conservative (smallest) value to use in the variability limit when the caller gives none.
    """
    flux = np.where(usable & np.isfinite(flux_rate), np.maximum(flux_rate, 0.0), 0.0)
    total = float(flux.sum()) * float(exposure_s)
    if not total > 0.0:
        raise ValueError("No positive flux among the usable pixels; cannot estimate sigma_phot.")
    return 1.0 / math.sqrt(total)


# --------------------------------------------------------------------------- reporting


def radius_band_counts(
    radius: np.ndarray, eligible: np.ndarray, r_halo: float | None
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """Counts of eligible pixels with ``r < 10``, ``10 <= r < 20``, ``20 <= r < r_halo``, beyond.

    The band edges are returned too (``r_halo`` is dropped when it is below 20 pixels).
    """
    edges = list(_BAND_EDGES_PIX)
    if r_halo is not None and r_halo > edges[-1]:
        edges.append(float(r_halo))
    bounds = [0.0, *edges, np.inf]
    counts = tuple(
        int(np.sum(eligible & (radius >= lo) & (radius < hi)))
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
    )
    return tuple(edges), counts


def weight_diagnostics(
    weights: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    report: EligibilityReport,
    eligible: np.ndarray,
    mean_flux: np.ndarray,
    *,
    lightcurve: np.ndarray | None = None,
    pos_corr: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
) -> dict[str, float]:
    """Where the optimiser put its weight, for the FITS header. Reported, never tuned to.

    ``weights``, ``rows``, ``cols`` and ``mean_flux`` (time-mean rate per weighted
    pixel) describe the fitted pixels; ``eligible`` is the 2-D mask of pixels the
    optimiser was offered. Returned fractions are of the total weight.
    ``ELWSPIKE`` is the weight on the brightest 5% of the eligible pixels (the
    diffraction spikes), ``ELCONT`` the contaminant fraction of the weighted flux
    ``sum_i w_i phi_i p_i / sum_i w_i p_i``, ``ELDIL`` the realised dilution
    ``sum_i w_i C_i / sum_i w_i H_i`` of the light curve (``C`` predicted contaminant flux, ``H``
    predicted target halo; weights that are all-finite only), and ``ELPCORR1/2`` the Pearson
    correlation of the light curve with ``POS_CORR1/2`` when those exist.
    """
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    out: dict[str, float] = {}
    if not (total > 0.0 and np.isfinite(total)):
        return out
    w = w / total
    prof = report.profile
    if prof is not None:
        radius = np.hypot(rows - prof.row, cols - prof.col)
        out["ELW10"] = float(w[radius <= 10.0].sum())
        out["ELW20"] = float(w[radius <= 20.0].sum())
        out["ELWHALO"] = float(w[radius <= prof.r_halo].sum())
    if report.strap_mask is not None:
        out["ELWSTRAP"] = float(w[report.strap_mask[rows, cols]].sum())
    if report.median_image is not None and np.any(eligible):
        image = report.median_image
        cut = float(np.nanpercentile(image[eligible], 95.0))
        out["ELWSPIKE"] = float(w[image[rows, cols] >= cut].sum())
    if report.contaminant_fraction is not None:
        phi = report.contaminant_fraction[rows, cols]
        flux = np.asarray(mean_flux, dtype=np.float64)
        denom = float(np.sum(w * flux))
        if denom > 0.0:
            out["ELCONT"] = float(np.sum(w * np.nan_to_num(phi) * flux) / denom)
    if report.contaminant_fraction is not None and report.target_halo is not None:
        # Realised dilution of the light curve: sum_i w_i C_i / sum_i w_i H_i, with
        # C_i = phi_i H_i the predicted contaminant flux and H_i the predicted target halo.
        halo = report.target_halo[rows, cols]
        phi = report.contaminant_fraction[rows, cols]
        denom = float(np.sum(w * halo))
        if denom > 0.0 and np.all(np.isfinite(phi)):
            out["ELDIL"] = float(np.sum(w * phi * halo) / denom)
    if lightcurve is not None:
        lc = np.asarray(lightcurve, dtype=np.float64)
        for name, series in zip(("ELPCORR1", "ELPCORR2"), pos_corr, strict=True):
            if series is None or np.shape(series) != lc.shape:
                continue
            s = np.asarray(series, dtype=np.float64)
            ok = np.isfinite(lc) & np.isfinite(s)
            if int(ok.sum()) > 10 and np.std(lc[ok]) > 0.0 and np.std(s[ok]) > 0.0:
                out[name] = float(np.corrcoef(lc[ok], s[ok])[0, 1])
    return out
