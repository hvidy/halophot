"""Find the target on the stamp and fit the radial profile of its halo."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, optimize

from ._warn import warn_user
from .observation import robust_sigma

#: Allowed range of the halo exponent ``alpha`` in ``A r^-alpha + c0``.
ALPHA_BOUNDS: tuple[float, float] = (0.8, 4.5)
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
_CORE_WIDTH_FRACTION = 0.7  # rows at least this fraction of the widest row belong to the core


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
        # Each saturated pixel adds 1, so that a blob of NaN pixels still has some weight.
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
    # Mean of 3x3 pixels, so that a single hot pixel does not win.
    smooth = ndimage.uniform_filter(np.nan_to_num(image, nan=-np.inf, posinf=0.0), size=3)
    row, col = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    return float(row), float(col)


def _radial_bins(radius: np.ndarray, flux: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        out_r.append(float(np.median(radius[sel])))
        out_f.append(med)
        statistical = robust_sigma(f_bin) / math.sqrt(sel.sum())
        # Add a fixed fraction of the flux in quadrature, or the bright inner bins would rule the
        # fit.
        out_s.append(math.hypot(statistical, _PROFILE_SYSTEMATIC_FRAC * med))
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
        # p = (log10 of the amplitude, alpha, constant offset).
        model = 10.0 ** p[0] * r_b ** (-p[1]) + p[2]
        return (model - f_b) / s_b

    best = None
    lower = [-3.0, ALPHA_BOUNDS[0], -20.0 * sky]
    upper = [15.0, ALPHA_BOUNDS[1], 20.0 * sky]
    # Start from several slopes and keep the best fit. "soft_l1" gives outlying bins less pull.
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


def fit_or_warn(
    image: np.ndarray,
    centre: tuple[float, float],
    usable: np.ndarray,
    sky: float,
    fraction: float,
) -> HaloProfile | None:
    """:func:`fit_halo_profile`, but ``None`` and a warning if the stamp does not allow a fit."""
    try:
        return fit_halo_profile(image, centre, usable, sky=sky, fraction=fraction)
    except ValueError as exc:
        warn_user(
            f"Halo profile fit failed ({exc}); pixels are not limited to where the halo is "
            "bright enough, and the light of other stars is judged without a model of the "
            "target. Look at the weight map, and check that the sky was subtracted."
        )
        return None


@dataclass(frozen=True)
class TargetHalo:
    """The target in the median image: where it is, and the profile of its halo."""

    #: Median background-subtracted image, e-/s.
    image: np.ndarray
    #: ``(row, col)`` of the target.
    centre: tuple[float, float]
    #: Finite, unsaturated pixels whose flux can be trusted.
    usable: np.ndarray
    #: Sky level, e-/s per pixel.
    sky: float
    #: ``None`` when the fit failed.
    profile: HaloProfile | None

    @property
    def radius(self) -> np.ndarray:
        """Distance (pixels) of every pixel from the target."""
        rows, cols = np.indices(self.image.shape, dtype=np.float64)
        return np.hypot(rows - self.centre[0], cols - self.centre[1])


def measure_halo(
    image: np.ndarray,
    saturated: np.ndarray,
    usable: np.ndarray,
    *,
    sky: float,
    fraction: float,
    wcs_position: tuple[float, float] | None,
) -> TargetHalo:
    """Locate the target in the median ``image`` and fit its halo to the ``usable`` pixels."""
    centre = locate_target(image, saturated, wcs_position)
    usable = usable & np.isfinite(image)
    profile = fit_or_warn(image, centre, usable, sky, fraction)
    if profile and not ALPHA_BOUNDS[0] + 0.05 < profile.alpha < ALPHA_BOUNDS[1] - 0.05:
        warn_user(
            f"The fitted halo exponent alpha = {profile.alpha:.2f} is at the edge of its allowed "
            f"range {ALPHA_BOUNDS}, so the radius r_halo = {profile.r_halo:.1f} px out to which "
            "pixels are used is uncertain. The median image probably has a background gradient: "
            "check the sky subtraction, and compare with another halo_fraction."
        )
    return TargetHalo(image, centre, usable, sky, profile)
