"""Choose the pixels and cadences that the optimiser may use.

:func:`build_halo_masks` is a list of steps, run in order. Each step looks at the data and
writes what it found into one :class:`_Selection`: a cadence that is dropped, or a set of
pixels that is removed, always under a name that says why. To change a criterion, find its
step; to add one, write a new step and give it a name in
:data:`halophot.eligibility.REMOVED_CARDS`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS
from scipy import ndimage

from ._contract import PixelQuality
from ._warn import warn_user
from .catalogue import (
    Stars,
    add_gaia,
    background_star_mask,
    find_stars,
    mask_background_stars,
    pixel_scale_arcsec,
    remove_stars,
    sky_position,
)
from .config import (
    DEFAULT_EXCLUDE_QUALITY,
    LEGACY_EXCLUDE_QUALITY,
    SUPERPIXEL_MODES,
    MaskConfig,
)
from .contaminants import ContaminantCut, cut_contaminants
from .cosmic_rays import cosmic_ray_cadences, cosmic_rays_expected
from .eligibility import EligibilityReport, explain_no_pixels, make_report
from .halo_profile import TargetHalo, measure_halo
from .observation import (
    KEPLER,
    KEPLER_SAT_RATE_E_PER_S,
    MAX_POINTING_OFFSET_PIX,
    TESS_SAT_RATE_E_PER_S,
    Cube,
    Detector,
    Observation,
    PixelStats,
    detector_for,
    exposure_seconds,
    median_image,
    nan_reduce,
    percentile_image,
    pixel_stats,
)
from .sky import _sky_level, glare_cadences, sky_only_pixels
from .tpf import estimate_target_mag

__all__ = [
    "DEFAULT_EXCLUDE_QUALITY",
    "KEPLER_SAT_RATE_E_PER_S",
    "LEGACY_EXCLUDE_QUALITY",
    "SUPERPIXEL_MODES",
    "TESS_SAT_RATE_E_PER_S",
    "HaloMaskResult",
    "MaskConfig",
    "build_halo_masks",
    "mask_background_stars",
    "remove_stars",
]

#: A cadence with a pixel below this (e-/s) is a negative glitch, unless ``minflux`` is set.
_GLITCH_LEVEL = -100.0
_MIN_FINITE_FRACTION = 0.85  # of the kept cadences, for a pixel to be offered
_FAR_TOO_MANY_GLITCHES = 0.10  # of the cadences: then a few bad pixels are to blame
#: Options that the caller applies before or after the masking, not :func:`build_halo_masks`.
_NOT_MASKING_OPTIONS = {"aperture_mask", "rr", "sub", "superpixels", "full_well_rate"}


@dataclass(frozen=True)
class HaloMaskResult:
    """Spatial and temporal masks constructed for halo weight optimization.

    ``cadence_mask`` is ``True`` for the cadences that are kept. The four
    ``*_cadence_mask`` fields say why the others were dropped: each is ``True``
    where that step removed a cadence the earlier steps had kept, so they never
    overlap and, together with the ``cadence_quality_mask`` passed in, account
    for every dropped cadence.
    """

    pixel_mask: np.ndarray
    cadence_mask: np.ndarray
    saturated_mask: np.ndarray
    quality_excluded_mask: np.ndarray
    snr_excluded_mask: np.ndarray
    source_excluded_mask: np.ndarray
    #: Pixels that hold only subtracted sky.
    sky_excluded_mask: np.ndarray
    #: Per-criterion pixel counts, halo profile, catalogue registration and the
    #: contaminant fractions behind the cuts (see :class:`~halophot.eligibility.EligibilityReport`).
    eligibility: EligibilityReport
    #: Dropped: pointing more than 5 px from the median, or a non-finite ``POS_CORR``.
    pointing_cadence_mask: np.ndarray
    #: Dropped: scattered-light (Earthshine) glare.
    glare_cadence_mask: np.ndarray
    #: Dropped: a halo pixel was non-finite or below ``minflux`` at this cadence.
    glitch_cadence_mask: np.ndarray
    #: Dropped: a cosmic ray dominated the whole stamp at this cadence.
    cosmic_ray_cadence_mask: np.ndarray


@dataclass
class _Selection:
    """The pixels and cadences still in play, and why the others are not."""

    obs: Observation
    config: MaskConfig
    #: ``True`` for the cadences still kept.
    kept: np.ndarray
    #: Reason -> the cadences that step dropped.
    dropped: dict[str, np.ndarray] = field(default_factory=dict)
    #: Criterion (a key of ``REMOVED_CARDS``) -> every pixel that fails it.
    removed: dict[str, np.ndarray] = field(default_factory=dict)
    #: Pixels offered to the optimiser; set by :func:`_offer_pixels`, then only shrinks.
    offered: np.ndarray | None = None
    #: Pixel statistics over the kept cadences, and the fewest cadences worth keeping.
    stats: PixelStats | None = None
    min_cadences: int = 0
    #: Saturated pixels, before they are grown into the "saturated" mask.
    saturated_core: np.ndarray | None = None
    halo: TargetHalo | None = None
    contaminants: ContaminantCut | None = None
    #: ``(number of quiet cadences, source)`` of the sky level.
    sky: tuple[int, str] = (0, "")

    @property
    def shape(self) -> tuple[int, int]:
        """``(n_rows, n_columns)``."""
        return self.obs.flux.shape[1:]

    @property
    def detector(self) -> Detector:
        """The telescope's detector: by ``mission``, else by the pixel size of the WCS."""
        return detector_for(self.obs.mission, pixel_scale_arcsec(self.obs.wcs))

    @property
    def cadences(self) -> np.ndarray:
        """Indices of the cadences still kept."""
        return np.flatnonzero(self.kept)

    @property
    def glitch_level(self) -> float:
        """Flux (e-/s) below which a pixel counts as glitched."""
        return _GLITCH_LEVEL if self.config.minflux is None else float(self.config.minflux)

    def drop(self, reason: str, cadences: np.ndarray) -> None:
        """Drop the cadences with these indices."""
        self.dropped[reason] = np.zeros(self.kept.size, dtype=bool)
        self.dropped[reason][cadences] = True
        self.kept[cadences] = False

    def drop_if_enough_remain(self, reason: str, bad: np.ndarray) -> bool:
        """Drop the ``bad`` ones of the kept cadences, unless too few would be left."""
        possible = bool(np.any(bad)) and int(np.sum(~bad)) >= max(2, self.min_cadences)
        if possible:
            self.drop(reason, self.cadences[bad])
        return possible

    def measure_pixels(self, when: str) -> None:
        """Compute the pixel statistics of the kept cadences."""
        cadences = self.cadences
        self.stats = pixel_stats(self.obs.flux, cadences, self.glitch_level)
        # Later cuts must leave at least this many cadences: 60, or half of a very short series.
        self.min_cadences = min(60, (cadences.size - 1) // 2)
        self.removed["no_data"] = ~self.stats.has_data
        if not np.any(self.stats.has_data & ~self.removed["outside_aperture"]):
            raise ValueError(f"No finite pixels exist inside aperture_mask on {when} cadences.")


def build_halo_masks(
    flux: np.ndarray,
    *,
    config: MaskConfig | None = None,
    flux_err: np.ndarray | None = None,
    flux_bkg: np.ndarray | None = None,
    bkgsub: bool = True,
    pixel_quality: np.ndarray | None = None,
    aperture_mask: np.ndarray | None = None,
    cadence_quality_mask: np.ndarray | None = None,
    pos_corr1: np.ndarray | None = None,
    pos_corr2: np.ndarray | None = None,
    wcs: WCS | None = None,
    target_coord: SkyCoord | tuple[float, float] | None = None,
    target_mag: float | None = None,
    obs_time: Time | str | float | None = None,
    mission: str | None = None,
    dt_days: float | None = None,
    times: np.ndarray | None = None,
    crmiten: bool | None = None,
    flux_scale: float = 1.0,
    flux_err_scale: float = 1.0,
    flux_bkg_scale: float = 1.0,
    **options: Any,
) -> HaloMaskResult:
    """Choose the pixels and cadences to use, from the data of one stamp.

    The arguments listed here describe the data. How to choose is set by ``config``, or by
    any :class:`~halophot.MaskConfig` field given as a keyword (a keyword wins over
    ``config``). The fields ``rr``, ``sub``, ``superpixels`` and ``full_well_rate`` are
    for :func:`~halophot.extract_halo_lightcurve` and have no effect here.

    Args:
        flux: ``(n_cadences, n_rows, n_columns)`` cube; ``flux * flux_scale`` is in e-/s.
        flux_err, flux_bkg: Cubes of the same shape, with their own scales.
        bkgsub: Whether ``flux_bkg`` is already subtracted from ``flux``.
        pixel_quality: ``(n_rows, n_columns)`` array of :class:`~halophot.PixelQuality` bits.
        aperture_mask: Pixels that may be used at all; ``config.aperture_mask`` if not given.
        cadence_quality_mask: Cadences that may be used at all.
        pos_corr1, pos_corr2: Pointing offsets in pixels.
        wcs, target_coord, target_mag, obs_time: Needed to place catalogue stars.
        mission, dt_days: Set the saturation level, zero point and exposure time. Without
            ``mission``, a ``wcs`` with pixels under 10 arcsec means *Kepler*, else *TESS*.
        times: Time of every cadence in days; finds data gaps.
        crmiten: The FITS keyword ``CRMITEN``. Cosmic rays are looked for when it is
            ``False`` or the cadence is 45 s or faster.

    The result's ``eligibility`` field reports what each criterion removed.
    """
    config = _with_options(config, options)
    obs = _observation(
        flux,
        flux_scale,
        flux_bkg,
        flux_bkg_scale,
        pixel_quality,
        times,
        background_subtracted=bkgsub,
        wcs=wcs if wcs is not None and wcs.has_celestial else None,
        target_coord=sky_position(target_coord),
        target_mag=config.target_mag if target_mag is None else target_mag,
        obs_time=obs_time,
        mission=mission,
        dt_days=None if dt_days is None else float(dt_days),
        cosmic_rays_mitigated=crmiten,
    )
    n_cadences = obs.flux.shape[0]
    s = _Selection(
        obs, config, kept=_given_mask("cadence_quality_mask", cadence_quality_mask, (n_cadences,))
    )
    if aperture_mask is None:
        aperture_mask = _aperture_from_config(config)
    s.removed["outside_aperture"] = ~_given_mask("aperture_mask", aperture_mask, s.shape)

    # Cadences and pixels that are bad whatever star is observed.
    _drop_bad_pointing(s, pos_corr1, pos_corr2)
    s.measure_pixels("valid")
    s.removed["quality_flags"] = obs.has_flag(config.exclude_quality)
    stars = _load_stars(s)
    _find_saturation(s)
    # Pixels with too little light from the target, or too much from other stars.
    if stars is not None or config.halo_fraction is not None:
        _find_halo(s)
    if stars is not None:
        _remove_contaminated(s, stars)
    if config.halo_fraction is not None:
        _remove_beyond_halo(s)
    if config.minflux is not None:
        _remove_below_minflux(s)
    # What is left is offered to the optimiser, less the pixels and cadences that misbehave.
    _offer_pixels(s)
    _remove_sky_pixels(s)
    if not np.any(s.offered):
        raise explain_no_pixels("spatial quality and saturation masking", s.removed, s.contaminants)
    _drop_glitches(s)
    _drop_cosmic_rays(s)
    _remove_noisy_pixels(s, flux_err, flux_err_scale)
    if not np.any(s.offered):
        raise explain_no_pixels("spatial masking and min_snr filtering", s.removed, s.contaminants)
    return _result(s)


# --------------------------------------------------------------------------- the input


def _with_options(config: MaskConfig | None, options: dict[str, Any]) -> MaskConfig:
    """``config`` with the keyword ``options`` applied on top."""
    known = {f.name for f in dataclasses.fields(MaskConfig)} - _NOT_MASKING_OPTIONS
    for name in options:
        if name not in known:
            raise TypeError(f"build_halo_masks() got an unexpected keyword argument {name!r}")
    return dataclasses.replace(config or MaskConfig(), **options)


def _aperture_from_config(config: MaskConfig) -> np.ndarray | None:
    """The boolean array in ``config.aperture_mask``; ``None`` for ``"all"``."""
    if not isinstance(config.aperture_mask, str):
        return config.aperture_mask
    if config.aperture_mask != "all":
        raise ValueError(
            f"aperture_mask={config.aperture_mask!r} needs a TargetPixelFile; "
            "give build_halo_masks a boolean array."
        )
    return None


def _given_mask(name: str, mask: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    """A copy of the user's boolean ``mask``, or all ``True`` without one."""
    if mask is None:
        return np.ones(shape, dtype=bool)
    mask = np.array(mask, dtype=bool)
    if mask.shape != shape:
        raise ValueError(f"{name} shape {mask.shape} does not match {shape}.")
    return mask


def _observation(
    flux: np.ndarray,
    flux_scale: float,
    background: np.ndarray | None,
    background_scale: float,
    pixel_quality: np.ndarray | None,
    times: np.ndarray | None,
    **facts: Any,
) -> Observation:
    """Check the shapes of the arrays and put them together."""
    flux = np.asarray(flux)
    if flux.ndim != 3:
        raise ValueError(f"flux must be 3D (N_cad, ny, nx), got shape {flux.shape}.")
    if flux.shape[0] < 2:
        raise ValueError(f"At least 2 cadences are required, got N_cad={flux.shape[0]}.")
    if background is not None:
        background = np.asarray(background)
        if background.shape != flux.shape:
            raise ValueError(f"flux_bkg shape {background.shape} does not match {flux.shape}.")
    shape = flux.shape[1:]
    if pixel_quality is None:
        pixel_quality = np.zeros(shape, dtype=np.uint16)
    pixel_quality = np.asarray(pixel_quality, dtype=np.uint16)
    if pixel_quality.shape != shape:
        raise ValueError(
            f"pixel_quality shape {pixel_quality.shape} does not match spatial shape {shape}."
        )
    if np.shape(times) != flux.shape[:1]:
        times = None
    return Observation(
        flux=Cube(flux, flux_scale),
        background=None if background is None else Cube(background, background_scale),
        pixel_quality=pixel_quality,
        times=None if times is None else np.asarray(times, dtype=np.float64),
        **facts,
    )


# --------------------------------------------------------------------------- the steps


def _drop_bad_pointing(
    s: _Selection, pos_corr1: np.ndarray | None, pos_corr2: np.ndarray | None
) -> None:
    """Drop cadences pointed more than 5 pixels from the median position."""
    if np.shape(pos_corr1) == np.shape(pos_corr2) == s.kept.shape and np.any(s.kept):
        x = np.asarray(pos_corr1, dtype=np.float64)[s.kept]
        y = np.asarray(pos_corr2, dtype=np.float64)[s.kept]
        known = np.isfinite(x) & np.isfinite(y)
        if np.sum(known) >= 0.8 * known.size:
            offset = np.hypot(x - np.nanmedian(x), y - np.nanmedian(y))
            s.drop("pointing", s.cadences[~(known & (offset < MAX_POINTING_OFFSET_PIX))])
    if not np.any(s.kept):
        raise ValueError("No valid cadences survived quality and pointing filtering.")


def _load_stars(s: _Selection) -> Stars | None:
    """Load the catalogue stars, if they are wanted.

    The older ``"local_contrast"`` rule (also used with an explicit ``mag_limit``) needs only
    the image, so it removes its pixels here and returns no stars.
    """
    obs, config = s.obs, s.config
    if not config.remove_contaminants and config.catalog_table is None:
        return None
    if obs.wcs is None:
        raise ValueError(
            "Contaminant star masking requested, but no valid celestial WCS was provided."
        )
    if obs.target_mag is None:
        mag = estimate_target_mag(
            flux=obs.flux.data, detector=s.detector, flux_scale=obs.flux.scale
        )
        obs = s.obs = dataclasses.replace(obs, target_mag=mag)
    target = dict(target=obs.target_coord, obs_time=obs.obs_time)
    if config.contaminant_rule == "local_contrast" or config.mag_limit is not None:
        s.removed["contaminated"] = background_star_mask(
            obs.wcs,
            s.shape,
            config,
            target_mag=obs.target_mag,
            local_flux=median_image(obs.flux, s.cadences, add_sky=obs.sky_to_restore),
            mission=obs.mission,
            **target,
        )
        return None
    stars = find_stars(obs.wcs, s.shape, config, target_mag=obs.target_mag, **target)
    if stars is not None and config.contaminant_rule == "per_star":
        stars = add_gaia(stars, obs.wcs, config, **target)
    return stars


def _find_saturation(s: _Selection) -> None:
    """Find saturated pixels and grow them a little, to include what bled out of them.

    A pixel is saturated if the 99th percentile of what the detector saw (sky included)
    reaches the full-well rate. Scattered light can do that to every pixel, so cadences with
    strong glare are dropped first. With ``thresh`` between 0 and 1 a pixel is saturated if
    its maximum exceeds that fraction of the brightest pixel instead; 1 or more means never.
    """
    obs, config = s.obs, s.config
    core = np.zeros(s.shape, dtype=bool)
    level = config.auto_sat_level
    level = s.detector.saturation_rate if level is None else float(level)
    if config.thresh is not None and config.thresh >= 0.0:
        if config.thresh < 1.0:
            brightest = float(np.max(s.stats.maximum[s.stats.has_data]))
            core = s.stats.has_data & (s.stats.maximum > float(config.thresh) * brightest)
    elif level > 0.0:
        glare = glare_cadences(
            obs,
            s.cadences,
            s.stats.has_data & ~s.removed["outside_aperture"],
            ~s.removed["quality_flags"],
            s.stats.mean,
            level,
        )
        if s.drop_if_enough_remain("glare", glare):
            s.measure_pixels("glare-cleaned")
        # The well fills with star and sky together. The 99th percentile passes over rare spikes.
        peak = percentile_image(obs.flux, s.cadences, 99.0, add_sky=obs.sky_to_restore)
        core = np.isfinite(peak) & (peak >= level)
    s.saturated_core = core
    s.removed["saturated"] = ndimage.binary_dilation(
        core, structure=np.ones(config.bleed_dilation, dtype=bool)
    )


def _find_halo(s: _Selection) -> None:
    """Locate the target in the median image and fit the profile of its halo."""
    obs, config = s.obs, s.config
    image = median_image(obs.flux, s.cadences)
    if not obs.background_subtracted and obs.background is not None:
        image = image - median_image(obs.background, s.cadences)
    data, scale = (
        (None, 1.0) if obs.background is None else (obs.background.data, obs.background.scale)
    )
    sky, n_quiet, source = _sky_level(data, s.cadences, scale, config.sky_level)
    s.sky = n_quiet, source
    position = None
    if obs.wcs is not None and obs.target_coord is not None:
        col, row = obs.wcs.celestial.world_to_pixel(obs.target_coord)
        position = float(row), float(col)
    # Pixels whose flux is not simply the star's halo must not be used in the fit of the profile.
    not_measurable = (
        s.removed["outside_aperture"]
        | s.removed["no_data"]
        | s.removed["saturated"]
        | obs.has_flag(PixelQuality.SAT_BLEED | PixelQuality.SMEAR_UNRESOLVED)
    )
    s.halo = measure_halo(
        image,
        s.saturated_core,
        ~not_measurable,
        sky=sky,
        fraction=0.1 if config.halo_fraction is None else float(config.halo_fraction),
        wcs_position=position,
    )


def _remove_contaminated(s: _Selection, stars: Stars) -> None:
    """Remove pixels with too much light from other stars."""
    cut = cut_contaminants(
        s.halo,
        stars,
        s.obs.target_mag,
        s.removed["saturated"],
        s.detector,
        s.config,
        exposure_seconds(s.obs.dt_days, default=120.0),
    )
    if cut is not None:
        s.contaminants = cut
        s.removed["contaminated"] = cut.contaminated
        s.halo = dataclasses.replace(s.halo, profile=cut.profile)


def _remove_beyond_halo(s: _Selection) -> None:
    """Remove pixels where the target's halo is fainter than ``halo_fraction`` of the sky."""
    if s.halo.profile is not None:
        s.removed["beyond_halo"] = s.halo.radius > s.halo.profile.r_halo


def _remove_below_minflux(s: _Selection) -> None:
    """Remove pixels that fall below ``minflux`` in any cadence (1% once the sky is subtracted)."""
    # Once the sky is subtracted, noise alone can take a faint pixel below minflux now and then.
    allowed = s.stats.n_finite // 100 if s.obs.background_subtracted else 0
    s.removed["below_minflux"] = s.stats.has_data & (s.stats.n_low > allowed)


def _offer_pixels(s: _Selection) -> None:
    """Offer every pixel that passes the criteria and is finite in at least 85% of cadences.

    If no pixel does, try again with those limits relaxed that do not make a pixel unusable:
    the ``BKG_USED`` flag, then the 85%.
    """
    removed, n_finite = s.removed, s.stats.n_finite
    enough = max(s.min_cadences + 1, math.ceil(_MIN_FINITE_FRACTION * s.cadences.size))
    few = s.min_cadences + 1
    flagged = removed["quality_flags"]
    flagged_but_sky = s.obs.has_flag(int(s.config.exclude_quality) & ~int(PixelQuality.BKG_USED))
    note = (
        " Note that bkgsub=True background subtraction was fitted over these active pixels."
        if s.obs.background_subtracted
        else ""
    )
    attempts = [
        (flagged, enough, ""),
        (
            flagged_but_sky,
            enough,
            "PixelQuality.BKG_USED consumed all remaining unsaturated pixels; "
            f"relaxing BKG_USED exclusion so halo extraction can proceed.{note}",
        ),
        (
            flagged,
            few,
            "No candidate halo pixels were finite on >= 85% of valid cadences; "
            f"falling back to fin_counts > {s.min_cadences}.",
        ),
        (
            flagged_but_sky,
            few,
            "PixelQuality.BKG_USED and the 85% finite-cadence filter consumed all "
            "remaining unsaturated pixels; relaxing both so halo extraction can "
            f"proceed.{note}",
        ),
    ]
    for flags, needed, warning in attempts:
        removed["quality_flags"] = flags
        removed["too_few_cadences"] = n_finite < needed
        s.offered = ~np.any(list(removed.values()), axis=0)
        if np.any(s.offered):
            if warning:
                warn_user(warning)
            return
    removed["quality_flags"], removed["too_few_cadences"] = flagged, n_finite < enough


def _remove_sky_pixels(s: _Selection) -> None:
    """Remove pixels that hold only background-subtracted sky, if at least two others remain."""
    if not (s.obs.background_subtracted and s.config.exclude_zero_mean_sky):
        return
    default = 1800.0 if s.detector is KEPLER else 120.0
    exposure = exposure_seconds(s.obs.dt_days, default)
    only_sky = sky_only_pixels(s.obs.flux, s.cadences, s.offered, exposure)
    if np.any(only_sky) and np.sum(s.offered & ~only_sky) >= 2:
        s.removed["zero_mean_sky"] = only_sky
        s.offered = s.offered & ~only_sky


def _drop_glitches(s: _Selection) -> None:
    """Drop cadences where an offered pixel is missing or strongly negative.

    If that would cost more than 10% of the cadences a few pixels are to blame, and those are
    removed first.
    """
    complete, clean = _complete_and_clean(s)
    if np.sum(complete & ~clean) > _FAR_TOO_MANY_GLITCHES * np.sum(complete):
        glitchy = _glitchy_pixels(s)
        if np.any(glitchy):
            s.removed["glitchy"] = glitchy
            s.offered = s.offered & ~glitchy
            complete, clean = _complete_and_clean(s)
    if not np.any(complete):
        raise ValueError("No cadences with all-finite candidate halo pixels survived.")
    # If too few cadences are free of glitches, ask only that every pixel is finite.
    keep = clean if np.sum(clean) >= max(2, s.min_cadences) else complete
    s.drop("glitch", s.cadences[~keep])


def _complete_and_clean(s: _Selection) -> tuple[np.ndarray, np.ndarray]:
    """Kept cadences where every offered pixel is finite, and those where none is glitched."""
    complete, clean = np.ones((2, s.cadences.size), dtype=bool)
    for where, values in s.obs.flux.blocks(s.cadences, *np.nonzero(s.offered)):
        finite = np.isfinite(values)
        complete[where] = np.all(finite, axis=1)
        clean[where] = np.all(finite & (values >= s.glitch_level), axis=1)
    return complete, clean


def _glitchy_pixels(s: _Selection) -> np.ndarray:
    """Offered pixels with glitches of their own.

    A cadence where 20% of the pixels are low is a bad frame, and not held against them. If
    fewer than two pixels are free of glitches, the best ones are let through.
    """
    rows, cols = np.nonzero(s.offered)
    glitchy = np.zeros(s.shape, dtype=bool)
    if rows.size <= 2:
        return glitchy
    n_glitches = np.zeros(rows.size, dtype=np.int64)
    bad_frame = max(2, math.ceil(0.20 * rows.size))
    for _, values in s.obs.flux.blocks(s.cadences, rows, cols):
        low = np.isfinite(values) & (values < s.glitch_level)
        n_glitches += np.sum(low[np.sum(low, axis=1) < bad_frame], axis=0)
    bad = n_glitches > 0
    if np.sum(~bad) < 2:
        n_best = max(2, int(np.sum(n_glitches <= 1)))
        bad[np.argsort(n_glitches, kind="stable")[:n_best]] = False
    glitchy[rows, cols] = bad
    return glitchy


def _drop_cosmic_rays(s: _Selection) -> None:
    """Drop the few cadences dominated by a cosmic ray, if no one removed them on board."""
    rows, cols = np.nonzero(s.offered)
    expected = cosmic_rays_expected(s.obs.dt_days, s.obs.cosmic_rays_mitigated)
    if s.config.mask_cosmic_rays and expected and rows.size >= 5:
        hit = cosmic_ray_cadences(s.obs, s.cadences, rows, cols)
        s.drop_if_enough_remain("cosmic_ray", hit)


def _remove_noisy_pixels(s: _Selection, flux_err: np.ndarray | None, err_scale: float) -> None:
    """Remove pixels with a signal-to-noise ratio below ``min_snr`` in a 2-minute exposure.

    The noise is the median ``flux_err``, or without one the photon noise of the star and
    the subtracted background.
    """
    min_snr = float(s.config.min_snr)
    if min_snr <= 0.0:
        return
    obs, cadences = s.obs, s.cadences
    rows, cols = np.nonzero(s.offered)
    signal = np.zeros(rows.size)
    for _, values in obs.flux.blocks(cadences, rows, cols):
        signal += np.sum(values, axis=0)
    signal /= cadences.size
    if flux_err is not None:
        flux_err = np.asarray(flux_err)
        if flux_err.shape != obs.flux.shape:
            raise ValueError(f"flux_err shape {flux_err.shape} does not match {obs.flux.shape}.")
        errors = Cube(flux_err, err_scale).read(cadences, rows, cols)
        errors = np.where(np.isfinite(errors) & (errors > 0.0), errors, np.nan)
        to_2min = math.sqrt(120.0 / exposure_seconds(obs.dt_days, default=1800.0))
        snr = signal / nan_reduce(np.nanmedian, errors) * to_2min
    else:
        sky = np.zeros(rows.size)
        if obs.sky_to_restore is not None:
            level = obs.sky_to_restore.read(cadences, rows, cols)
            level = nan_reduce(np.nanmedian, np.where(np.isfinite(level), level, np.nan))
            sky = np.maximum(np.nan_to_num(level, nan=0.0), 0.0)
        # Photon noise of a rate (e-/s) measured for t seconds: sqrt(rate / t), here with t = 120 s.
        noise = np.sqrt((np.maximum(signal, 0.0) + sky) / 120.0)
        snr = np.where(noise > 0.0, signal / np.where(noise > 0.0, noise, 1.0), 0.0)
    noisy = np.zeros(s.shape, dtype=bool)
    noisy[rows, cols] = snr < min_snr  # an unknown noise (NaN) is not held against a pixel
    s.removed["low_snr"] = noisy
    s.offered = s.offered & ~noisy


def _result(s: _Selection) -> HaloMaskResult:
    """Collect the masks and the report."""
    no_pixels, no_cadences = np.zeros(s.shape, dtype=bool), np.zeros(s.kept.size, dtype=bool)
    strap = s.obs.has_flag(PixelQuality.STRAP_COL)
    return HaloMaskResult(
        pixel_mask=s.offered,
        cadence_mask=s.kept,
        saturated_mask=s.removed["saturated"],
        quality_excluded_mask=s.removed["quality_flags"],
        snr_excluded_mask=s.removed.get("low_snr", no_pixels),
        source_excluded_mask=s.removed.get("contaminated", no_pixels),
        sky_excluded_mask=s.removed.get("zero_mean_sky", no_pixels),
        eligibility=make_report(s.removed, s.offered, strap, s.halo, s.contaminants, s.sky),
        pointing_cadence_mask=s.dropped.get("pointing", no_cadences),
        glare_cadence_mask=s.dropped.get("glare", no_cadences),
        glitch_cadence_mask=s.dropped.get("glitch", no_cadences),
        cosmic_ray_cadence_mask=s.dropped.get("cosmic_ray", no_cadences),
    )
