"""The masking options, :class:`MaskConfig`, and their default values."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from astropy.table import Table

from ._contract import PixelQuality
from .variability import DEFAULT_VARIABILITY_CLASS, DEFAULT_VARIABILITY_FLOOR

DEFAULT_EXCLUDE_QUALITY: PixelQuality = (
    PixelQuality.SAT_BLEED
    | PixelQuality.SMEAR_UNRESOLVED
    | PixelQuality.SOURCE_MASK
    | PixelQuality.BKG_USED
)
#: The set used before strap columns stopped being fatal (for comparison runs).
LEGACY_EXCLUDE_QUALITY: PixelQuality = DEFAULT_EXCLUDE_QUALITY | PixelQuality.STRAP_COL

#: Default contaminant fraction ``eps`` when the caller cannot supply a science-based
#: value (see :func:`halophot.contaminants.contaminant_tolerance`).
DEFAULT_CONTAMINANT_TOLERANCE: float = 4e-3
DEFAULT_DILUTION_LIMIT: float = 0.02
DEFAULT_GAIA_MAG_LIMIT: float = 16.0
CONTAMINANT_RULES: tuple[str, ...] = ("per_star", "tolerance", "local_contrast")
#: Accepted values of ``MaskConfig.superpixels``.
SUPERPIXEL_MODES: tuple[str, ...] = ("none", "contained")


@dataclass(frozen=True)
class MaskConfig:
    """Structured spatial and cadence masking options for :func:`extract_halo_lightcurve`.

    Pixel eligibility is physical. ``halo_fraction`` (``f_h``, default 0.1) offers
    a pixel only where the target's fitted halo is above ``f_h`` times the sky
    (``None`` turns the floor off); the sky comes from ``FLUX_BKG`` when present,
    else ``sky_level`` (e-/s per pixel). ``contaminant_rule="per_star"`` (the default)
    registers the catalogue to the image (``register_catalogue``), predicts each star's
    flux in each pixel and keeps a pixel only if the summed contaminant-to-halo ratio is at
    most ``dilution_limit`` (0.02) and the quadrature sum of each star's ratio times its
    assumed variability is at most ``sqrt(0.2) * sigma_phot`` (see
    :func:`halophot.contaminants.cut_contaminants`); the variability of a star comes from
    Gaia (``gaia_table``, :mod:`halophot.variability`) and is ``variability_class`` for
    every star without it. ``"tolerance"`` is the single-limit rule: drop a pixel when
    contaminants exceed ``contaminant_tolerance`` of the predicted target halo.
    ``"local_contrast"`` is the previous 5-magnitude rule, kept for comparison. ``prf_sigma_pix`` fixes the
    Gaussian core width of a catalogue star (default: fit, starting at 0.9).
    ``minflux`` (e-/s) is an optional extra floor, off by default. The previous
    behaviour is ``halo_fraction=None, contaminant_rule="local_contrast",
    minflux=-100, exclude_quality=LEGACY_EXCLUDE_QUALITY``.

    The remaining fields, grouped by purpose (every one can also be passed to
    :func:`extract_halo_lightcurve` as a keyword argument of the same name):

    * **Region:** ``aperture_mask`` (``"all"``, a boolean ``(ny, nx)`` array, or, with a
      target pixel file, a lightkurve aperture string), ``rr`` (``(rmin, rmax)`` pixel
      annulus about the stamp centre), ``sub`` (use every ``sub``-th pixel of a
      staggered grid).
    * **Saturation:** ``thresh`` (negative, the default: saturation at the physical
      full-well rate; ``0 <= thresh < 1``: a fraction of the brightest pixel, with the
      saturated region dilated), ``auto_sat_level`` (e-/s override of the full-well
      rate), ``bleed_dilation`` (rows, columns of dilation).
    * **Pixels and cadences:** ``min_snr`` (signal-to-noise cut, off at 0),
      ``exclude_quality`` (``PixelQuality`` bits that remove a pixel),
      ``exclude_zero_mean_sky`` (drop pixels dominated by background-subtracted sky),
      ``mask_cosmic_rays`` (mask cosmic-ray-dominated cadences).
    * **Catalogue:** ``remove_contaminants`` (use the catalogue), ``catalog_table``,
      ``catalog``, ``offline``, ``cache_dir``, ``strict_hpc``, ``target_mag``,
      ``target_exclusion_arcsec``, ``mag_limit`` and ``star_radius_pix`` say where the
      catalogue comes from and how stars near the target are treated.
    * **Superpixels:** ``superpixels`` (``"none"``, the default, or ``"contained"``:
      the opt-in contained-column mode for *TESS* 20-s and 2-min data; not supported
      with ``solver="lp"``) and ``full_well_rate`` (e-/s override for that mode).
    """

    aperture_mask: str | np.ndarray = "all"
    rr: tuple[float, float] | None = None
    sub: int = 1
    thresh: float = -1.0
    auto_sat_level: float | None = None
    bleed_dilation: tuple[int, int] = (3, 3)
    minflux: float | None = None
    min_snr: float = 0.0
    exclude_quality: PixelQuality = DEFAULT_EXCLUDE_QUALITY
    halo_fraction: float | None = 0.1
    sky_level: float | None = None
    contaminant_rule: str = "per_star"
    contaminant_tolerance: float = DEFAULT_CONTAMINANT_TOLERANCE
    dilution_limit: float = DEFAULT_DILUTION_LIMIT
    sigma_phot: float | None = None
    variability_floor: float = DEFAULT_VARIABILITY_FLOOR
    variability_class: float = DEFAULT_VARIABILITY_CLASS
    gaia_table: Table | str | os.PathLike[str] | None = None
    gaia_mag_limit: float | None = DEFAULT_GAIA_MAG_LIMIT
    oscillation_band_uhz: tuple[float, float] | None = None
    register_catalogue: bool = True
    prf_sigma_pix: float | None = None
    remove_contaminants: bool = False
    catalog_table: Table | str | os.PathLike[str] | None = None
    catalog: str = "TIC"
    offline: bool = False
    cache_dir: str | os.PathLike[str] | None = None
    strict_hpc: bool = False
    target_mag: float | None = None
    target_exclusion_arcsec: float | None = None
    mag_limit: float | None = None
    star_radius_pix: float | None = None
    exclude_zero_mean_sky: bool = True
    mask_cosmic_rays: bool = True
    superpixels: str = "none"
    full_well_rate: float | None = None

    def __post_init__(self) -> None:
        rule = self.contaminant_rule
        if rule == "flux_fraction":  # the name this rule had before "per_star" existed
            rule = "tolerance"
        if rule not in CONTAMINANT_RULES:
            raise ValueError(f"contaminant_rule must be one of {CONTAMINANT_RULES}, got {rule!r}.")
        object.__setattr__(self, "contaminant_rule", rule)
        if not float(self.dilution_limit) > 0.0:
            raise ValueError(f"dilution_limit must be positive, got {self.dilution_limit!r}.")
        if self.halo_fraction is not None and not 0.0 < float(self.halo_fraction) < 1.0:
            raise ValueError(
                f"halo_fraction must be in (0, 1) or None, got {self.halo_fraction!r}."
            )
        mode = str(self.superpixels).strip().lower()
        if mode not in SUPERPIXEL_MODES:
            raise ValueError(
                f"MaskConfig.superpixels must be 'none' or 'contained', got {self.superpixels!r}."
            )
        object.__setattr__(self, "superpixels", mode)
        if self.full_well_rate is not None:
            fw = float(self.full_well_rate)
            if not np.isfinite(fw) or fw <= 0.0:
                raise ValueError(
                    f"MaskConfig.full_well_rate must be finite and > 0, got {self.full_well_rate!r}."
                )
            object.__setattr__(self, "full_well_rate", fw)
