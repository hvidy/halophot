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
    """How :func:`extract_halo_lightcurve` chooses pixels and cadences.

    By default a pixel is used if it is not saturated, not flagged as bad, and lies where the
    star's halo is brighter than a tenth of the sky. Other stars are ignored unless you set
    ``remove_contaminants=True``. Every field can also be passed to
    :func:`extract_halo_lightcurve` as a keyword of the same name.

    **Region**

    * ``aperture_mask``: ``"all"``, a boolean ``(ny, nx)`` array, or, with a target pixel file,
      a ``lightkurve`` aperture name.
    * ``rr``: ``(rmin, rmax)`` in pixels, a ring around the centre of the stamp.
    * ``sub``: use one pixel in ``sub``, to save time on huge stamps.

    **Saturation**

    * ``thresh``: negative (the default) compares each pixel with the full well of the detector;
      from 0 to 1 it is a fraction of the brightest pixel.
    * ``auto_sat_level``: the full-well rate to use instead of the detector's, in e-/s.
    * ``bleed_dilation``: how far to widen the saturated region, in rows and columns.

    **Faint or bad pixels**

    * ``halo_fraction``: the halo must be brighter than this fraction of the sky (default 0.1);
      ``None`` turns the test off.
    * ``sky_level``: the sky in e-/s per pixel, if the file has no ``FLUX_BKG``.
    * ``minflux``, ``min_snr``: least flux (e-/s) and signal-to-noise ratio; both off by default.
    * ``exclude_quality``: the ``PixelQuality`` flags that remove a pixel.
    * ``exclude_zero_mean_sky``: drop pixels that contain only subtracted sky (default ``True``).

    **Cadences**

    * ``mask_cosmic_rays``: look for cosmic rays; drop or mend what they hit (default ``True``).

    **Other stars** (used only with ``remove_contaminants=True`` or a ``catalog_table``)

    * ``remove_contaminants``: look up the other stars and drop the pixels that they spoil.
    * ``contaminant_rule``: ``"per_star"`` (the default) uses the next two limits;
      ``"tolerance"`` uses only ``contaminant_tolerance``; ``"local_contrast"`` is the old rule,
      kept for comparison.
    * ``dilution_limit``: most light from other stars, relative to the halo (default 0.02).
    * ``sigma_phot``: the noise of the light curve, relative to the flux. Variations of other
      stars must stay below ``sqrt(0.2)`` of it. Estimated from the photons if not given.
    * ``variability_class``, ``variability_floor``: how much a star is assumed to vary if it is
      a known variable or unknown (5e-3), and if it is quiet (1e-3).
    * ``gaia_table``, ``gaia_mag_limit``: *Gaia* data, which say which stars are quiet and add
      stars down to this magnitude (default 16).
    * ``oscillation_band_uhz``: ``(low, high)``; giants that oscillate outside it count as quiet.
    * ``catalog_table``, ``catalog``, ``offline``, ``cache_dir``, ``strict_hpc``: where the
      catalogue comes from. By default the *TESS* Input Catalog is queried.
    * ``mag_limit``: ignore stars fainter than this. Setting it also selects the old rule.
    * ``target_mag``, ``target_exclusion_arcsec``: the target's magnitude, and how close to it a
      star counts as part of the target.
    * ``register_catalogue``, ``prf_sigma_pix``, ``star_radius_pix``: whether to line up the
      catalogue with the image (default ``True``), the width of a star's core, and the radius
      of the disc drawn around a star by the old rule.

    **Saturated columns**

    * ``superpixels``: ``"none"`` or ``"contained"`` (see :mod:`halophot.superpixels`).
    * ``full_well_rate``: the full-well rate for that mode, in e-/s.

    ``halo_fraction=None, contaminant_rule="local_contrast", minflux=-100,
    exclude_quality=LEGACY_EXCLUDE_QUALITY`` gives the selection used before version 2.1.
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
        if isinstance(self.sub, bool) or int(self.sub) < 1:
            raise ValueError(f"sub must be an integer >= 1, got {self.sub!r}.")
