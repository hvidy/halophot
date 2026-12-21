"""Spatial halo masking, saturation dilation, and WCS contaminant-star exclusion.

Implements clean aperture selection for halo photometry:

* Excludes ``PIXEL_QUALITY`` bits ``SAT_BLEED | SMEAR_UNRESOLVED |
  SOURCE_MASK | BKG_USED`` by default so halo and background pixels stay
  disjoint. ``STRAP_COL`` is *not* fatal: a strap changes a pixel's gain, which a
  weighted sum of target-proportional pixels tolerates, and excluding it removes
  the whole strapped half of a narrow stamp (``LEGACY_EXCLUDE_QUALITY`` restores
  the old set). The default falls back with an explicit ``UserWarning`` only if ``BKG_USED``
  consumes every remaining unsaturated pixel on a narrow strapped stamp, where
  :func:`~halophot.lightcurve.compute_coherent_flux_err` accounts for the exact
  Gauss-Markov overlap cross-covariance).
* Physical pixel eligibility (:mod:`halophot.eligibility`): a halo-bearing floor
  (offer a pixel only where the target's fitted halo exceeds a fraction of the
  sky) and a contaminant cut (drop a pixel when catalogue stars other than the
  target supply more than ``eps`` of its flux), with a per-criterion report.
* 2D saturation + bleed + LDE-undershoot dilation calibrated to physical CCD
  full-well rates (7.5e4 e-/s for *TESS*; 1.661e5 e-/s for *Kepler*/*K2*),
  processed in memory-bounded chunks/strips so 20-s *TESS* TPFs never copy
  full 3D cubes to ``float64``.
* Optional cadence-invariant ``min_snr`` cut (default ``0.0``, disabled; when
  ``> 0``, normalized to 2-min-equivalent exposure time via
  ``sqrt(120 / dt_sec)`` so 20 s, 2 min, and 30 min agree).
* WCS-projected contaminant-star masking with proper-motion propagation,
  supporting pre-cached Astropy tables or
  live ``astroquery.mast`` queries without touching cache directories unless a
  live query is actually executed.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from erfa import ErfaWarning
from scipy import ndimage
from scipy.special import erfinv

from ._contract import PixelQuality, read_bkgsub_state, resolve_cache_dir
from .eligibility import (
    ALPHA_BOUNDS,
    DEFAULT_CORE_SIGMA_PIX,
    REMOVED_CRITERIA,
    CatalogueRegistration,
    EligibilityReport,
    HaloProfile,
    contaminant_fraction,
    estimate_sigma_phot,
    fit_core_width,
    fit_halo_profile,
    locate_target,
    per_star_ratios,
    predict_contaminant_terms,
    radius_band_counts,
    register_catalogue,
)
from .variability import (
    DEFAULT_VARIABILITY_CLASS,
    DEFAULT_VARIABILITY_FLOOR,
    assign_variability,
    classify_gaia,
    gaia_column,
    gaia_to_tmag,
    load_gaia_table,
)

__all__ = [
    "DEFAULT_EXCLUDE_QUALITY",
    "LEGACY_EXCLUDE_QUALITY",
    "HaloMaskResult",
    "KEPLER_SAT_RATE_E_PER_S",
    "MaskConfig",
    "SUPERPIXEL_MODES",
    "TESS_SAT_RATE_E_PER_S",
    "_estimate_target_mag",
    "_resolve_tpf_obs_time",
    "_resolve_tpf_wcs",
    "build_halo_masks",
    "mask_background_stars",
    "remove_stars",
]

DEFAULT_EXCLUDE_QUALITY: PixelQuality = (
    PixelQuality.SAT_BLEED
    | PixelQuality.SMEAR_UNRESOLVED
    | PixelQuality.SOURCE_MASK
    | PixelQuality.BKG_USED
)
#: The set used before strap columns stopped being fatal (for comparison runs).
LEGACY_EXCLUDE_QUALITY: PixelQuality = DEFAULT_EXCLUDE_QUALITY | PixelQuality.STRAP_COL

#: Default contaminant fraction ``eps`` when the caller cannot supply a science-based
#: value (see :func:`halophot.eligibility.contaminant_tolerance`).
DEFAULT_CONTAMINANT_TOLERANCE: float = 4e-3
DEFAULT_DILUTION_LIMIT: float = 0.02
DEFAULT_GAIA_MAG_LIMIT: float = 16.0
#: Variability limit on the summed, variability-weighted ratio: its square is 20% of the photon-noise power.
_VARIABILITY_POWER_FRACTION: float = 0.2
_CONTAMINANT_RULES: tuple[str, ...] = ("per_star", "tolerance", "local_contrast")

TESS_SAT_RATE_E_PER_S: float = 1.5e5 / 2.0  # 7.5e4 e-/s (Vanderspek et al. 2018)
KEPLER_SAT_RATE_E_PER_S: float = 1.0e6 / 6.02  # 1.661e5 e-/s (Van Cleve & Caldwell 2016)
#: Accepted values of ``MaskConfig.superpixels`` (re-exported by :mod:`halophot.superpixels`).
SUPERPIXEL_MODES: tuple[str, ...] = ("none", "contained")

_DETECTOR_PRF_SIGMA_PIX: float = float(0.5 / (math.sqrt(2.0) * erfinv(math.sqrt(0.5))))
_OPTICAL_CORE_SIGMA_ARCSEC: float = 2.0
_ZODIACAL_SKY_MU_MAG_ARCSEC2: float = 22.0
_LOCAL_CONTRAST_MAG: float = 5.0  # mask stars brighter than 1e-2 of the local wing flux
_KEPLER_ZP_MAG: float = 25.3  # Kp of a 1 e-/s source
_TESS_ZP_MAG: float = 20.44  # T of a 1 e-/s source (Vanderspek et al. 2018)
_BLEND_RADIUS_PIX: float = 3.0  # catalogue stars this close to the target are the target
# Pixels whose catalogue flux exceeds this fraction of the target halo are left out of the
# profile refit (the lighter contamination is subtracted instead).
_PROFILE_REFIT_PHI = 0.3
_GLITCH_FLUX_E_PER_S: float = -100.0  # below this a background-subtracted cadence is a negative glitch
_CROWDING_MAX_MASKED_FRAC: float = 0.70
_CROWDING_STEP_MAG: float = 0.5
_CROWDING_FLOOR_MAG: float = 11.0
_MASK_CHUNK_CADENCES: int = 4096

_MAG_CANDIDATES: tuple[str, ...] = (
    "tmag",
    "phot_g_mean_mag",
    "kepmag",
    "mag",
    "vmag",
    "gmag",
)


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
    :func:`halophot.eligibility.per_star_ratios`); the variability of a star comes from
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
    _sky_excluded_mask: np.ndarray | None = None
    #: Per-criterion pixel counts, halo profile, catalogue registration and the
    #: contaminant fractions behind the cuts (see :class:`~halophot.eligibility.EligibilityReport`).
    eligibility: EligibilityReport | None = None
    #: Dropped: pointing more than 5 px from the median, or a non-finite ``POS_CORR``.
    pointing_cadence_mask: np.ndarray | None = None
    #: Dropped: scattered-light (Earthshine) glare.
    glare_cadence_mask: np.ndarray | None = None
    #: Dropped: a halo pixel was non-finite or below ``minflux`` at this cadence.
    glitch_cadence_mask: np.ndarray | None = None
    #: Dropped: a cosmic ray dominated the whole stamp at this cadence.
    cosmic_ray_cadence_mask: np.ndarray | None = None

    @property
    def sky_excluded_mask(self) -> np.ndarray:
        """Boolean mask of zero-mean background-subtracted sky pixels excluded from the halo."""
        if self._sky_excluded_mask is not None:
            return self._sky_excluded_mask
        return np.zeros_like(self.pixel_mask, dtype=bool)


def _load_catalog_table(catalog_table: Table | str | os.PathLike[str]) -> Table:
    if isinstance(catalog_table, Table):
        return catalog_table
    path = Path(catalog_table)
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        try:
            return Table.read(path, format="parquet")
        except ImportError as exc:
            raise ImportError(
                "Reading Parquet star catalogues requires 'pyarrow'. "
                "Install it with `pip install pyarrow` or supply a FITS/ECSV catalogue."
            ) from exc
    if suffix in (".fits", ".fit", ".fts"):
        return Table.read(path, format="fits")
    if suffix == ".ecsv":
        return Table.read(path, format="ascii.ecsv")
    return Table.read(path)


def _find_column_case_insensitive(table: Table, candidates: tuple[str, ...]) -> str | None:
    lower_map = {col.lower(): col for col in table.colnames}
    for cand in candidates:
        found = lower_map.get(cand.lower())
        if found is not None:
            return found
    return None


def _coalesce_magnitudes(table: Table) -> tuple[np.ndarray | None, bool, str | None]:
    lower_map = {col.lower(): col for col in table.colnames}
    found_cols = [lower_map[c] for c in _MAG_CANDIDATES if c in lower_map]
    if not found_cols:
        return None, False, None

    coalesced = np.full(len(table), np.nan, dtype=np.float64)
    for col in found_cols:
        col_arr = np.asarray(table[col], dtype=np.float64)
        missing = ~np.isfinite(coalesced) & np.isfinite(col_arr)
        coalesced[missing] = col_arr[missing]
    return coalesced, True, found_cols[0].lower()


def _is_electron_count_unit(unit_obj: Any) -> bool:
    if unit_obj is None or unit_obj == u.dimensionless_unscaled:
        return False
    if unit_obj == u.electron:
        return True
    return str(unit_obj).strip().lower() in ("electron", "electrons", "e-")


def _is_integrated_count_unit(unit_obj: Any) -> bool:
    if _is_electron_count_unit(unit_obj):
        return True
    if unit_obj is None or unit_obj == u.dimensionless_unscaled:
        return False
    if unit_obj == u.count:
        return True
    return str(unit_obj).strip().lower() in ("count", "counts", "ct", "adu")


def _integrated_to_rate_unit(unit_obj: Any) -> u.UnitBase:
    return (u.electron / u.s) if _is_electron_count_unit(unit_obj) else (u.count / u.s)


def _resolve_tpf_column_unit(tpf: Any, col_name: str, attr_unit: Any) -> Any:
    if attr_unit is not None and attr_unit != u.dimensionless_unscaled:
        return attr_unit
    hdul = getattr(tpf, "hdu", None)
    if hdul is not None and len(hdul) > 1 and hasattr(hdul[1], "columns"):
        target_upper = col_name.upper()
        for idx_c, col in enumerate(hdul[1].columns, start=1):
            if col.name.upper() == target_upper:
                hdr_unit = hdul[1].header.get(f"TUNIT{idx_c}") or col.unit
                if isinstance(hdr_unit, str) and hdr_unit.strip():
                    return hdr_unit.strip()
    return attr_unit


def _resolve_hdu_unit(tpf: Any, hdu_name: str, fallback_unit: Any) -> Any:
    hdul = getattr(tpf, "hdu", None)
    if hdul is not None and hdu_name in hdul:
        bunit = hdul[hdu_name].header.get("BUNIT")
        if isinstance(bunit, str) and bunit.strip():
            return bunit.strip()
    return fallback_unit


def _resolve_cadence_exposure_sec(tpf: Any, dt_days: float) -> float:
    """Resolve per-cadence effective integration time in seconds."""
    hdul = getattr(tpf, "hdu", None)
    headers: list[Any] = []
    if hdul is not None:
        if len(hdul) > 1:
            headers.append(hdul[1].header)
        if len(hdul) > 0:
            headers.append(hdul[0].header)
    meta = getattr(tpf, "meta", None)
    if meta is not None:
        headers.append(meta)

    for hdr in headers:
        if not hasattr(hdr, "get"):
            continue
        timedel = hdr.get("TIMEDEL")
        if timedel is not None and not isinstance(timedel, bool):
            try:
                td_val = float(timedel)
            except (TypeError, ValueError):
                td_val = np.nan
            if np.isfinite(td_val) and td_val > 0.0:
                try:
                    deadc_val = float(hdr.get("DEADC", 1.0))
                except (TypeError, ValueError):
                    deadc_val = 1.0
                if not np.isfinite(deadc_val) or deadc_val <= 0.0 or deadc_val > 1.0:
                    deadc_val = 1.0
                return td_val * 86400.0 * deadc_val

        int_time = hdr.get("INT_TIME")
        n_readout = hdr.get("NREADOUT")
        num_frm = hdr.get("NUM_FRM")
        if int_time is not None and (n_readout is not None or num_frm is not None):
            try:
                it_val = float(int_time)
                nf_val = float(n_readout if n_readout is not None else num_frm)
            except (TypeError, ValueError):
                it_val, nf_val = np.nan, np.nan
            if np.isfinite(it_val) and np.isfinite(nf_val) and it_val > 0.0 and nf_val > 0.0:
                return it_val * nf_val

    return max(float(dt_days) * 86400.0, 1.0)


_CRITERIA_MAG_COLUMNS: dict[str, tuple[str, str]] = {
    "tic": ("TIC", "Tmag"),
    "gaia": ("Gaia", "phot_g_mean_mag"),
}


def _run_catalog_query(
    catalogs: Any,
    center: SkyCoord,
    radius_deg: float,
    *,
    catalog: str,
    max_mag: float | None,
) -> Table:
    """Query MAST, pushing a ``max_mag`` cut server-side for TIC/Gaia when possible.

    A 5-degree bleed-stamp cone holds millions of faint ``G ~ 20`` stars, so a
    finite ``max_mag`` is sent as a ``query_criteria`` magnitude range. Any
    failure there (unsupported catalogue, renamed column, or a stub client
    without ``query_criteria``) falls back to the unfiltered ``query_region``.
    """
    crit = _CRITERIA_MAG_COLUMNS.get(catalog.strip().lower())
    criteria_fn = getattr(catalogs, "query_criteria", None)
    use_criteria = (
        crit is not None and callable(criteria_fn) and max_mag is not None and math.isfinite(max_mag)
    )
    if use_criteria:
        assert crit is not None and max_mag is not None
        cat_name, mag_col = crit
        # Unsupported criteria or renamed column: fall back to a plain cone search below.
        with contextlib.suppress(Exception):
            return criteria_fn(
                coordinates=center,
                radius=radius_deg * u.deg,
                catalog=cat_name,
                **{mag_col: [-5.0, float(max_mag)]},
            )
    return catalogs.query_region(center, radius=radius_deg * u.deg, catalog=catalog)


def _query_mast_region(
    center: SkyCoord,
    radius_deg: float,
    *,
    catalog: str = "TIC",
    cache_dir: Path | None = None,
    max_mag: float | None = None,
) -> Table:
    try:
        from astroquery.mast import Catalogs
    except ImportError as exc:
        raise ImportError(
            "Live MAST star-catalogue queries require 'astroquery'. "
            "Install it with `pip install astroquery` or pass a pre-cached `catalog_table`."
        ) from exc

    def _query() -> Table:
        return _run_catalog_query(Catalogs, center, radius_deg, catalog=catalog, max_mag=max_mag)

    if cache_dir is None:
        return _query()

    if hasattr(Catalogs, "_cache_location"):
        prev_private = Catalogs._cache_location
        try:
            Catalogs.cache_location = str(cache_dir)
            return _query()
        finally:
            if prev_private is None:
                reset_fn = getattr(Catalogs, "reset_cache_location", None)
                if callable(reset_fn):
                    reset_fn()
                else:
                    Catalogs._cache_location = None
            else:
                Catalogs.cache_location = prev_private

    missing = object()
    prev_cache = getattr(Catalogs, "cache_location", missing)
    try:
        Catalogs.cache_location = str(cache_dir)
        return _query()
    finally:
        if prev_cache is missing:
            with contextlib.suppress(AttributeError):
                delattr(Catalogs, "cache_location")
        else:
            Catalogs.cache_location = prev_cache


def _wcs_pixel_scale_arcsec(wcs: WCS) -> float:
    scales_deg = np.asarray(proj_plane_pixel_scales(wcs.celestial), dtype=np.float64)
    pos_scales = scales_deg[np.isfinite(scales_deg) & (scales_deg > 0.0)]
    if pos_scales.size == 0:
        return 21.0
    return float(np.sqrt(np.prod(pos_scales[:2])) * 3600.0)


def _coerce_obs_time(obs_time: Time | str | float | None, wcs: WCS) -> Time | None:
    if obs_time is not None:
        if isinstance(obs_time, Time):
            jd_arr = np.asarray(np.ma.filled(obs_time.tdb.jd, np.nan), dtype=np.float64)
            if jd_arr.ndim > 0:
                fin_jd = jd_arr[np.isfinite(jd_arr)]
                if fin_jd.size == 0:
                    raise ValueError("obs_time Time array contains no finite timestamps.")
                return Time(float(np.median(fin_jd)), format="jd", scale="tdb")
            val_jd = float(jd_arr)
            if not np.isfinite(val_jd):
                raise ValueError("obs_time Time scalar is not finite.")
            return Time(val_jd, format="jd", scale="tdb")
        if isinstance(obs_time, int | float | np.floating):
            val = float(obs_time)
            if np.isfinite(val):
                if 1900.0 <= val <= 2200.0:
                    return Time(val, format="jyear", scale="tdb")
                if val > 2.4e6:
                    return Time(val, format="jd", scale="tdb")
                return Time(val, format="mjd", scale="tdb")
            return None
        if isinstance(obs_time, str) and obs_time.strip():
            return Time(obs_time, scale="utc")

    mjd_obs = getattr(wcs.wcs, "mjdobs", np.nan)
    if np.isfinite(mjd_obs) and float(mjd_obs) > 0.0:
        return Time(float(mjd_obs), format="mjd", scale="tdb")
    date_obs = getattr(wcs.wcs, "dateobs", "")
    if isinstance(date_obs, str) and date_obs.strip():
        try:
            return Time(date_obs.strip(), scale="utc")
        except ValueError:
            return None
    return None


def _propagate_catalogue_coords(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    table_valid: Table,
    *,
    catalog: str,
    obs_time: Time | None,
    ra_col: str | None = None,
    dec_col: str | None = None,
) -> tuple[SkyCoord, SkyCoord, SkyCoord]:
    coords_raw = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    pmra_col = _find_column_case_insensitive(table_valid, ("pmra", "pm_ra"))
    pmdec_col = _find_column_case_insensitive(table_valid, ("pmdec", "pm_dec", "pmde"))
    if pmra_col is None or pmdec_col is None:
        return coords_raw, coords_raw, coords_raw

    pmra = np.asarray(table_valid[pmra_col], dtype=np.float64)
    pmdec = np.asarray(table_valid[pmdec_col], dtype=np.float64)
    has_pm = np.isfinite(pmra) & np.isfinite(pmdec)
    if not np.any(has_pm):
        return coords_raw, coords_raw, coords_raw

    ep_col = _find_column_case_insensitive(table_valid, ("ref_epoch", "epoch"))
    lower_names = {c.lower() for c in table_valid.colnames}
    ra_lower = (ra_col or "").lower()
    dec_lower = (dec_col or "").lower()
    has_gaia_cols = bool(
        lower_names & {"source_id", "phot_g_mean_mag", "gmag", "dr3_source_id", "dr2_source_id"}
    )
    has_tic_cols = bool(lower_names & {"tic", "ticid", "posflag"}) or (
        "id" in lower_names and "tmag" in lower_names and "source_id" not in lower_names
    )
    if ra_lower == "raj2000" or dec_lower == "dej2000":
        default_ep = 2000.0
    elif ra_lower == "ra_icrs" or dec_lower in ("de_icrs", "dec_icrs") or "gaia" in catalog.lower():
        default_ep = 2016.0
    elif has_gaia_cols and not has_tic_cols:
        default_ep = 2016.0
    else:
        default_ep = 2000.0

    if ep_col is not None:
        ep_raw = np.asarray(table_valid[ep_col], dtype=np.float64)
        ref_ep = np.where(np.isfinite(ep_raw) & (ep_raw > 1900.0), ep_raw, default_ep)
    else:
        ref_ep = np.full(len(table_valid), default_ep, dtype=np.float64)

    sc_motion = SkyCoord(
        ra=ra_deg * u.deg,
        dec=dec_deg * u.deg,
        pm_ra_cosdec=np.where(has_pm, pmra, 0.0) * (u.mas / u.yr),
        pm_dec=np.where(has_pm, pmdec, 0.0) * (u.mas / u.yr),
        obstime=Time(ref_ep, format="jyear", scale="tdb"),
        frame="icrs",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ErfaWarning)
        sc_j2000_pm = sc_motion.apply_space_motion(
            new_obstime=Time(2000.0, format="jyear", scale="tdb")
        )
        coords_j2000 = SkyCoord(ra=sc_j2000_pm.ra, dec=sc_j2000_pm.dec, frame="icrs")
        if obs_time is not None:
            sc_obs_pm = sc_motion.apply_space_motion(new_obstime=obs_time)
            coords_obs = SkyCoord(ra=sc_obs_pm.ra, dec=sc_obs_pm.dec, frame="icrs")
        else:
            coords_obs = coords_raw

    return coords_raw, coords_j2000, coords_obs


def _estimate_target_mag(
    *,
    tpf: Any | None = None,
    flux: np.ndarray | None = None,
    mission: str | None = None,
    flux_scale: float = 1.0,
) -> float | None:
    """Infer primary target magnitude from TPF headers or median stamp flux without full-cube copies."""
    if tpf is not None:
        header_sources: list[Any] = []
        hdul = getattr(tpf, "hdu", None)
        if hdul is not None and len(hdul) > 0:
            header_sources.append(hdul[0].header)
        meta = getattr(tpf, "meta", None)
        if meta is not None:
            header_sources.append(meta)
        for hdr in header_sources:
            for key in ("TESSMAG", "TMAG", "KEPMAG", "GMAG", "VMAG"):
                val = hdr.get(key) if hasattr(hdr, "get") else None
                if val is not None and not isinstance(val, bool):
                    try:
                        fval = float(val)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(fval):
                        return fval

    if flux is not None:
        flux_arr = np.asarray(flux)
        if flux_arr.ndim == 3 and flux_arr.size > 0:
            n_cad = flux_arr.shape[0]
            stride = max(1, n_cad // 512)
            sample = np.asarray(flux_arr[::stride], dtype=np.float64) * float(flux_scale)
            any_fin = np.any(np.isfinite(sample), axis=0)
            if np.any(any_fin):
                med_img = np.zeros(sample.shape[1:], dtype=np.float64)
                med_img[any_fin] = np.nanmedian(sample[:, any_fin], axis=0)
                sum_pos = float(np.sum(np.maximum(med_img, 0.0)))
                if np.isfinite(sum_pos) and sum_pos > 0.0:
                    try:
                        tpf_mission = getattr(tpf, "mission", None)
                    except (AttributeError, KeyError):
                        tpf_mission = None
                    eff_mission = mission if mission is not None else tpf_mission
                    kepler = str(eff_mission or "").upper() in ("KEPLER", "K2")
                    zp = _KEPLER_ZP_MAG if kepler else _TESS_ZP_MAG
                    return float(zp - 2.5 * math.log10(sum_pos))
    return None


def _stamp_geometry(wcs: WCS) -> tuple[float, float, float]:
    """Return ``(pixel_scale_arcsec, sigma_prf_pix, sky_mag_limit)`` for a stamp's WCS."""
    pix_scale_arcsec = _wcs_pixel_scale_arcsec(wcs)
    sigma_prf_pix = math.hypot(_OPTICAL_CORE_SIGMA_ARCSEC / pix_scale_arcsec, _DETECTOR_PRF_SIGMA_PIX)
    sky_mag_limit = _ZODIACAL_SKY_MU_MAG_ARCSEC2 - 2.5 * math.log10(
        max(pix_scale_arcsec**2, 1e-6) / 0.50
    )
    return pix_scale_arcsec, sigma_prf_pix, sky_mag_limit


def _catalogue_stars(
    wcs: WCS,
    shape: tuple[int, int],
    *,
    catalog_table: Table | str | os.PathLike[str] | None,
    offline: bool,
    cache_dir: str | os.PathLike[str] | None,
    strict_hpc: bool,
    target_coord: SkyCoord | tuple[float, float] | None,
    target_mag: float | None,
    target_exclusion_arcsec: float | None,
    mag_limit: float | None,
    radius_pix: float | None,
    obs_time: Time | str | float | None,
    catalog: str,
) -> _ProjectedStars | None:
    """Load the catalogue and project it onto the stamp, with the target removed.

    Proper motions are applied to the observation epoch. Stars fainter than
    ``mag_limit`` (or, without one, the zodiacal sky limit) are dropped.
    Returns ``None`` when no star remains.
    """
    ny, nx = int(shape[0]), int(shape[1])
    if ny < 1 or nx < 1:
        raise ValueError(f"Invalid stamp shape {shape}; expected positive (ny, nx).")
    if wcs is None or not wcs.has_celestial:
        raise ValueError("A valid celestial astropy.wcs.WCS is required to project star masks.")

    pix_scale_arcsec, sigma_prf_pix, sky_mag_limit = _stamp_geometry(wcs)
    resolved_obs_time = _coerce_obs_time(obs_time, wcs)

    if catalog_table is None:
        if offline:
            raise RuntimeError(
                "Live catalogue queries are disabled when offline=True; "
                "pass a pre-cached Astropy Table via catalog_table."
            )
        resolved_cache = resolve_cache_dir(cache_dir, strict_hpc=strict_hpc, create=True)
        corners_x = np.array([-0.5, nx - 0.5, -0.5, nx - 0.5], dtype=np.float64)
        corners_y = np.array([-0.5, -0.5, ny - 0.5, ny - 0.5], dtype=np.float64)
        center_sky = wcs.celestial.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0)
        corner_sky = wcs.celestial.pixel_to_world(corners_x, corners_y)
        sep_deg = float(np.max(center_sky.separation(corner_sky).deg)) * 1.15 + (
            2.0 * pix_scale_arcsec / 3600.0
        )
        tbl = _query_mast_region(
            center_sky,
            sep_deg,
            catalog=catalog,
            cache_dir=resolved_cache,
            max_mag=float(mag_limit) if mag_limit is not None else sky_mag_limit,
        )
    else:
        tbl = _load_catalog_table(catalog_table)

    if len(tbl) == 0:
        return None

    lower_tbl_cols = {c.lower() for c in tbl.colnames}
    tbl_is_gaia = ("gaia" in catalog.lower()) or (
        bool(
            lower_tbl_cols
            & {"source_id", "phot_g_mean_mag", "gmag", "dr3_source_id", "dr2_source_id"}
        )
        and not (
            bool(lower_tbl_cols & {"tic", "ticid", "posflag"})
            or ("id" in lower_tbl_cols and "tmag" in lower_tbl_cols and "source_id" not in lower_tbl_cols)
        )
    )
    if tbl_is_gaia:
        ra_cands = ("ra_icrs", "ra", "ra_deg", "raj2000")
        dec_cands = ("de_icrs", "dec_icrs", "dec", "dec_deg", "dej2000")
    else:
        ra_cands = ("ra", "raj2000", "ra_deg", "ra_icrs")
        dec_cands = ("dec", "dej2000", "dec_deg", "dec_icrs", "de_icrs")

    ra_col = _find_column_case_insensitive(tbl, ra_cands)
    dec_col = _find_column_case_insensitive(tbl, dec_cands)
    if ra_col is None or dec_col is None:
        raise ValueError(
            f"Catalogue table with columns {tbl.colnames} lacks recognizable RA/Dec columns."
        )

    ra_vals = np.asarray(tbl[ra_col], dtype=np.float64)
    dec_vals = np.asarray(tbl[dec_col], dtype=np.float64)
    valid = np.isfinite(ra_vals) & np.isfinite(dec_vals)

    mag_vals, has_mag_col, primary_mag_col = _coalesce_magnitudes(tbl)
    if has_mag_col and mag_vals is not None:
        valid &= np.isfinite(mag_vals)
    if not np.any(valid):
        return None

    tbl_valid = tbl[valid]
    ra_vals = ra_vals[valid]
    dec_vals = dec_vals[valid]
    if mag_vals is not None:
        mag_vals = mag_vals[valid]

    coords_raw, coords_j2000, coords_obs = _propagate_catalogue_coords(
        ra_vals,
        dec_vals,
        tbl_valid,
        catalog=catalog,
        obs_time=resolved_obs_time,
        ra_col=ra_col,
        dec_col=dec_col,
    )

    inferred_tgt_mag: float | None = (
        float(target_mag)
        if target_mag is not None and np.isfinite(float(target_mag))
        else None
    )
    tgt_sky: SkyCoord | None = None
    primary_sky_obs: SkyCoord | None = None
    if target_coord is not None:
        if isinstance(target_coord, SkyCoord):
            tgt_sky = target_coord.icrs
        else:
            t_ra, t_dec = float(target_coord[0]), float(target_coord[1])
            tgt_sky = (
                SkyCoord(ra=t_ra * u.deg, dec=t_dec * u.deg, frame="icrs")
                if np.isfinite(t_ra) and np.isfinite(t_dec)
                else None
            )
        eff_excl_arcsec = (
            max(1.5 * pix_scale_arcsec, 6.0)
            if target_exclusion_arcsec is None
            else float(target_exclusion_arcsec)
        )
        if tgt_sky is not None:
            primary_sky_obs = tgt_sky
            if eff_excl_arcsec > 0.0:
                min_sep_arcsec = np.minimum(
                    coords_raw.separation(tgt_sky).arcsec,
                    np.minimum(
                        coords_j2000.separation(tgt_sky).arcsec,
                        coords_obs.separation(tgt_sky).arcsec,
                    ),
                )
                in_excl = min_sep_arcsec <= eff_excl_arcsec
                if np.any(in_excl):
                    if mag_vals is not None:
                        cand_idx = np.flatnonzero(in_excl)
                        best_idx = cand_idx[int(np.argmin(mag_vals[cand_idx]))]
                        if primary_mag_col == "vmag":
                            primary_mag_tol = 6.5
                        elif primary_mag_col in ("phot_g_mean_mag", "gmag"):
                            primary_mag_tol = 4.5
                        else:
                            primary_mag_tol = 3.0
                        valid_primary = (
                            inferred_tgt_mag is None
                            or float(mag_vals[best_idx]) <= inferred_tgt_mag + primary_mag_tol
                        )
                        if valid_primary:
                            primary_sky_obs = coords_obs[best_idx]
                            if inferred_tgt_mag is None:
                                inferred_tgt_mag = float(mag_vals[best_idx])
                        if target_exclusion_arcsec is not None:
                            keep = ~in_excl
                            coords_obs = coords_obs[keep]
                            mag_vals = mag_vals[keep]
                        elif valid_primary:
                            is_primary = (
                                coords_obs.separation(coords_obs[best_idx]).arcsec <= 2.0
                            ) & (mag_vals <= mag_vals[best_idx] + 0.5)
                            keep = ~is_primary
                            coords_obs = coords_obs[keep]
                            mag_vals = mag_vals[keep]
                    else:
                        keep = ~in_excl
                        coords_obs = coords_obs[keep]

    if len(coords_obs) == 0:
        return None
    if radius_pix is not None and radius_pix <= 0.0:
        raise ValueError(f"radius_pix must be > 0, got {radius_pix!r}.")

    # Global pre-filter only: per-star limits are set below from the local wing flux.
    pre_limit = float(mag_limit) if mag_limit is not None else sky_mag_limit
    if mag_vals is not None:
        bright_enough = mag_vals <= pre_limit
        if not np.any(bright_enough):
            return None
        coords_obs = coords_obs[bright_enough]
        mag_vals = mag_vals[bright_enough]

    return _project_stars(
        wcs,
        coords_obs,
        mag_vals,
        primary_sky_obs=primary_sky_obs if target_exclusion_arcsec is None else None,
        blend_sep_arcsec=max(1.5 * pix_scale_arcsec, 2.0 * sigma_prf_pix * pix_scale_arcsec),
    )


def mask_background_stars(
    wcs: WCS,
    shape: tuple[int, int],
    *,
    catalog_table: Table | str | os.PathLike[str] | None = None,
    offline: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    strict_hpc: bool = False,
    target_coord: SkyCoord | tuple[float, float] | None = None,
    target_mag: float | None = None,
    target_exclusion_arcsec: float | None = None,
    mag_limit: float | None = None,
    radius_pix: float | None = None,
    obs_time: Time | str | float | None = None,
    catalog: str = "TIC",
    local_flux_2d: np.ndarray | None = None,
    mission: str | None = None,
) -> np.ndarray:
    """Construct a ``(ny, nx)`` boolean mask of background stars projected via ``wcs``.

    With an explicit ``mag_limit`` every catalogue star brighter than it is
    masked. Otherwise the faint limit is local: stars are pre-filtered at the
    zodiacal sky surface brightness per pixel (about 14.6 mag for *TESS*, 18.2
    mag for *Kepler*/*K2*), and when ``local_flux_2d`` (the median total
    e-/s image, shape ``(ny, nx)``) is given, each star is masked only if it
    is within 5 mag of the smoothed flux at its own position. This local term
    binds above about 2.1e4 e-/s (*TESS*) or 6.6e4 e-/s (*Kepler*/*K2*), i.e.
    inside the unsaturated inner wing, so a bright target's wing hides faint
    stars near the core, while faint eclipsing binaries hundreds of rows down
    a bleed stamp are still masked at the sky limit.
    A crowding guard keeps at least 30% of unsaturated pixels unmasked.
    ``mission`` selects the *Kepler*/*TESS* zero point and saturation rate
    (inferred from the plate scale when ``None``).
    """
    ny, nx = int(shape[0]), int(shape[1])
    if local_flux_2d is not None and np.shape(local_flux_2d) != (ny, nx):
        raise ValueError(
            f"local_flux_2d shape {np.shape(local_flux_2d)} does not match stamp shape {(ny, nx)}."
        )
    stars = _catalogue_stars(
        wcs,
        shape,
        catalog_table=catalog_table,
        offline=offline,
        cache_dir=cache_dir,
        strict_hpc=strict_hpc,
        target_coord=target_coord,
        target_mag=target_mag,
        target_exclusion_arcsec=target_exclusion_arcsec,
        mag_limit=mag_limit,
        radius_pix=radius_pix,
        obs_time=obs_time,
        catalog=catalog,
    )
    if stars is None:
        return np.zeros((ny, nx), dtype=bool)
    pix_scale_arcsec, sigma_prf_pix, sky_mag_limit = _stamp_geometry(wcs)

    def _render(faint_lim: float | np.ndarray) -> np.ndarray:
        return _star_disc_mask(
            stars, faint_lim, shape=(ny, nx), sigma_prf_pix=sigma_prf_pix, radius_pix=radius_pix
        )

    if mag_limit is not None:
        return _render(float(mag_limit))
    kepler_like = _is_kepler_like(mission, pix_scale_arcsec)
    local_lim = (
        _local_contrast_limits(
            stars.col, stars.row, local_flux_2d, zp=_KEPLER_ZP_MAG if kepler_like else _TESS_ZP_MAG
        )
        if local_flux_2d is not None
        else np.full(stars.col.shape, np.inf, dtype=np.float64)
    )
    sat_rate = KEPLER_SAT_RATE_E_PER_S if kepler_like else TESS_SAT_RATE_E_PER_S
    return _crowding_guarded_mask(
        _render,
        local_lim,
        sky_mag_limit=sky_mag_limit,
        eligible=_unsaturated_pixels((ny, nx), local_flux_2d, sat_rate),
        apply_guard=(local_flux_2d is not None or ny * nx >= 100) and stars.mag is not None,
    )


@dataclass(frozen=True)
class _ProjectedStars:
    """Catalogue stars projected onto the stamp, with blend geometry relative to the primary."""

    col: np.ndarray
    row: np.ndarray
    mag: np.ndarray | None
    near_primary: np.ndarray | None = None
    dist_to_target: np.ndarray | None = None
    ra: np.ndarray | None = None  # degrees, epoch of observation
    dec: np.ndarray | None = None
    variability: np.ndarray | None = None  # assumed fractional variability a_j per star
    variability_label: np.ndarray | None = None
    epoch_jyear: float | None = None


def _project_stars(
    wcs: WCS,
    coords_obs: SkyCoord,
    mag_vals: np.ndarray | None,
    *,
    primary_sky_obs: SkyCoord | None,
    blend_sep_arcsec: float,
) -> _ProjectedStars:
    """Project ``coords_obs`` to pixels and record which stars are blends of the primary."""
    col_pix, row_pix = wcs.celestial.world_to_pixel(coords_obs)
    col_pix = np.atleast_1d(np.asarray(col_pix, dtype=np.float64))
    row_pix = np.atleast_1d(np.asarray(row_pix, dtype=np.float64))
    ra = np.atleast_1d(np.asarray(coords_obs.icrs.ra.deg, dtype=np.float64))
    dec = np.atleast_1d(np.asarray(coords_obs.icrs.dec.deg, dtype=np.float64))
    if primary_sky_obs is None:
        return _ProjectedStars(col_pix, row_pix, mag_vals, ra=ra, dec=dec)
    near_primary = np.atleast_1d(coords_obs.separation(primary_sky_obs).arcsec < blend_sep_arcsec)
    tgt_col, tgt_row = wcs.celestial.world_to_pixel(primary_sky_obs)
    dist = np.hypot(col_pix - float(tgt_col), row_pix - float(tgt_row))
    return _ProjectedStars(col_pix, row_pix, mag_vals, near_primary, dist, ra=ra, dec=dec)


def _with_gaia(
    stars: _ProjectedStars,
    wcs: WCS,
    *,
    gaia_table: Table | str | os.PathLike[str] | None,
    gaia_mag_limit: float | None,
    obs_time: Time | str | float | None,
    target_coord: SkyCoord | tuple[float, float] | None,
    oscillation_band_uhz: tuple[float, float] | None,
    floor: float,
    value: float,
) -> _ProjectedStars:
    """Give every star an assumed variability, and add the Gaia stars the catalogue lacks.

    Catalogue stars are matched to Gaia DR3 (within 2 arcsec, Gaia positions moved by
    proper motion to the epoch of observation) and take the variability of their Gaia
    class (:func:`halophot.variability.classify_gaia`); unmatched stars, and all stars
    when there is no ``gaia_table``, take ``value``. With ``gaia_mag_limit`` set, Gaia
    sources brighter than it (``G``) that match no catalogue star are appended, with a
    TESS magnitude from ``G`` and ``BP-RP``, inside the area the catalogue covers.
    """
    gaia = None if gaia_table is None else load_gaia_table(gaia_table)
    if stars.ra is None or stars.dec is None:
        raise ValueError("Per-star contaminant rule needs catalogue sky positions.")
    obs = _coerce_obs_time(obs_time, wcs)
    epoch = float(obs.jyear) if obs is not None else None
    classes = None if gaia is None else classify_gaia(
        gaia, band_uhz=oscillation_band_uhz, floor=floor, value=value
    )
    var = assign_variability(
        stars.ra, stars.dec, gaia, epoch_jyear=epoch, band_uhz=oscillation_band_uhz,
        floor=floor, value=value, gaia_classes=classes,
    )
    col, row, mag = stars.col, stars.row, stars.mag
    ra, dec = stars.ra, stars.dec
    near_primary, dist_to_target = stars.near_primary, stars.dist_to_target
    a_j, label = var.value, var.label
    if gaia is not None and gaia_mag_limit is not None and mag is not None:
        def gcol(name: str, default: float = np.nan) -> np.ndarray:
            data = gaia_column(gaia, name)  # masked entries (NaN in the source file) come back as NaN
            return np.full(len(gaia), default) if data is None else np.asarray(data, dtype=float)

        g_ra, g_dec = gcol("ra"), gcol("dec")
        dt = 0.0 if epoch is None else epoch - 2016.0
        pm_ra = np.nan_to_num(gcol("pmra", 0.0))
        pm_dec = np.nan_to_num(gcol("pmdec", 0.0))
        g_ra = g_ra + pm_ra / np.cos(np.deg2rad(g_dec)) * dt / 3.6e6
        g_dec = g_dec + pm_dec * dt / 3.6e6
        g_mag = gcol("phot_g_mean_mag")
        bp_rp = gcol("bp_rp")
        cand = np.isfinite(g_ra) & np.isfinite(g_dec) & np.isfinite(g_mag) & (g_mag < float(gaia_mag_limit))
        if np.any(cand) and ra.size:
            gc = SkyCoord(ra=g_ra[cand] * u.deg, dec=g_dec[cand] * u.deg)
            _, sep, _ = gc.match_to_catalog_sky(SkyCoord(ra=ra * u.deg, dec=dec * u.deg))
            new = np.flatnonzero(cand)[sep.arcsec > 2.0]
            if target_coord is not None and new.size:
                if isinstance(target_coord, SkyCoord):
                    tgt = target_coord.icrs
                else:
                    tgt = SkyCoord(ra=float(target_coord[0]) * u.deg, dec=float(target_coord[1]) * u.deg)
                pix_scale_arcsec, _, _ = _stamp_geometry(wcs)
                far = SkyCoord(ra=g_ra[new] * u.deg, dec=g_dec[new] * u.deg).separation(tgt).arcsec
                new = new[far > max(1.5 * pix_scale_arcsec, 6.0)]
            if new.size:
                n_col, n_row = wcs.celestial.world_to_pixel(SkyCoord(ra=g_ra[new] * u.deg, dec=g_dec[new] * u.deg))
                n_col, n_row = np.atleast_1d(n_col).astype(float), np.atleast_1d(n_row).astype(float)
                finite = np.isfinite(col) & np.isfinite(row)
                inside = (
                    (n_col >= np.min(col[finite])) & (n_col <= np.max(col[finite]))
                    & (n_row >= np.min(row[finite])) & (n_row <= np.max(row[finite]))
                )
                new, n_col, n_row = new[inside], n_col[inside], n_row[inside]
                assert classes is not None  # these sources are in Gaia: classified directly
                n_a, n_label = classes.variability[new], classes.label[new]
                if near_primary is not None and dist_to_target is not None:  # new stars are not blends
                    near_primary = np.concatenate([near_primary, np.zeros(new.size, dtype=bool)])
                    dist_to_target = np.concatenate([dist_to_target, np.full(new.size, np.inf)])
                col = np.concatenate([col, n_col])
                row = np.concatenate([row, n_row])
                mag = np.concatenate([mag, gaia_to_tmag(g_mag[new], bp_rp[new])])
                ra = np.concatenate([ra, g_ra[new]])
                dec = np.concatenate([dec, g_dec[new]])
                a_j = np.concatenate([a_j, n_a])
                label = np.concatenate([label, n_label])
    return _ProjectedStars(
        col, row, mag, ra=ra, dec=dec, variability=a_j, variability_label=label, epoch_jyear=epoch,
        near_primary=near_primary, dist_to_target=dist_to_target,
    )


def _star_disc_mask(
    stars: _ProjectedStars,
    faint_lim: float | np.ndarray,
    *,
    shape: tuple[int, int],
    sigma_prf_pix: float,
    radius_pix: float | None,
) -> np.ndarray:
    """Render Gaussian-PRF discs for stars brighter than the per-star ``faint_lim``.

    The disc radius is where a star of magnitude ``m`` falls to the flux of a
    star at the limit, ``r^2 = 2 sigma^2 ln(10) / 2.5 * (faint_lim - m) + 0.5``.
    Stars close enough to the primary that their disc would swallow it are
    treated as blends and skipped, so the target core is never self-masked.
    """
    ny, nx = shape
    out = np.zeros(shape, dtype=bool)
    keep = np.isfinite(stars.col) & np.isfinite(stars.row)
    if stars.mag is not None:
        lim = np.broadcast_to(np.asarray(faint_lim, dtype=np.float64), stars.mag.shape)
        keep &= stars.mag <= lim
    if radius_pix is not None:
        radii = np.full(stars.col.shape, float(radius_pix), dtype=np.float64)
    elif stars.mag is not None:
        delta_m = np.maximum(lim - stars.mag, 0.0)
        radii = np.sqrt(2.0 * (sigma_prf_pix**2) * (math.log(10.0) / 2.5) * delta_m + 0.5)
    else:
        radii = np.full(stars.col.shape, max(2.0 * sigma_prf_pix, 1.0), dtype=np.float64)
    if stars.near_primary is not None and stars.dist_to_target is not None:
        keep &= ~(stars.near_primary & (stars.dist_to_target <= radii))

    for c_s, r_s, rad in zip(stars.col[keep], stars.row[keep], radii[keep], strict=True):
        r0, r1 = max(math.floor(r_s - rad), 0), min(math.ceil(r_s + rad), ny - 1)
        c0, c1 = max(math.floor(c_s - rad), 0), min(math.ceil(c_s + rad), nx - 1)
        if r0 > r1 or c0 > c1:
            continue
        yy, xx = np.ogrid[r0 : r1 + 1, c0 : c1 + 1]
        out[r0 : r1 + 1, c0 : c1 + 1] |= (xx - c_s) ** 2 + (yy - r_s) ** 2 <= rad**2
    return out


def _is_kepler_like(mission: str | None, pix_scale_arcsec: float) -> bool:
    """Return ``True`` for *Kepler*/*K2* (by name, else by a ``< 10''`` plate scale)."""
    if mission is not None and str(mission).strip():
        return str(mission).strip().upper() in ("KEPLER", "K2")
    return pix_scale_arcsec < 10.0


def _local_contrast_limits(
    col_pix: np.ndarray,
    row_pix: np.ndarray,
    local_flux_2d: np.ndarray,
    *,
    zp: float,
) -> np.ndarray:
    """Per-star faint limit ``m_loc + 5.0`` from the local wing surface brightness.

    ``local_flux_2d`` (e-/s per pixel) is median-filtered over 5x5 pixels so a
    contaminant's own peak cannot raise its local background and hide itself.
    Non-finite pixels (e.g. saturated cores) are ignored by the median rather
    than filled with zero, which would drag the wing level down beside them.
    Each star reads the nearest in-bounds pixel, converts it to a surface
    brightness ``m_loc = zp - 2.5 log10(max(F_loc, 1))``, and is kept if it is
    within 5 mag (a ``1e-2`` flux ratio) of that pixel.
    """
    smooth = _nan_median_5x5(np.asarray(local_flux_2d, dtype=np.float64))
    ny, nx = smooth.shape
    ci = np.clip(np.rint(np.nan_to_num(col_pix)), 0, nx - 1).astype(np.int64)
    ri = np.clip(np.rint(np.nan_to_num(row_pix)), 0, ny - 1).astype(np.int64)
    m_loc = zp - 2.5 * np.log10(np.maximum(smooth[ri, ci], 1.0))
    return m_loc + _LOCAL_CONTRAST_MAG


def _nan_median_5x5(img: np.ndarray) -> np.ndarray:
    """NaN-ignoring 5x5 median (edge-replicated borders; all-NaN windows give 0)."""
    clean = np.where(np.isfinite(img), np.maximum(img, 0.0), np.nan)
    padded = np.pad(clean, 2, mode="edge")
    out = np.zeros(clean.shape, dtype=np.float64)
    rows = max(1, 1_000_000 // (25 * max(clean.shape[1], 1)))
    for r0 in range(0, clean.shape[0], rows):
        r1 = min(r0 + rows, clean.shape[0])
        win = np.lib.stride_tricks.sliding_window_view(padded[r0 : r1 + 4], (5, 5))
        win = win.reshape(r1 - r0, clean.shape[1], 25)
        has = np.any(np.isfinite(win), axis=-1)
        if np.any(has):
            out[r0:r1][has] = np.nanmedian(win[has], axis=-1)
    return out


def _unsaturated_pixels(
    shape: tuple[int, int], local_flux_2d: np.ndarray | None, sat_rate: float
) -> np.ndarray:
    """Finite unsaturated pixels used by the crowding guard (all pixels if unknown)."""
    if local_flux_2d is None:
        return np.ones(shape, dtype=bool)
    lf = np.asarray(local_flux_2d, dtype=np.float64)
    finite = np.isfinite(lf)
    unsat = finite & (lf < sat_rate)
    if np.any(unsat):
        return unsat
    return finite if np.any(finite) else np.ones(shape, dtype=bool)


def _crowding_guarded_mask(
    render: Any,
    local_lim: np.ndarray,
    *,
    sky_mag_limit: float,
    eligible: np.ndarray,
    apply_guard: bool,
) -> np.ndarray:
    """Render the star mask, stepping the faint limit brighter if it would mask > 70%.

    In crowded Galactic-plane fields a sky-limited cut can blank almost the
    whole stamp. The cap is lowered in 0.5 mag steps (down to
    ``min(11, sky_mag_limit)``) until at least 30% of the eligible pixels
    remain unmasked.
    """
    floor = min(_CROWDING_FLOOR_MAG, sky_mag_limit)
    mask = render(np.minimum(local_lim, sky_mag_limit))
    if not apply_guard or not np.any(eligible):
        return mask
    cap, k = sky_mag_limit, 0
    while float(np.mean(mask[eligible])) > _CROWDING_MAX_MASKED_FRAC and cap > floor:
        k += 1
        cap = max(sky_mag_limit - _CROWDING_STEP_MAG * k, floor)
        mask = render(np.minimum(local_lim, cap))
    return mask


def _resolve_tpf_wcs(tpf: Any) -> WCS | None:
    try:
        cand = getattr(tpf, "wcs", None)
    except (AttributeError, KeyError):
        cand = None
    if cand is not None and cand.has_celestial:
        return cand
    hdul = getattr(tpf, "hdu", None)
    if hdul is not None:
        if "APERTURE" in hdul:
            ap_wcs = WCS(hdul["APERTURE"].header)
            if ap_wcs.has_celestial:
                return ap_wcs
        if len(hdul) > 2:
            hdu2_wcs = WCS(hdul[2].header)
            if hdu2_wcs.has_celestial:
                return hdu2_wcs
    return None


def _median_rate_image(
    flux_arr: np.ndarray,
    *,
    cad_idx: np.ndarray | None = None,
    bkg_arr: np.ndarray | None = None,
    bkgsub: bool = False,
    flux_scale: float = 1.0,
    bkg_scale: float = 1.0,
) -> np.ndarray:
    """Median total (background-restored) e-/s image from ~256 strided cadences.

    Only the strided sample is copied to ``float64``, never the full cube. When
    ``bkgsub`` is set the positive ``flux_bkg`` sky is added back so the image
    measures the true local surface brightness seen by the detector.
    """
    idx = np.arange(flux_arr.shape[0]) if cad_idx is None else np.asarray(cad_idx)
    idx = idx[:: max(1, idx.size // 256)]
    out = np.full(flux_arr.shape[1:], np.nan, dtype=np.float64)
    if idx.size == 0:
        return out
    sample = np.asarray(flux_arr[idx], dtype=np.float64) * float(flux_scale)
    if bkgsub and bkg_arr is not None:
        b_sample = np.asarray(bkg_arr[idx], dtype=np.float64) * float(bkg_scale)
        sample = np.where(np.isfinite(b_sample), sample + np.maximum(b_sample, 0.0), sample)
    any_fin = np.any(np.isfinite(sample), axis=0)
    if np.any(any_fin):
        out[any_fin] = np.nanmedian(sample[:, any_fin], axis=0)
    return out


def _tpf_local_flux_image(tpf: Any, flux_view: np.ndarray, flux_scale: float) -> np.ndarray:
    """Median total e-/s image of a ``TargetPixelFile`` for local-contrast star masking."""
    try:
        fb_attr = getattr(tpf, "flux_bkg", None)
    except (AttributeError, KeyError):
        fb_attr = None
    if fb_attr is None:
        return _median_rate_image(flux_view, flux_scale=flux_scale)
    bkg_view = np.asarray(fb_attr.value if hasattr(fb_attr, "value") else fb_attr)
    bkg_unit = _resolve_tpf_column_unit(tpf, "FLUX_BKG", getattr(fb_attr, "unit", None))
    bkg_scale = flux_scale if _is_integrated_count_unit(bkg_unit) else 1.0
    return _median_rate_image(
        flux_view,
        bkg_arr=bkg_view,
        bkgsub=read_bkgsub_state(tpf, warn_legacy_mundey=False),
        flux_scale=flux_scale,
        bkg_scale=bkg_scale,
    )


def _resolve_tpf_obs_time(tpf: Any) -> Time | None:
    t_attr = getattr(tpf, "time", None)
    if t_attr is None or len(t_attr) == 0:
        return None
    jd_vals = np.asarray(t_attr.jd, dtype=np.float64)
    fin_jd = jd_vals[np.isfinite(jd_vals)]
    if fin_jd.size == 0:
        return None
    return Time(float(np.median(fin_jd)), format="jd", scale="tdb")


def remove_stars(
    tpf: Any,
    *,
    wcs: WCS | None = None,
    catalog_table: Table | str | os.PathLike[str] | None = None,
    offline: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    strict_hpc: bool = False,
    target_coord: SkyCoord | tuple[float, float] | None = None,
    target_mag: float | None = None,
    target_exclusion_arcsec: float | None = None,
    mag_limit: float | None = None,
    radius_pix: float | None = None,
    obs_time: Time | str | float | None = None,
    catalog: str = "TIC",
    mission: str | None = None,
) -> Any:
    """Mask background contaminant stars on a ``TargetPixelFile`` or 3D flux array via WCS."""
    if hasattr(tpf, "hdu") and hasattr(tpf, "flux"):
        resolved_wcs = wcs if wcs is not None else _resolve_tpf_wcs(tpf)
        if resolved_wcs is None or not resolved_wcs.has_celestial:
            raise ValueError("TargetPixelFile has no valid celestial WCS for remove_stars.")
        resolved_target = target_coord
        if resolved_target is None:
            try:
                ra_t = getattr(tpf, "ra", None)
                dec_t = getattr(tpf, "dec", None)
            except (AttributeError, KeyError):
                ra_t, dec_t = None, None
            if ra_t is not None and dec_t is not None:
                resolved_target = (float(ra_t), float(dec_t))
        resolved_obs_time = obs_time if obs_time is not None else _resolve_tpf_obs_time(tpf)
        flux_view = np.asarray(tpf.flux.value if hasattr(tpf.flux, "value") else tpf.flux)
        tpf_flux_unit = _resolve_tpf_column_unit(tpf, "FLUX", getattr(tpf.flux, "unit", None))
        flux_scale = 1.0
        if _is_integrated_count_unit(tpf_flux_unit):
            t_attr = getattr(tpf, "time", None)
            dt_tpf = 1.0 / 48.0
            if t_attr is not None and len(t_attr) > 1:
                tv = np.asarray(t_attr.value, dtype=np.float64)
                d_tv = np.diff(tv[np.isfinite(tv)])
                pos_d = d_tv[d_tv > 0.0]
                if pos_d.size > 0:
                    dt_tpf = float(np.median(pos_d))
            flux_scale = 1.0 / _resolve_cadence_exposure_sec(tpf, dt_tpf)

        try:
            tpf_mission = getattr(tpf, "mission", None)
        except (AttributeError, KeyError):
            tpf_mission = None
        eff_mission_tpf = mission if mission is not None else tpf_mission
        resolved_target_mag = (
            target_mag
            if target_mag is not None
            else _estimate_target_mag(
                tpf=tpf,
                flux=flux_view,
                mission=eff_mission_tpf,
                flux_scale=flux_scale,
            )
        )

        ny, nx = int(tpf.flux.shape[1]), int(tpf.flux.shape[2])
        star_mask = mask_background_stars(
            resolved_wcs,
            (ny, nx),
            catalog_table=catalog_table,
            offline=offline,
            cache_dir=cache_dir,
            strict_hpc=strict_hpc,
            target_coord=resolved_target,
            target_mag=resolved_target_mag,
            target_exclusion_arcsec=target_exclusion_arcsec,
            mag_limit=mag_limit,
            radius_pix=radius_pix,
            obs_time=resolved_obs_time,
            catalog=catalog,
            local_flux_2d=_tpf_local_flux_image(tpf, flux_view, flux_scale),
            mission=eff_mission_tpf,
        )

        copied_hdus = []
        for idx, hdu in enumerate(tpf.hdu):
            if idx == 1 and isinstance(hdu, fits.BinTableHDU):
                copied_hdus.append(
                    fits.BinTableHDU(
                        data=hdu.data.copy(),
                        header=hdu.header.copy(),
                        name=hdu.name,
                    )
                )
            else:
                copied_hdus.append(hdu.copy())
        hdul_copy = fits.HDUList(copied_hdus)
        flux_raw = np.array(hdul_copy[1].data["FLUX"], copy=True)
        flux_raw[:, star_mask] = np.nan
        hdul_copy[1].data["FLUX"][:] = flux_raw

        if "PIXEL_QUALITY" in hdul_copy:
            pq = np.asarray(hdul_copy["PIXEL_QUALITY"].data, dtype=np.uint16).copy()
        else:
            pq = np.zeros((ny, nx), dtype=np.uint16)
        pq[star_mask] |= np.uint16(PixelQuality.SOURCE_MASK)
        if "PIXEL_QUALITY" in hdul_copy:
            hdul_copy["PIXEL_QUALITY"].data = pq
        else:
            hdul_copy.append(fits.ImageHDU(data=pq, name="PIXEL_QUALITY"))

        new_tpf = copy.copy(tpf)
        new_tpf.hdu = hdul_copy
        return new_tpf

    arr = np.asarray(tpf)
    if arr.ndim != 3:
        raise TypeError(
            "remove_stars expects a lightkurve.TargetPixelFile or 3D (N_cad, ny, nx) array; "
            f"got {type(tpf).__name__} with ndim={arr.ndim}."
        )
    if wcs is None:
        raise ValueError(
            "remove_stars on a raw 3D flux array requires a celestial astropy.wcs.WCS via wcs=..."
        )

    resolved_arr_mag = (
        target_mag if target_mag is not None else _estimate_target_mag(flux=arr, mission=mission)
    )
    star_mask = mask_background_stars(
        wcs,
        (arr.shape[1], arr.shape[2]),
        catalog_table=catalog_table,
        offline=offline,
        cache_dir=cache_dir,
        strict_hpc=strict_hpc,
        target_coord=target_coord,
        target_mag=resolved_arr_mag,
        target_exclusion_arcsec=target_exclusion_arcsec,
        mag_limit=mag_limit,
        radius_pix=radius_pix,
        obs_time=obs_time,
        catalog=catalog,
        local_flux_2d=_median_rate_image(arr),
        mission=mission,
    )
    out = np.array(arr, dtype=np.result_type(arr.dtype, np.float32), copy=True)
    out[:, star_mask] = np.nan
    return out


def _chunked_flux_stats(
    flux_arr: np.ndarray,
    good_idx: np.ndarray,
    *,
    flux_scale: float = 1.0,
    minflux: float = -100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream ``(fin_counts, min_img, max_img, low_counts, sum_img, sum_sq_img)`` in bounded RAM."""
    _, ny, nx = flux_arr.shape
    fin_counts = np.zeros((ny, nx), dtype=np.int64)
    low_counts = np.zeros((ny, nx), dtype=np.int64)
    min_img = np.full((ny, nx), np.inf, dtype=np.float64)
    max_img = np.full((ny, nx), -np.inf, dtype=np.float64)
    sum_img = np.zeros((ny, nx), dtype=np.float64)
    sum_sq_img = np.zeros((ny, nx), dtype=np.float64)
    min_thresh = float(minflux)

    for start in range(0, good_idx.size, _MASK_CHUNK_CADENCES):
        idx_chunk = good_idx[start : start + _MASK_CHUNK_CADENCES]
        chunk = np.asarray(flux_arr[idx_chunk], dtype=np.float64)
        if flux_scale != 1.0:
            chunk = chunk * flux_scale
        fin = np.isfinite(chunk)
        clean = np.where(fin, chunk, 0.0)
        fin_counts += np.sum(fin, axis=0)
        low_counts += np.sum(fin & (chunk < min_thresh), axis=0)
        min_img = np.minimum(min_img, np.min(np.where(fin, chunk, np.inf), axis=0))
        max_img = np.maximum(max_img, np.max(np.where(fin, chunk, -np.inf), axis=0))
        sum_img += np.sum(clean, axis=0)
        sum_sq_img += np.sum(np.square(clean), axis=0)

    return fin_counts, min_img, max_img, low_counts, sum_img, sum_sq_img


def _strip_percentile_unsub(
    flux_arr: np.ndarray,
    good_idx: np.ndarray,
    *,
    bkg_arr: np.ndarray | None,
    bkgsub: bool,
    flux_scale: float = 1.0,
    bkg_scale: float = 1.0,
    percentile: float = 99.0,
) -> np.ndarray:
    """Compute exact ``percentile`` unsubtracted flux row-by-row in bounded host memory."""
    _, ny, nx = flux_arr.shape
    pct_img = np.full((ny, nx), np.nan, dtype=np.float64)
    add_bkg = bkgsub and bkg_arr is not None

    for r in range(ny):
        strip = np.asarray(flux_arr[good_idx, r, :], dtype=np.float64)
        if flux_scale != 1.0:
            strip = strip * flux_scale
        if add_bkg:
            assert bkg_arr is not None
            b_strip = np.asarray(bkg_arr[good_idx, r, :], dtype=np.float64)
            if bkg_scale != 1.0:
                b_strip = b_strip * bkg_scale
            strip = np.where(np.isfinite(b_strip), strip + np.maximum(b_strip, 0.0), strip)
        any_fin = np.any(np.isfinite(strip), axis=0)
        if np.any(any_fin):
            pct_img[r, any_fin] = np.nanpercentile(strip[:, any_fin], float(percentile), axis=0)
    return pct_img


def _sample_sky_percentile(
    src_arr: np.ndarray,
    good_idx: np.ndarray,
    pix_sel: np.ndarray,
    *,
    src_scale: float,
    spatial_q: float,
) -> np.ndarray:
    """Stream per-cadence spatial ``spatial_q`` percentile over ``pix_sel`` across ``good_idx``."""
    sel_r, sel_c = np.where(pix_sel)
    cad_sky = np.full(good_idx.size, np.nan, dtype=np.float64)
    if sel_r.size == 0:
        return cad_sky
    for start in range(0, good_idx.size, _MASK_CHUNK_CADENCES):
        stop = min(start + _MASK_CHUNK_CADENCES, good_idx.size)
        sub = np.asarray(src_arr[good_idx[start:stop]][:, sel_r, sel_c], dtype=np.float64)
        if src_scale != 1.0:
            sub = sub * src_scale
        fin_row = np.any(np.isfinite(sub), axis=1)
        if np.any(fin_row):
            cad_sky[start:stop][fin_row] = np.nanpercentile(sub[fin_row], spatial_q, axis=1)
    return cad_sky


_GLARE_SPAN_MAX_PIX: int = 4096  # strided pixel budget for the per-cadence sky P95 - P05 span
_GLARE_CHUNK_ELEMENTS: int = 4_000_000  # ~32 MB of float64 per streamed sky chunk
_GLARE_GAP_REACH: int = 8  # cadences either side of a data gap treated as "near_gap"
_GLARE_TIME_GAP_DAYS: float = 0.20
_GLARE_MAX_FLOOD_FRAC: float = 0.45


def _sample_sky_median_and_span(
    src_arr: np.ndarray,
    good_idx: np.ndarray,
    sky_sel: np.ndarray,
    span_sel: np.ndarray,
    *,
    src_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream per-cadence sky median over ``sky_sel`` and ``P95 - P05`` spread over ``span_sel``.

    The spread pixels are spatially strided to at most ``_GLARE_SPAN_MAX_PIX``
    and cadences are chunked so that a 1776-row 20-s stamp stays within tens of MB.
    """
    sky_r, sky_c = np.where(sky_sel)
    span_r, span_c = np.where(span_sel)
    stride = max(1, math.ceil(span_r.size / _GLARE_SPAN_MAX_PIX))
    span_r, span_c = span_r[::stride], span_c[::stride]
    rr, cc = np.concatenate([sky_r, span_r]), np.concatenate([sky_c, span_c])
    n_sky = sky_r.size
    cad_sky = np.full(good_idx.size, np.nan, dtype=np.float64)
    cad_span = np.full(good_idx.size, np.nan, dtype=np.float64)
    if n_sky == 0 or span_r.size == 0:
        return cad_sky, cad_span
    chunk = int(np.clip(_GLARE_CHUNK_ELEMENTS // rr.size, 16, _MASK_CHUNK_CADENCES))
    for start in range(0, good_idx.size, chunk):
        stop = min(start + chunk, good_idx.size)
        sub = np.asarray(src_arr[good_idx[start:stop]][:, rr, cc], dtype=np.float64) * src_scale
        sky_part, span_part = sub[:, :n_sky], sub[:, n_sky:]
        fin_sky = np.any(np.isfinite(sky_part), axis=1)
        if np.any(fin_sky):
            cad_sky[start:stop][fin_sky] = np.nanmedian(sky_part[fin_sky], axis=1)
        fin_span = np.any(np.isfinite(span_part), axis=1)
        if np.any(fin_span):
            p05, p95 = np.nanpercentile(span_part[fin_span], [5.0, 95.0], axis=1)
            cad_span[start:stop][fin_span] = p95 - p05
    return cad_sky, cad_span


def _glare_near_gap(
    flux_arr: np.ndarray,
    good_idx: np.ndarray,
    probe_pix: np.ndarray,
    *,
    times: np.ndarray | None,
) -> np.ndarray:
    """Flag cadences within 8 positions of the orbit ends or any data gap.

    Gaps are index jumps ``> 4`` in ``good_idx`` (frames already blanked by
    ``mundey`` or dropped at perigee downlink), time jumps ``> 0.20 d``, and
    frames whose ``flux_arr`` is all-``NaN`` on a small probe pixel set.
    """
    n = good_idx.size
    edge = np.zeros(n, dtype=bool)
    edge[: min(_GLARE_GAP_REACH, n)] = True
    edge[max(n - _GLARE_GAP_REACH, 0) :] = True
    jumps = np.diff(good_idx) > 4
    if times is not None and np.shape(times) == np.shape(flux_arr)[:1]:
        t_good = np.asarray(times, dtype=np.float64)[good_idx]
        with np.errstate(invalid="ignore"):
            jumps |= np.diff(t_good) > _GLARE_TIME_GAP_DAYS
    gap_mark = np.zeros(n, dtype=bool)
    gap_mark[:-1] |= jumps
    gap_mark[1:] |= jumps
    pr, pc = np.where(probe_pix)
    if pr.size > 0:
        sel = np.linspace(0, pr.size - 1, min(64, pr.size)).astype(np.int64)
        for start in range(0, n, _MASK_CHUNK_CADENCES):
            stop = min(start + _MASK_CHUNK_CADENCES, n)
            probe = np.asarray(flux_arr[good_idx[start:stop]][:, pr[sel], pc[sel]])
            gap_mark[start:stop] |= ~np.any(np.isfinite(probe), axis=1)
    if np.any(gap_mark):
        reach = np.ones(2 * _GLARE_GAP_REACH + 1, dtype=bool)
        edge |= ndimage.binary_dilation(gap_mark, structure=reach)
    return edge


def _robust_quiet_baseline(values: np.ndarray) -> tuple[float, float]:
    """Median and ``1.4826 * MAD`` over the quietest 75% of finite ``values``."""
    fin = values[np.isfinite(values)]
    if fin.size == 0:
        return np.inf, 0.0
    low = fin[fin <= np.percentile(fin, 75.0)]
    med = float(np.median(low))
    return med, float(1.4826 * np.median(np.abs(low - med)))


def _hysteretic_glare_mask(
    cad_sky: np.ndarray,
    cad_span: np.ndarray,
    near_gap: np.ndarray,
    *,
    sat_val: float,
    p05_sky: float,
) -> np.ndarray:
    """Grow high-glare seeds into their rising/falling Earthshine shoulders.

    Seeds are cadences whose median sky or spatial sky gradient (``P95 - P05``)
    is far above the quiet-orbit baseline, with a lower bar next to data gaps
    where perigee glare has already blanked the core of the event. Seeds are
    then flood-filled through every contiguous moderately elevated cadence.
    """
    p50_sky, sig_sky = _robust_quiet_baseline(cad_sky)
    p50_span, sig_span = _robust_quiet_baseline(cad_span)
    fin = np.isfinite(cad_sky)
    sky = np.where(fin, cad_sky, -np.inf)
    span = np.where(np.isfinite(cad_span), cad_span, -np.inf)

    def _above(vals: np.ndarray, base: float, sig: float, k: float, floor_frac: float) -> np.ndarray:
        return vals >= base + max(k * sig, floor_frac * sat_val)

    seed = fin & (sky >= max(0.20 * sat_val, p05_sky + 0.15 * sat_val))
    seed |= _above(span, p50_span, sig_span, 15.0, 0.015)
    seed |= near_gap & (
        _above(sky, p50_sky, sig_sky, 8.0, 0.012) | _above(span, p50_span, sig_span, 8.0, 0.004)
    )
    shoulder = fin & (
        _above(sky, p50_sky, sig_sky, 5.0, 0.006) | _above(span, p50_span, sig_span, 5.0, 0.0025)
    )
    if not np.any(seed):
        return seed
    grown = ndimage.binary_propagation(seed, mask=shoulder | seed)
    if np.mean(grown) > _GLARE_MAX_FLOOD_FRAC and np.mean(seed) <= _GLARE_MAX_FLOOD_FRAC:
        return seed
    return grown


def _target_neighbourhood(
    base_finite_pix: np.ndarray, fin_counts: np.ndarray, sum_img: np.ndarray
) -> np.ndarray:
    """Pixels within 20 rows of the brightest mean-flux row (robust to single cosmic rays)."""
    ny = base_finite_pix.shape[0]
    row_has_fin = np.any(base_finite_pix, axis=1)
    mean_img = np.where(fin_counts > 0, sum_img / np.maximum(fin_counts, 1), -np.inf)
    safe_mean = np.where(base_finite_pix & np.isfinite(mean_img), mean_img, -np.inf)
    row_peaks = np.where(row_has_fin, np.max(safe_mean, axis=1), -np.inf)
    peak_row = int(np.argmax(row_peaks))
    return base_finite_pix & (np.abs(np.arange(ny)[:, None] - peak_row) <= 20)


def _detect_glare_cadences(
    flux_arr: np.ndarray,
    good_idx: np.ndarray,
    base_finite_pix: np.ndarray,
    *,
    fin_counts: np.ndarray,
    sum_img: np.ndarray,
    bkg_arr: np.ndarray | None,
    bkgsub: bool,
    pq: np.ndarray | None,
    qual_excl: np.ndarray,
    flux_scale: float,
    bkg_scale: float,
    resolved_sat: float,
    times: np.ndarray | None = None,
) -> np.ndarray:
    """Identify perigee scattered-light glare cadences, including their shoulders.

    The sky is read directly from ``flux_bkg`` (when ``bkgsub``) or from
    ``PixelQuality.BKG_USED`` pixels: per cadence we track the median sky near
    the target and the ``P95 - P05`` spatial spread across the stamp, which
    picks up the steep top-to-bottom Earthshine gradients of tall bleed stamps
    that a degree-1 background plane cannot remove. High-glare seeds are grown
    hysteretically into the adjoining 0.5-1.5 d rising and falling shoulders
    (see :func:`_hysteretic_glare_mask`). Without a direct sky measurement the
    10th-percentile stamp floor is thresholded at ``max(0.45, p05 + 0.30) * sat``
    as before, and unsubtracted sky sampling is guarded by ``p05 < 0.15 * sat``.
    """
    no_glare = np.zeros(good_idx.size, dtype=bool)
    if good_idx.size == 0 or not np.any(base_finite_pix):
        return no_glare
    sat_val = float(resolved_sat)
    near_target = _target_neighbourhood(base_finite_pix, fin_counts, sum_img)

    if bkgsub:
        if bkg_arr is None:
            return no_glare
        src_arr, src_scale, span_sel = bkg_arr, bkg_scale, base_finite_pix
        sky_sel = near_target if np.any(near_target) else base_finite_pix
    else:
        bkg_pix = (
            base_finite_pix & ((pq & np.uint16(PixelQuality.BKG_USED)) != 0)
            if pq is not None
            else np.zeros_like(base_finite_pix)
        )
        if not np.any(bkg_pix):
            non_qual = base_finite_pix & ~qual_excl
            floor_sky = _sample_sky_percentile(
                flux_arr,
                good_idx,
                non_qual if np.any(non_qual) else base_finite_pix,
                src_scale=flux_scale,
                spatial_q=10.0,
            )
            return _floor_glare_mask(floor_sky, sat_val)
        src_arr, src_scale, span_sel = flux_arr, flux_scale, bkg_pix
        near_bkg = near_target & bkg_pix
        sky_sel = near_bkg if np.any(near_bkg) else bkg_pix

    cad_sky, cad_span = _sample_sky_median_and_span(
        src_arr, good_idx, sky_sel, span_sel, src_scale=src_scale
    )
    fin_sky = cad_sky[np.isfinite(cad_sky)]
    if fin_sky.size == 0 or (bkgsub and not np.any(fin_sky > 0.0)):
        return no_glare
    p05_sky = float(np.percentile(fin_sky, 5.0))
    if not bkgsub and p05_sky >= 0.15 * sat_val:
        return no_glare
    near_gap = _glare_near_gap(flux_arr, good_idx, base_finite_pix, times=times)
    return _hysteretic_glare_mask(cad_sky, cad_span, near_gap, sat_val=sat_val, p05_sky=p05_sky)


def _floor_glare_mask(floor_sky: np.ndarray, sat_val: float) -> np.ndarray:
    """Threshold the 10th-percentile stamp floor when no direct sky measurement exists."""
    fin_sky = floor_sky[np.isfinite(floor_sky)]
    if fin_sky.size == 0:
        return np.zeros(floor_sky.size, dtype=bool)
    p05_sky = float(np.percentile(fin_sky, 5.0))
    if p05_sky >= 0.15 * sat_val:
        return np.zeros(floor_sky.size, dtype=bool)
    glare_thresh = max(0.45 * sat_val, p05_sky + 0.30 * sat_val)
    return np.isfinite(floor_sky) & (floor_sky >= glare_thresh)


_LAG1_GAUSS_MAD_SCALE = 0.95387255  # sqrt(2) * Phi^-1(3/4) for i.i.d. Gaussian lag-1 differences
_MAX_SKY_EQ_2MIN_CADENCES = 900.0  # 900 * 2 min = 30 h cap against static sub-e-/s sky pedestals


def _safe_col_nanmedian(arr: np.ndarray) -> np.ndarray:
    """Column-wise ``nanmedian`` returning ``NaN`` on empty/all-``NaN`` columns without warnings."""
    out = np.full(arr.shape[1], np.nan, dtype=np.float64)
    if arr.shape[0] == 0:
        return out
    fin = np.any(np.isfinite(arr), axis=0)
    if np.any(fin):
        out[fin] = np.nanmedian(arr[:, fin], axis=0)
    return out


def _eval_sky_cols(
    sub: np.ndarray,
    diffs: np.ndarray,
    n_fin: np.ndarray,
    *,
    scale_2min: float,
    pedestal_factor: float,
) -> np.ndarray:
    """Classify zero-mean background-subtracted sky columns from ``sub`` and lag-1 ``diffs``."""
    q50 = _safe_col_nanmedian(sub)
    med_diff = _safe_col_nanmedian(diffs)
    mad_diff = _safe_col_nanmedian(np.abs(diffs - med_diff))
    sigma_white_2min = (mad_diff / _LAG1_GAUSS_MAD_SCALE) * scale_2min
    mad_lvl = _safe_col_nanmedian(np.abs(sub - q50)) / 0.67448975
    sigma_ref = np.where(sigma_white_2min > 0.0, sigma_white_2min, mad_lvl * scale_2min)
    se_q50 = np.sqrt(np.pi / (2.0 * np.maximum(n_fin, 1))) * (sigma_ref / scale_2min)
    sky_cut = np.maximum(3.5 * se_q50, pedestal_factor * sigma_ref)
    no_sig = np.where(sigma_ref > 0.0, q50 < sky_cut, q50 <= 0.0)
    return (n_fin > 0) & np.isfinite(q50) & no_sig


def _zero_mean_sky_mask(
    flux_arr: np.ndarray,
    good_idx: np.ndarray,
    cand_pix: np.ndarray,
    *,
    flux_scale: float = 1.0,
    exp_sec: float = 120.0,
) -> np.ndarray:
    """Flag background-subtracted candidate pixels lacking cosmic-ray-robust 2-min stellar flux.

    Estimates per-pixel white photon/read noise from true adjacent-cadence lag-1
    differences (``MAD(x_{t+1} - x_t) / (sqrt(2) Phi^-1(3/4))``), scales photon-rate
    standard deviation consistently across all mission exposure times via
    ``sqrt(dt_eff / 120 s)`` (matching ``min_snr``), and caps effective integration
    at ``900 * 2 min = 30 h`` so weak static Chebyshev sky-fit pedestals are excluded.
    """
    ny, nx = cand_pix.shape
    out = np.zeros((ny, nx), dtype=bool)
    if good_idx.size < 20 or not np.any(cand_pix):
        return out
    cand_r, cand_c = np.where(cand_pix)
    dt_eff = float(exp_sec) if (np.isfinite(exp_sec) and exp_sec > 0.0) else 120.0
    max_pairs = max(
        1024,
        int(math.ceil(0.5 * _MAX_SKY_EQ_2MIN_CADENCES * 120.0 / dt_eff)),
    )
    if good_idx.size <= 2 * max_pairs:
        sel_idx = good_idx
        pos_a: np.ndarray | None = None
        pos_b: np.ndarray | None = None
        contig = np.diff(good_idx) == 1
    else:
        base_pos = np.linspace(0, good_idx.size - 2, max_pairs, dtype=int)
        idx_a = good_idx[base_pos]
        idx_b = good_idx[base_pos + 1]
        sel_idx, inv_idx = np.unique(np.concatenate([idx_a, idx_b]), return_inverse=True)
        pos_a = inv_idx[: base_pos.size]
        pos_b = inv_idx[base_pos.size :]
        contig = (idx_b - idx_a) == 1
    has_contig = bool(np.any(contig))

    scale_2min = math.sqrt(dt_eff / 120.0)
    pedestal_factor = 3.5 * math.sqrt(math.pi / (2.0 * _MAX_SKY_EQ_2MIN_CADENCES))

    subsampled = good_idx.size > 2 * max_pairs
    sparse_cap = min(128, good_idx.size)
    for p0 in range(0, cand_r.size, 512):
        p1 = min(p0 + 512, cand_r.size)
        rr, cc = cand_r[p0:p1], cand_c[p0:p1]
        sub = np.asarray(flux_arr[sel_idx][:, rr, cc], dtype=np.float64)
        if flux_scale != 1.0:
            sub = sub * flux_scale
        n_fin = np.sum(np.isfinite(sub), axis=0)
        pair_diffs = np.diff(sub, axis=0) if pos_a is None else (sub[pos_b] - sub[pos_a])
        diffs = pair_diffs[contig] if has_contig else pair_diffs
        chunk_sky = _eval_sky_cols(
            sub, diffs, n_fin, scale_2min=scale_2min, pedestal_factor=pedestal_factor
        )
        if subsampled and np.any(n_fin < sparse_cap):
            sp_cols = np.flatnonzero(n_fin < sparse_cap)
            for s0 in range(0, sp_cols.size, 32):
                sc_b = sp_cols[s0 : s0 + 32]
                full_b = np.asarray(flux_arr[good_idx][:, rr[sc_b], cc[sc_b]], dtype=np.float64)
                if flux_scale != 1.0:
                    full_b = full_b * flux_scale
                for m_idx, col_j in enumerate(sc_b):
                    f_pos = np.flatnonzero(np.isfinite(full_b[:, m_idx]))[: 2 * max_pairs]
                    if f_pos.size == 0:
                        chunk_sky[col_j] = False
                        continue
                    vals = full_b[f_pos, m_idx : m_idx + 1]
                    raw_d = vals[1:] - vals[:-1]
                    adj = (good_idx[f_pos[1:]] - good_idx[f_pos[:-1]]) == 1
                    d_col = raw_d[adj] if np.any(adj) else raw_d
                    chunk_sky[col_j] = bool(
                        _eval_sky_cols(
                            vals,
                            d_col,
                            np.array([f_pos.size]),
                            scale_2min=scale_2min,
                            pedestal_factor=pedestal_factor,
                        )[0]
                    )
        out[rr, cc] = chunk_sky
    return out


def _prune_disjoint_glitch_pixels(
    flux_arr: np.ndarray,
    good_idx: np.ndarray,
    cand_pix: np.ndarray,
    *,
    flux_scale: float,
    min_thresh: float,
) -> np.ndarray:
    """Prune disjoint multi-glitch pixels without blaming clean wings for stamp-wide bad frames."""
    cand_r, cand_c = np.where(cand_pix)
    n_cand = cand_r.size
    if n_cand <= 2:
        return cand_pix
    pix_low = np.zeros(n_cand, dtype=np.int64)
    wide_cut = max(2, int(math.ceil(0.20 * n_cand)))
    for start in range(0, good_idx.size, _MASK_CHUNK_CADENCES):
        stop = min(start + _MASK_CHUNK_CADENCES, good_idx.size)
        sub = np.asarray(flux_arr[good_idx[start:stop]][:, cand_r, cand_c], dtype=np.float64)
        if flux_scale != 1.0:
            sub = sub * flux_scale
        low_sub = np.isfinite(sub) & (sub < min_thresh)
        non_wide = np.sum(low_sub, axis=1) < wide_cut
        if np.any(non_wide):
            pix_low += np.sum(low_sub[non_wide], axis=0)
    keep_vec = pix_low == 0
    if int(np.sum(keep_vec)) < 2:
        keep_idx = np.argsort(pix_low, kind="stable")[: max(2, int(np.sum(pix_low <= 1)))]
        keep_vec = np.zeros(n_cand, dtype=bool)
        keep_vec[keep_idx] = True
    pruned = np.zeros_like(cand_pix)
    pruned[cand_r[keep_vec], cand_c[keep_vec]] = True
    return pruned


def _scan_candidate_cadences(
    flux_arr: np.ndarray,
    good_idx: np.ndarray,
    cand_r: np.ndarray,
    cand_c: np.ndarray,
    *,
    flux_scale: float,
    min_thresh: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(all_cand_finite, no_cand_glitch)`` across ``good_idx`` in bounded chunks."""
    all_cand_finite = np.ones(good_idx.size, dtype=bool)
    no_cand_glitch = np.ones(good_idx.size, dtype=bool)
    for start in range(0, good_idx.size, _MASK_CHUNK_CADENCES):
        stop = min(start + _MASK_CHUNK_CADENCES, good_idx.size)
        sub = np.asarray(flux_arr[good_idx[start:stop]][:, cand_r, cand_c], dtype=np.float64)
        if flux_scale != 1.0:
            sub = sub * flux_scale
        fin_sub = np.isfinite(sub)
        all_cand_finite[start:stop] = np.all(fin_sub, axis=1)
        no_cand_glitch[start:stop] = np.all(fin_sub & (sub >= min_thresh), axis=1)
    return all_cand_finite, no_cand_glitch


_CR_FAST_CADENCE_DAYS: float = 45.0 / 86400.0  # <= 45 s exposures lack on-board CR mitigation
_CR_SIGMA_PAIRS: int = 2048
_CR_CHUNK_ELEMENTS: int = 2_000_000  # ~16 MB of float64 per streamed block


def _contiguous_steps(
    idx: np.ndarray, *, dt_days: float | None, times: np.ndarray | None, n_cad: int
) -> np.ndarray:
    """``step_ok[k]`` is ``True`` when cadences ``idx[k]`` and ``idx[k + 1]`` are adjacent.

    Adjacent means ``0 < t[k + 1] - t[k] <= 2.5 * dt_days`` when ``times`` are
    known, else an index step of at most 2 (one dropped cadence).
    """
    if idx.size < 2:
        return np.zeros(0, dtype=bool)
    if times is not None and np.shape(times) == (n_cad,) and dt_days is not None and dt_days > 0.0:
        d_t = np.diff(np.asarray(times, dtype=np.float64)[idx])
        with np.errstate(invalid="ignore"):
            return (d_t > 0.0) & (d_t <= 2.5 * dt_days)
    return np.diff(idx) <= 2


def _gather(flux_arr: np.ndarray, cad: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """Gather ``flux_arr[cad][:, rr, cc]`` as ``float64`` without loading whole frames."""
    return np.asarray(flux_arr[cad[:, None], rr[None, :], cc[None, :]], dtype=np.float64)


def _lag1_white_sigma(
    flux_arr: np.ndarray,
    idx: np.ndarray,
    step_ok: np.ndarray,
    cand_r: np.ndarray,
    cand_c: np.ndarray,
    *,
    flux_scale: float,
) -> np.ndarray:
    """Per-pixel white noise ``MAD(x[t+1] - x[t]) / 0.95387`` from up to 2048 adjacent pairs.

    The median absolute deviation of lag-1 differences is immune to the rare
    cosmic rays we are hunting, and for Gaussian white noise
    ``MAD(diff) = sqrt(2) * Phi^-1(3/4) * sigma = 0.95387 * sigma``.
    """
    sigma = np.zeros(cand_r.size, dtype=np.float64)
    pair_pos = np.flatnonzero(step_ok)
    if pair_pos.size == 0:
        return sigma
    if pair_pos.size > _CR_SIGMA_PAIRS:
        pair_pos = pair_pos[np.linspace(0, pair_pos.size - 1, _CR_SIGMA_PAIRS).astype(np.int64)]
    pix_chunk = max(1, _CR_CHUNK_ELEMENTS // (2 * pair_pos.size))
    for p0 in range(0, cand_r.size, pix_chunk):
        rr, cc = cand_r[p0 : p0 + pix_chunk], cand_c[p0 : p0 + pix_chunk]
        diffs = (_gather(flux_arr, idx[pair_pos + 1], rr, cc) - _gather(flux_arr, idx[pair_pos], rr, cc))
        diffs *= flux_scale
        med = _safe_col_nanmedian(diffs)
        sigma[p0 : p0 + pix_chunk] = _safe_col_nanmedian(np.abs(diffs - med)) / _LAG1_GAUSS_MAD_SCALE
    return np.nan_to_num(sigma, nan=0.0)


def _impulse_hits(
    prev: np.ndarray, cur: np.ndarray, nxt: np.ndarray, sigma1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Flag cadences (rows) where a few pixels spike upward but the stamp does not.

    ``delta = cur - (prev + nxt) / 2`` is each pixel's upward impulse. A cosmic
    ray needs (a) at least one pixel above ``max(10 sigma, 120 e-/s, 25%`` of
    its neighbours``)`` and (b) fewer than 25% of pixels above ``4 sigma``. A
    flare or eclipse moves every pixel together, so it always fails (b).
    Also returns each row's summed impulse over the strong pixels (e-/s).
    """
    delta = cur - 0.5 * (prev + nxt)
    neigh = np.maximum(np.abs(prev), np.abs(nxt))
    with np.errstate(invalid="ignore"):
        strong = delta > np.maximum(np.maximum(10.0 * sigma1, 120.0), 0.25 * neigh)
        jumping = delta > 4.0 * sigma1
    n_fin = np.sum(np.isfinite(delta), axis=1)
    frac_jumping = np.sum(jumping, axis=1) / np.maximum(n_fin, 1)
    hit = np.any(strong, axis=1) & (frac_jumping < 0.25)
    impulse = np.where(hit, np.sum(np.where(strong, delta, 0.0), axis=1), 0.0)
    return hit, impulse


def _localized_cosmic_ray_cadences(
    flux_arr: np.ndarray,
    idx: np.ndarray,
    cand_r: np.ndarray,
    cand_c: np.ndarray,
    *,
    flux_scale: float,
    dt_days: float | None,
    times: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flag cadences in ``idx`` hit by a spatially localized cosmic ray.

    20-s *TESS* data has no on-board cosmic-ray mitigation and SPOC often leaves
    ``QUALITY = 0`` on hits of several hundred per cent in a halo pixel. Single
    hits are tested on contiguous triplets ``(t-1, t, t+1)``; hits split over
    two cadences use ``min(x[t], x[t+1])`` against ``(x[t-1] + x[t+2]) / 2``.
    The scan streams bounded blocks of candidate pixels only. Returns
    ``(flags, impulse, stamp_sum)``: the hit flags, each hit's summed impulse
    over its struck pixels, and each cadence's summed candidate-pixel flux.
    """
    n = idx.size
    flags = np.zeros(n, dtype=bool)
    impulse = np.zeros(n, dtype=np.float64)
    stamp_sum = np.full(n, np.nan, dtype=np.float64)
    if n < 4 or cand_r.size == 0:
        return flags, impulse, stamp_sum
    step_ok = _contiguous_steps(idx, dt_days=dt_days, times=times, n_cad=flux_arr.shape[0])
    sigma1 = _lag1_white_sigma(flux_arr, idx, step_ok, cand_r, cand_c, flux_scale=flux_scale)
    single = np.zeros(n, dtype=bool)
    single[1:-1] = step_ok[:-1] & step_ok[1:]
    split = np.zeros(n, dtype=bool)
    split[1:-2] = step_ok[:-2] & step_ok[1:-1] & step_ok[2:]
    chunk = int(np.clip(_CR_CHUNK_ELEMENTS // cand_r.size, 16, _MASK_CHUNK_CADENCES))
    for s0 in range(0, n, chunk):
        s1 = min(s0 + chunk, n)
        lo, hi = max(s0 - 1, 0), min(s1 + 2, n)
        blk = _gather(flux_arr, idx[lo:hi], cand_r, cand_c) * flux_scale
        stamp_sum[s0:s1] = np.nansum(blk[s0 - lo : s1 - lo], axis=1)
        t1 = np.arange(s0, s1)[single[s0:s1]] - lo
        if t1.size:
            hit1, imp1 = _impulse_hits(blk[t1 - 1], blk[t1], blk[t1 + 1], sigma1)
            flags[t1 + lo] |= hit1
            impulse[t1 + lo] = np.maximum(impulse[t1 + lo], imp1)
        t2 = np.arange(s0, s1)[split[s0:s1]] - lo
        if t2.size:
            pair_min = np.minimum(blk[t2], blk[t2 + 1])
            hit2, imp2 = _impulse_hits(blk[t2 - 1], pair_min, blk[t2 + 2], sigma1)
            pos2 = t2[hit2] + lo
            for p in (pos2, pos2 + 1):
                flags[p] = True
                impulse[p] = np.maximum(impulse[p], imp2[hit2])
    return flags, impulse, stamp_sum


_CR_DROP_IMPULSE_FRAC: float = 0.01  # whole-cadence drop only if the hit adds > 1% of the stamp sum
_CR_MAX_DROP_FRAC: float = 0.03  # never drop more than 3% of the scanned cadences


def _stamp_dominating_cosmic_rays(
    is_cr: np.ndarray, impulse: np.ndarray, stamp_sum: np.ndarray
) -> np.ndarray:
    """Subset of ``is_cr`` worth dropping whole: the strongest hits, capped at 3% of cadences.

    On a 2,600-pixel 20-s stamp a cosmic ray lands somewhere in most frames, so
    dropping every hit cadence would discard 20-60% of the data. Only hits whose
    summed impulse exceeds 1% of the median stamp sum are dropped here, keeping
    at most the top 3% by impulse; the smaller hits are repaired pixel by pixel
    in :func:`halophot.lightcurve.extract_halo_lightcurve`.
    """
    drop = np.zeros(is_cr.shape, dtype=bool)
    fin = np.isfinite(stamp_sum)
    ref = float(np.median(stamp_sum[fin])) if np.any(fin) else np.nan
    if not np.isfinite(ref) or ref <= 0.0:
        return drop
    cand = np.flatnonzero(is_cr & (impulse > _CR_DROP_IMPULSE_FRAC * ref))
    n_max = int(math.floor(_CR_MAX_DROP_FRAC * is_cr.size))
    if cand.size > n_max:
        cand = cand[np.argsort(-impulse[cand], kind="stable")[:n_max]]
    drop[cand] = True
    return drop


@dataclass(frozen=True)
class _PhysicalCuts:
    """Result of the halo-bearing floor and the flux-fraction contaminant cut."""

    beyond_halo: np.ndarray
    contaminated: np.ndarray | None
    profile: HaloProfile | None
    registration: CatalogueRegistration | None
    phi: np.ndarray | None
    median_image: np.ndarray
    centre: tuple[float, float]
    n_stars: int
    core_sigma_pix: float | None
    flux_scale: float
    rule: str = "tolerance"
    psi: np.ndarray | None = None
    target_halo: np.ndarray | None = None
    cut_dilution: np.ndarray | None = None
    cut_variability: np.ndarray | None = None
    dilution_limit: float | None = None
    variability_limit: float | None = None
    sigma_phot: float | None = None
    sigma_phot_source: str = ""
    star_classes: dict[str, int] | None = None
    n_fallback_stars: int = 0


def _background_subtracted_median(
    flux_arr: np.ndarray,
    good_idx: np.ndarray,
    *,
    bkg_arr: np.ndarray | None,
    bkgsub: bool,
    flux_scale: float,
    bkg_scale: float,
) -> np.ndarray:
    """Median background-subtracted e-/s image (subtracting ``flux_bkg`` if the cube is not already)."""
    image = _median_rate_image(flux_arr, cad_idx=good_idx, flux_scale=flux_scale)
    if not bkgsub and bkg_arr is not None:
        image = image - _median_rate_image(bkg_arr, cad_idx=good_idx, flux_scale=bkg_scale)
    return image


_SKY_MAX_CADENCES = 2048  # cadences sampled for the sky estimate
_SKY_QUIET_SIGMA = 3.0  # cadences within this many robust sigma of the median sky are "quiet"


def _sky_level(
    bkg_arr: np.ndarray | None, good_idx: np.ndarray, bkg_scale: float, configured: float | None
) -> tuple[float, int, str]:
    """Sky level (e-/s per pixel) as ``(value, n_quiet_cadences, source)``.

    From ``FLUX_BKG`` when present: the spatial median of each sampled cadence, then
    the median over the *quiet* cadences, those within 3 robust sigma of the median
    (scattered-light episodes, which raise the sky by tens of per cent, are left out).
    Otherwise the configured ``sky_level`` (``n_quiet_cadences`` is 0).
    """
    if bkg_arr is not None and good_idx.size:
        idx = good_idx[:: max(1, good_idx.size // _SKY_MAX_CADENCES)]
        series = np.full(idx.size, np.nan)
        for start in range(0, idx.size, 256):
            chunk = np.asarray(bkg_arr[idx[start : start + 256]], dtype=np.float64) * float(bkg_scale)
            finite = np.isfinite(chunk).reshape(chunk.shape[0], -1)
            flat = np.where(finite, chunk.reshape(chunk.shape[0], -1), np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                series[start : start + chunk.shape[0]] = np.nanmedian(flat, axis=1)
        series = series[np.isfinite(series)]
        if series.size:
            centre = float(np.median(series))
            spread = 1.4826 * float(np.median(np.abs(series - centre)))
            quiet = series[np.abs(series - centre) <= _SKY_QUIET_SIGMA * max(spread, 1e-6 * abs(centre))]
            if quiet.size and float(np.median(quiet)) > 0.0:
                return float(np.median(quiet)), int(quiet.size), "FLUX_BKG quiet-cadence median"
    if configured is not None and float(configured) > 0.0:
        return float(configured), 0, "sky_level argument"
    raise ValueError(
        "The halo-bearing floor needs the sky level: supply the FLUX_BKG column (positive "
        "median) or set sky_level (e-/s per pixel). Set halo_fraction=None to switch the "
        "floor off."
    )


def _physical_cuts(
    median_image: np.ndarray,
    sat_raw: np.ndarray,
    sat_mask: np.ndarray,
    usable: np.ndarray,
    *,
    sky: float,
    halo_fraction: float | None,
    stars: _ProjectedStars | None,
    zero_point: float,
    sat_rate: float,
    target_mag: float | None,
    wcs_position: tuple[float, float] | None,
    tolerance: float,
    register: bool,
    prf_sigma_pix: float | None,
    rule: str = "tolerance",
    dilution_limit: float = DEFAULT_DILUTION_LIMIT,
    sigma_phot: float | None = None,
    exposure_s: float = 120.0,
    variability_fallback: float = DEFAULT_VARIABILITY_CLASS,
) -> _PhysicalCuts:
    """Halo-bearing floor and contaminant cut, measured on the median image.

    1. Find the target (the saturated blob, else the WCS position) and fit
       ``h(r) = A r^-alpha + c0`` to the usable pixels. With ``halo_fraction``
       set, pixels beyond ``A r^-alpha = f_h * sky`` carry no target light.
    2. If catalogue ``stars`` are given: register them to the image, fit the
       Gaussian core width, predict each pixel's catalogue flux (core plus the
       target's own wing scaled by the flux ratio) and drop pixels whose
       predicted fraction of the observed flux exceeds ``tolerance``.
    3. Refit the profile without the contaminated pixels and repeat once more,
       so the wing used for the prediction is not itself raised by field stars.

    ``rule="tolerance"`` drops a pixel when the summed contaminant-to-halo ratio exceeds
    ``tolerance``. ``rule="per_star"`` keeps a pixel only if both
    ``phi_i = sum_j phi_ij <= dilution_limit`` and
    ``psi_i = sqrt(sum_j (phi_ij a_j)^2) <= sqrt(0.2) sigma_phot``, with
    ``phi_ij`` star ``j``'s predicted flux over the predicted target halo in pixel ``i``
    and ``a_j`` its assumed fractional variability (``stars.variability``). A per-pixel
    test is enough because the light curve's contamination from star ``j`` is
    ``sum_i w_i phi_ij H_i / sum_i w_i H_i``, a convex combination of the ``phi_ij`` over
    the eligible pixels (weights ``w_i H_i`` normalised): the dilution of that mixture is bounded by
    the largest ``phi_i``, and by Jensen's inequality (the square root of a sum of squares
    is convex) so is its added variability, whatever non-negative weights the optimiser
    picks.
    """
    shape = median_image.shape
    centre = locate_target(median_image, sat_raw, wcs_position)
    fit_fraction = 0.1 if halo_fraction is None else float(halo_fraction)
    use = usable & ~sat_mask & np.isfinite(median_image)

    def fit(mask: np.ndarray, image: np.ndarray = median_image) -> HaloProfile | None:
        try:
            return fit_halo_profile(image, centre, mask, sky=sky, fraction=fit_fraction)
        except ValueError as exc:
            warnings.warn(
                f"Halo profile fit failed ({exc}); the halo-bearing floor and the target wing "
                "in the contaminant prediction are not available.",
                UserWarning,
                stacklevel=3,
            )
            return None

    profile = fit(use)
    if profile is not None and not (
        ALPHA_BOUNDS[0] + 0.05 < profile.alpha < ALPHA_BOUNDS[1] - 0.05
    ):
        warnings.warn(
            f"The fitted halo exponent alpha = {profile.alpha:.2f} is at the edge of its allowed "
            f"range {ALPHA_BOUNDS}; the median image probably has a large-scale background "
            f"residual, so r_halo = {profile.r_halo:.1f} px is uncertain.",
            UserWarning,
            stacklevel=3,
        )
    registration = None
    phi = None
    psi = None
    target_halo = None
    cut_dilution = None
    cut_variability = None
    variability_limit = None
    sigma_used = None
    sigma_source = ""
    classes: dict[str, int] | None = None
    contaminated = None
    core_sigma = None
    flux_scale = 1.0
    n_stars = 0
    have_flux = (
        stars is not None
        and stars.mag is not None
        and target_mag is not None
        and np.isfinite(target_mag)
    )
    if stars is not None and not have_flux:
        warnings.warn(
            "The flux-fraction contaminant cut needs catalogue magnitudes and a target "
            "magnitude; no contaminant cut was applied.",
            UserWarning,
            stacklevel=3,
        )
    if have_flux:
        assert stars is not None and stars.mag is not None and target_mag is not None
        ok = np.isfinite(stars.col) & np.isfinite(stars.row) & np.isfinite(stars.mag)
        col, row = stars.col[ok], stars.row[ok]
        a_star = (
            np.full(col.size, float(variability_fallback))
            if stars.variability is None
            else np.asarray(stars.variability, dtype=float)[ok]
        )
        label = (
            np.full(col.size, "no_gaia_match", dtype=object)
            if stars.variability_label is None
            else np.asarray(stars.variability_label, dtype=object)[ok]
        )
        rate = 10.0 ** (-0.4 * (stars.mag[ok] - zero_point))
        target_rate = 10.0 ** (-0.4 * (float(target_mag) - zero_point))
        sigma0 = DEFAULT_CORE_SIGMA_PIX if prf_sigma_pix is None else float(prf_sigma_pix)
        blocked = sat_mask | ~np.isfinite(median_image)
        used = np.empty((0, 4))
        registration = CatalogueRegistration()
        if register:
            registration, used = register_catalogue(
                col, row, rate, median_image, blocked, sigma_pix=sigma0, sat_rate=sat_rate
            )
            if registration.from_wcs:
                warnings.warn(
                    "Fewer than three catalogue stars were usable to register the catalogue to "
                    "the image; keeping the WCS positions (they can be off by a pixel or more "
                    "on a long stamp).",
                    UserWarning,
                    stacklevel=3,
                )
        if prf_sigma_pix is None:
            core_sigma, flux_scale = fit_core_width(median_image, used, sigma0=sigma0)
        else:
            core_sigma = sigma0
        col, row = registration.apply(col, row, shape)
        # A catalogue star on top of the target is the target (or an unresolvable blend).
        keep = np.hypot(row - centre[0], col - centre[1]) > _BLEND_RADIUS_PIX
        col, row, rate, a_star, label = col[keep], row[keep], rate[keep], a_star[keep], label[keep]
        n_stars = int(col.size)
        wing = profile or HaloProfile(0.0, 2.0, 0.0, centre[0], centre[1], sky, fit_fraction, 0)
        per_star = rule == "per_star"
        if per_star:
            if sigma_phot is not None:
                sigma_used, sigma_source = float(sigma_phot), "argument"
            else:
                in_halo = use if halo_fraction is None or profile is None else use & (profile.radius(shape) <= profile.r_halo)
                try:
                    sigma_used = estimate_sigma_phot(median_image, in_halo, exposure_s)
                    sigma_source = "estimated: 1/sqrt(t * summed flux of the usable halo pixels)"
                except ValueError:  # no positive flux: nothing can be eligible whatever the limit
                    sigma_used, sigma_source = math.inf, "none: no positive flux among the usable pixels"
            variability_limit = math.sqrt(_VARIABILITY_POWER_FRACTION) * sigma_used
        for step in range(3):
            flux_sum, var_sq = predict_contaminant_terms(
                col,
                row,
                rate,
                shape=shape,
                profile=wing,
                target_rate=target_rate,
                sigma_pix=core_sigma,
                flux_scale=flux_scale,
                variability=a_star if per_star else None,
            )
            predicted = flux_sum
            halo = median_image if profile is None else wing.wing(profile.radius(shape))
            target_halo = halo
            if per_star:
                phi, psi = per_star_ratios(flux_sum, var_sq, halo, median_image)
                cut_dilution = phi > dilution_limit
                cut_variability = psi > variability_limit
                contaminated = cut_dilution | cut_variability
            else:
                phi = contaminant_fraction(predicted, median_image, None if profile is None else halo)
                contaminated = phi > tolerance  # NaN (no data) compares False; inf (no target light) True
            if step == 2 or profile is None:
                break
            # Refit on the image with the predicted star light removed, over every pixel that
            # is not dominated by a star: dropping all pixels above the limit would leave
            # too few per radius bin and let c0 and alpha trade off.
            refit = fit(use & ~(phi > _PROFILE_REFIT_PHI), median_image - predicted)
            if refit is None:
                break
            profile, wing = refit, refit
        if per_star:
            classes = {name: int(np.sum(label == name)) for name in dict.fromkeys(label.tolist())}

    beyond_halo = np.zeros(shape, dtype=bool)
    if halo_fraction is not None and profile is not None:
        beyond_halo = profile.radius(shape) > profile.r_halo
    return _PhysicalCuts(
        beyond_halo=beyond_halo,
        contaminated=contaminated,
        profile=profile,
        registration=registration,
        phi=phi,
        median_image=median_image,
        centre=centre,
        n_stars=n_stars,
        core_sigma_pix=core_sigma,
        flux_scale=flux_scale,
        rule=rule,
        psi=psi,
        target_halo=target_halo,
        cut_dilution=cut_dilution,
        cut_variability=cut_variability,
        dilution_limit=float(dilution_limit) if rule == "per_star" and contaminated is not None else None,
        variability_limit=variability_limit,
        sigma_phot=sigma_used,
        sigma_phot_source=sigma_source,
        star_classes=classes,
        n_fallback_stars=0 if classes is None else int(classes.get("no_gaia_match", 0)),
    )


def _per_star_report(
    physical: _PhysicalCuts | None,
    removed_counts: dict[str, int],
    source_excl: np.ndarray,
    base_mask: np.ndarray,
    fin_counts: np.ndarray,
    sat_mask: np.ndarray,
    qual_excl: np.ndarray,
    halo_excl: np.ndarray,
    band_edges: tuple[float, ...],
    shape: tuple[int, int],
    floor_: tuple[float, float] | None,
) -> dict[str, object]:
    """Contaminant-rule fields of the :class:`EligibilityReport`."""
    if physical is None or physical.contaminated is None:
        return {}
    out: dict[str, object] = {
        "contaminant_rule": physical.rule,
        "target_halo": physical.target_halo,
    }
    if physical.rule != "per_star":
        return out
    # The pixels the ``contaminated`` criterion removed: those that reached it and failed it.
    reached = base_mask & (fin_counts > 0) & ~sat_mask & ~qual_excl & ~halo_excl
    cut_d = physical.cut_dilution if physical.cut_dilution is not None else np.zeros(shape, bool)
    cut_v = physical.cut_variability if physical.cut_variability is not None else np.zeros(shape, bool)
    removed_pix = reached & source_excl
    band_counts: tuple[int, ...] = ()
    if band_edges:
        radius = np.hypot(
            np.arange(shape[0])[:, None] - physical.centre[0], np.arange(shape[1])[None, :] - physical.centre[1]
        )
        bounds = [0.0, *band_edges, np.inf]
        band_counts = tuple(
            int(np.sum(removed_pix & (radius >= lo) & (radius < hi)))
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
        )
    out.update(
        dilution_limit=physical.dilution_limit,
        variability_limit=physical.variability_limit,
        sigma_phot=physical.sigma_phot,
        sigma_phot_source=physical.sigma_phot_source,
        removed_by={
            "dilution": int(np.sum(removed_pix & cut_d & ~cut_v)),
            "variability": int(np.sum(removed_pix & cut_v & ~cut_d)),
            "both": int(np.sum(removed_pix & cut_d & cut_v)),
        },
        contaminated_band_counts=band_counts,
        star_classes=dict(physical.star_classes or {}),
        n_fallback_stars=physical.n_fallback_stars,
        min_dilution=None if floor_ is None else floor_[0],
        min_variability=None if floor_ is None else floor_[1],
        contaminant_psi=physical.psi,
    )
    return out


def build_halo_masks(
    flux: np.ndarray,
    *,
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
    remove_contaminants: bool = False,
    catalog_table: Table | str | os.PathLike[str] | None = None,
    catalog: str = "TIC",
    offline: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    strict_hpc: bool = False,
    target_exclusion_arcsec: float | None = None,
    mag_limit: float | None = None,
    star_radius_pix: float | None = None,
    thresh: float = -1.0,
    auto_sat_level: float | None = None,
    mission: str | None = None,
    bleed_dilation: tuple[int, int] = (3, 3),
    minflux: float | None = None,
    min_snr: float = 0.0,
    dt_days: float | None = None,
    exclude_quality: PixelQuality = DEFAULT_EXCLUDE_QUALITY,
    halo_fraction: float | None = 0.1,
    sky_level: float | None = None,
    contaminant_rule: str = "per_star",
    contaminant_tolerance: float = DEFAULT_CONTAMINANT_TOLERANCE,
    dilution_limit: float = DEFAULT_DILUTION_LIMIT,
    sigma_phot: float | None = None,
    variability_floor: float = DEFAULT_VARIABILITY_FLOOR,
    variability_class: float = DEFAULT_VARIABILITY_CLASS,
    gaia_table: Table | str | os.PathLike[str] | None = None,
    gaia_mag_limit: float | None = DEFAULT_GAIA_MAG_LIMIT,
    oscillation_band_uhz: tuple[float, float] | None = None,
    register_catalogue: bool = True,
    prf_sigma_pix: float | None = None,
    exclude_zero_mean_sky: bool = True,
    flux_scale: float = 1.0,
    flux_err_scale: float = 1.0,
    flux_bkg_scale: float = 1.0,
    times: np.ndarray | None = None,
    mask_cosmic_rays: bool = True,
    crmiten: bool | None = None,
    config: MaskConfig | None = None,
) -> HaloMaskResult:
    """Build active spatial and cadence masks without copying 3D cubes to ``float64``.

    ``times`` (length ``N_cad``, days) sharpens data-gap detection for glare
    shoulders and cadence contiguity for the cosmic-ray scan. When
    ``mask_cosmic_rays`` is set, fast cadences (``dt_days <= 45 s``) or cubes
    flagged ``crmiten=False`` (no on-board cosmic-ray mitigation) are scanned
    for single-pixel cosmic-ray impulses. Only stamp-dominating hits (summed
    impulse above 1% of the median stamp sum) drop their cadences, capped at
    the strongest 3% of scanned cadences; smaller hits are left for the
    per-pixel repair in :func:`~halophot.lightcurve.extract_halo_lightcurve`.

    Pixel eligibility is physical (see :class:`MaskConfig` and
    :mod:`halophot.eligibility`): with ``halo_fraction`` set a pixel must lie
    inside the radius where the target's fitted halo exceeds that fraction of
    the sky, and with a catalogue (``remove_contaminants`` or ``catalog_table``)
    a pixel must pass the contaminant rule (``contaminant_rule``, default the per-star
    dilution and variability limits of :class:`MaskConfig`; ``sigma_phot`` is the photon-limited
    fractional noise per cadence of the light curve, estimated from the image when not
    given; ``gaia_table`` supplies star classes and, down to ``gaia_mag_limit``, stars the
    catalogue lacks). ``minflux=None`` switches the fixed
    flux floor off. The result's ``eligibility`` field reports what each
    criterion removed.
    """
    if config is not None:
        mask_cosmic_rays = config.mask_cosmic_rays
        thresh = config.thresh
        auto_sat_level = config.auto_sat_level
        bleed_dilation = config.bleed_dilation
        minflux = config.minflux
        min_snr = config.min_snr
        exclude_quality = config.exclude_quality
        halo_fraction = config.halo_fraction
        sky_level = config.sky_level
        contaminant_rule = config.contaminant_rule
        contaminant_tolerance = config.contaminant_tolerance
        dilution_limit = config.dilution_limit
        sigma_phot = config.sigma_phot
        variability_floor = config.variability_floor
        variability_class = config.variability_class
        gaia_table = config.gaia_table
        gaia_mag_limit = config.gaia_mag_limit
        oscillation_band_uhz = config.oscillation_band_uhz
        register_catalogue = config.register_catalogue
        prf_sigma_pix = config.prf_sigma_pix
        exclude_zero_mean_sky = config.exclude_zero_mean_sky
        remove_contaminants = config.remove_contaminants
        catalog_table = config.catalog_table
        catalog = config.catalog
        offline = config.offline
        cache_dir = config.cache_dir
        strict_hpc = config.strict_hpc
        target_mag = config.target_mag if target_mag is None else target_mag
        target_exclusion_arcsec = config.target_exclusion_arcsec
        mag_limit = config.mag_limit
        star_radius_pix = config.star_radius_pix

    if contaminant_rule == "flux_fraction":  # the name this rule had before "per_star" existed
        contaminant_rule = "tolerance"
    if contaminant_rule not in _CONTAMINANT_RULES:
        raise ValueError(
            f"contaminant_rule must be one of {_CONTAMINANT_RULES}, got {contaminant_rule!r}."
        )
    if not 0.0 < float(dilution_limit):
        raise ValueError(f"dilution_limit must be positive, got {dilution_limit!r}.")

    flux_arr = np.asarray(flux)
    if flux_arr.ndim != 3:
        raise ValueError(f"flux must be 3D (N_cad, ny, nx), got shape {flux_arr.shape}.")
    n_cad, ny, nx = flux_arr.shape
    if n_cad < 2:
        raise ValueError(f"At least 2 cadences are required, got N_cad={n_cad}.")
    # ``minflux`` is also the level below which a cadence counts as a negative glitch. Switching the
    # fixed floor off must not switch glitch rejection off, so the glitch level keeps its old value.
    apply_minflux_floor = minflux is not None
    minflux = _GLITCH_FLUX_E_PER_S if minflux is None else float(minflux)

    cad_mask = (
        np.ones(n_cad, dtype=bool)
        if cadence_quality_mask is None
        else np.asarray(cadence_quality_mask, dtype=bool).copy()
    )
    if cad_mask.shape != (n_cad,):
        raise ValueError(f"cadence_quality_mask shape {cad_mask.shape} does not match ({n_cad},).")
    # Bookkeeping only: which step dropped each cadence (see ``HaloMaskResult``).
    dropped_pointing = np.zeros(n_cad, dtype=bool)
    dropped_glare = np.zeros(n_cad, dtype=bool)
    dropped_glitch = np.zeros(n_cad, dtype=bool)
    dropped_cosmic = np.zeros(n_cad, dtype=bool)

    if pos_corr1 is not None and pos_corr2 is not None and np.any(cad_mask):
        pc1 = np.asarray(pos_corr1, dtype=np.float64)
        pc2 = np.asarray(pos_corr2, dtype=np.float64)
        if pc1.shape == (n_cad,) and pc2.shape == (n_cad,):
            fin_pc = np.isfinite(pc1[cad_mask]) & np.isfinite(pc2[cad_mask])
            if np.sum(fin_pc) >= 0.8 * np.sum(cad_mask):
                xc = float(np.nanmedian(pc1[cad_mask]))
                yc = float(np.nanmedian(pc2[cad_mask]))
                good_pos = fin_pc & (np.hypot(pc1[cad_mask] - xc, pc2[cad_mask] - yc) < 5.0)
                dropped_pointing[np.flatnonzero(cad_mask)[~good_pos]] = True
                cad_mask[np.flatnonzero(cad_mask)[~good_pos]] = False

    if not np.any(cad_mask):
        raise ValueError("No valid cadences survived quality and pointing filtering.")

    base_mask = (
        np.ones((ny, nx), dtype=bool)
        if aperture_mask is None
        else np.asarray(aperture_mask, dtype=bool).copy()
    )
    if base_mask.shape != (ny, nx):
        raise ValueError(
            f"aperture_mask shape {base_mask.shape} does not match spatial shape {(ny, nx)}."
        )

    pq: np.ndarray | None = None
    if pixel_quality is not None:
        pq = np.asarray(pixel_quality, dtype=np.uint16)
        if pq.shape != (ny, nx):
            raise ValueError(
                f"pixel_quality shape {pq.shape} does not match spatial shape {(ny, nx)}."
            )
        qual_excl = (pq & np.uint16(exclude_quality)) != 0
    else:
        qual_excl = np.zeros((ny, nx), dtype=bool)

    good_idx = np.flatnonzero(cad_mask)
    fin_counts, _, max_img, low_counts, sum_img, _ = _chunked_flux_stats(
        flux_arr, good_idx, flux_scale=flux_scale, minflux=minflux
    )
    any_finite_pix = fin_counts > 0
    if not np.any(any_finite_pix & base_mask):
        raise ValueError("No finite pixels exist inside aperture_mask on valid cadences.")

    bkg_arr: np.ndarray | None = None
    if flux_bkg is not None:
        bkg_arr = np.asarray(flux_bkg)
        if bkg_arr.shape != (n_cad, ny, nx):
            raise ValueError(f"flux_bkg shape {bkg_arr.shape} does not match {(n_cad, ny, nx)}.")

    use_catalogue = remove_contaminants or catalog_table is not None
    legacy_rule = contaminant_rule == "local_contrast" or mag_limit is not None
    stars: _ProjectedStars | None = None
    resolved_tmag: float | None = None
    source_excl = np.zeros((ny, nx), dtype=bool)
    if use_catalogue:
        if wcs is None or not wcs.has_celestial:
            raise ValueError(
                "Contaminant star masking requested, but no valid celestial WCS was provided."
            )
        resolved_tmag = (
            target_mag
            if target_mag is not None
            else _estimate_target_mag(flux=flux_arr, mission=mission, flux_scale=flux_scale)
        )
        if legacy_rule:
            source_excl = mask_background_stars(
                wcs,
                (ny, nx),
                catalog_table=catalog_table,
                offline=offline,
                cache_dir=cache_dir,
                strict_hpc=strict_hpc,
                target_coord=target_coord,
                target_mag=resolved_tmag,
                target_exclusion_arcsec=target_exclusion_arcsec,
                mag_limit=mag_limit,
                radius_pix=star_radius_pix,
                obs_time=obs_time,
                catalog=catalog,
                local_flux_2d=_median_rate_image(
                    flux_arr,
                    cad_idx=good_idx,
                    bkg_arr=bkg_arr,
                    bkgsub=bkgsub,
                    flux_scale=flux_scale,
                    bkg_scale=flux_bkg_scale,
                ),
                mission=mission,
            )
        else:
            # The flux-fraction rule needs the saturation mask, so it runs below.
            stars = _catalogue_stars(
                wcs,
                (ny, nx),
                catalog_table=catalog_table,
                offline=offline,
                cache_dir=cache_dir,
                strict_hpc=strict_hpc,
                target_coord=target_coord,
                target_mag=resolved_tmag,
                target_exclusion_arcsec=target_exclusion_arcsec,
                mag_limit=None,
                radius_pix=star_radius_pix,
                obs_time=obs_time,
                catalog=catalog,
            )
            if stars is not None and contaminant_rule == "per_star":
                stars = _with_gaia(
                    stars,
                    wcs,
                    gaia_table=gaia_table,
                    gaia_mag_limit=gaia_mag_limit,
                    obs_time=obs_time,
                    target_coord=target_coord,
                    oscillation_band_uhz=oscillation_band_uhz,
                    floor=float(variability_floor),
                    value=float(variability_class),
                )

    structure_2d = np.ones(bleed_dilation, dtype=bool)
    sat_raw = np.zeros((ny, nx), dtype=bool)
    if thresh is not None and thresh >= 0.0:
        if thresh < 1.0:
            maxflux = float(np.max(max_img[any_finite_pix]))
            sat_raw[any_finite_pix] = max_img[any_finite_pix] > float(thresh) * maxflux
            sat_mask = ndimage.binary_dilation(sat_raw, structure=structure_2d)
        else:
            sat_mask = sat_raw
    else:
        if auto_sat_level is not None:
            resolved_sat = float(auto_sat_level)
        else:
            resolved_sat = (
                KEPLER_SAT_RATE_E_PER_S
                if str(mission or "").upper() in ("KEPLER", "K2")
                else TESS_SAT_RATE_E_PER_S
            )
        apply_auto_sat = resolved_sat > 0.0

        if apply_auto_sat:
            is_glare = _detect_glare_cadences(
                flux_arr,
                good_idx,
                base_mask & any_finite_pix,
                fin_counts=fin_counts,
                sum_img=sum_img,
                bkg_arr=bkg_arr,
                bkgsub=bkgsub,
                pq=pq,
                qual_excl=qual_excl,
                flux_scale=flux_scale,
                bkg_scale=flux_bkg_scale,
                resolved_sat=resolved_sat,
                times=times,
            )
            min_valid_cad_pre = min(60, (good_idx.size - 1) // 2)
            if np.any(is_glare) and int(np.sum(~is_glare)) >= max(2, min_valid_cad_pre):
                dropped_glare[good_idx[is_glare]] = True
                cad_mask[good_idx[is_glare]] = False
                good_idx = np.flatnonzero(cad_mask)
                fin_counts, _, max_img, low_counts, sum_img, _ = _chunked_flux_stats(
                    flux_arr, good_idx, flux_scale=flux_scale, minflux=minflux
                )
                any_finite_pix = fin_counts > 0
                if not np.any(any_finite_pix & base_mask):
                    raise ValueError(
                        "No finite pixels exist inside aperture_mask on glare-cleaned cadences."
                    )

            p99_img = _strip_percentile_unsub(
                flux_arr,
                good_idx,
                bkg_arr=bkg_arr,
                bkgsub=bkgsub,
                flux_scale=flux_scale,
                bkg_scale=flux_bkg_scale,
                percentile=99.0,
            )
            sat_raw = np.isfinite(p99_img) & (p99_img >= resolved_sat)
            sat_mask = ndimage.binary_dilation(sat_raw, structure=structure_2d)
        else:
            sat_mask = np.zeros((ny, nx), dtype=bool)

    physical: _PhysicalCuts | None = None
    sky_source, sky_cadences = "", 0
    halo_excl = np.zeros((ny, nx), dtype=bool)
    if halo_fraction is not None or stars is not None:
        if halo_fraction is not None and not (0.0 < float(halo_fraction) < 1.0):
            raise ValueError(f"halo_fraction must be in (0, 1) or None, got {halo_fraction!r}.")
        pix_scale = _stamp_geometry(wcs)[0] if wcs is not None and wcs.has_celestial else 21.0
        kepler_like = _is_kepler_like(mission, pix_scale)
        wcs_position = None
        if wcs is not None and wcs.has_celestial and target_coord is not None:
            tgt = (
                target_coord.icrs
                if isinstance(target_coord, SkyCoord)
                else SkyCoord(ra=float(target_coord[0]) * u.deg, dec=float(target_coord[1]) * u.deg)
            )
            tc, tr = wcs.celestial.world_to_pixel(tgt)
            wcs_position = (float(tr), float(tc))
        usable = (
            base_mask
            & any_finite_pix
            & ((pq & np.uint16(PixelQuality.SAT_BLEED | PixelQuality.SMEAR_UNRESOLVED)) == 0
               if pq is not None
               else True)
        )
        sky_value, sky_cadences, sky_source = _sky_level(bkg_arr, good_idx, flux_bkg_scale, sky_level)
        physical = _physical_cuts(
            _background_subtracted_median(
                flux_arr,
                good_idx,
                bkg_arr=bkg_arr,
                bkgsub=bkgsub,
                flux_scale=flux_scale,
                bkg_scale=flux_bkg_scale,
            ),
            sat_raw,
            sat_mask,
            usable,
            sky=sky_value,
            halo_fraction=halo_fraction,
            stars=stars,
            zero_point=_KEPLER_ZP_MAG if kepler_like else _TESS_ZP_MAG,
            sat_rate=KEPLER_SAT_RATE_E_PER_S if kepler_like else TESS_SAT_RATE_E_PER_S,
            target_mag=resolved_tmag,
            wcs_position=wcs_position,
            tolerance=float(contaminant_tolerance),
            register=register_catalogue,
            prf_sigma_pix=prf_sigma_pix,
            rule=contaminant_rule,
            dilution_limit=float(dilution_limit),
            sigma_phot=sigma_phot,
            exposure_s=120.0 if dt_days is None else float(dt_days) * 86400.0,
            variability_fallback=max(float(variability_class), float(variability_floor)),
        )
        halo_excl = physical.beyond_halo
        if physical.contaminated is not None:
            source_excl = physical.contaminated

    minflux_excl = any_finite_pix & (
        (low_counts > (fin_counts // 100)) if bkgsub else (low_counts > 0)
    )
    if not apply_minflux_floor:
        minflux_excl = np.zeros_like(minflux_excl)

    min_valid_cad = min(60, (good_idx.size - 1) // 2)
    min_pix_fin = max(min_valid_cad + 1, int(np.ceil(0.85 * good_idx.size)))
    spatial_ok = base_mask & ~source_excl & ~halo_excl & ~sat_mask & ~minflux_excl
    fin_floor = min_pix_fin  # fewest finite cadences a pixel needs (relaxed below if nothing passes)
    cand_pix = spatial_ok & (fin_counts >= min_pix_fin) & ~qual_excl

    can_relax_bkg = pq is not None and bool(exclude_quality & PixelQuality.BKG_USED)
    qual_no_bkg = (
        ((pq & np.uint16(int(exclude_quality) & ~int(PixelQuality.BKG_USED))) != 0)
        if can_relax_bkg and pq is not None
        else qual_excl
    )

    if not np.any(cand_pix) and can_relax_bkg:
        cand_no_bkg = spatial_ok & (fin_counts >= min_pix_fin) & ~qual_no_bkg
        if np.any(cand_no_bkg):
            bkg_note = (
                " Note that bkgsub=True background subtraction was fitted over these active pixels."
                if bkgsub
                else ""
            )
            warnings.warn(
                "PixelQuality.BKG_USED consumed all remaining unsaturated pixels; "
                f"relaxing BKG_USED exclusion so halo extraction can proceed.{bkg_note}",
                UserWarning,
                stacklevel=2,
            )
            qual_excl = qual_no_bkg
            cand_pix = cand_no_bkg

    if not np.any(cand_pix):
        cand_sparse = spatial_ok & (fin_counts > min_valid_cad) & ~qual_excl
        if np.any(cand_sparse):
            warnings.warn(
                "No candidate halo pixels were finite on >= 85% of valid cadences; "
                f"falling back to fin_counts > {min_valid_cad}.",
                UserWarning,
                stacklevel=2,
            )
            cand_pix = cand_sparse
            fin_floor = min_valid_cad + 1
        elif can_relax_bkg:
            cand_sparse_nobkg = spatial_ok & (fin_counts > min_valid_cad) & ~qual_no_bkg
            if np.any(cand_sparse_nobkg):
                bkg_note = (
                    " Note that bkgsub=True background subtraction was fitted over these active pixels."
                    if bkgsub
                    else ""
                )
                warnings.warn(
                    "PixelQuality.BKG_USED and the 85% finite-cadence filter consumed all "
                    "remaining unsaturated pixels; relaxing both so halo extraction can "
                    f"proceed.{bkg_note}",
                    UserWarning,
                    stacklevel=2,
                )
                qual_excl = qual_no_bkg
                cand_pix = cand_sparse_nobkg
                fin_floor = min_valid_cad + 1

    sky_excl = np.zeros((ny, nx), dtype=bool)
    if bkgsub and exclude_zero_mean_sky and np.any(cand_pix):
        sky_dt_sec = (
            max(float(dt_days) * 86400.0, 1.0)
            if (dt_days is not None and np.isfinite(dt_days) and float(dt_days) > 0.0)
            else (1800.0 if str(mission or "").upper() in ("KEPLER", "K2") else 120.0)
        )
        raw_sky_excl = cand_pix & _zero_mean_sky_mask(
            flux_arr, good_idx, cand_pix, flux_scale=flux_scale, exp_sec=sky_dt_sec
        )
        if np.any(raw_sky_excl) and int(np.sum(cand_pix & ~raw_sky_excl)) >= 2:
            sky_excl = raw_sky_excl
            cand_pix = cand_pix & ~sky_excl

    def _waterfall(glitchy: np.ndarray, snr_cut: np.ndarray) -> dict[str, int]:
        """Pixels removed by each criterion, counted once under the first that removes them."""
        removed = {
            "outside_aperture": ~base_mask,
            "no_data": fin_counts == 0,  # never downlinked / NaN in every cadence
            "saturated": sat_mask,
            "quality_flags": qual_excl,
            "beyond_halo": halo_excl,
            "contaminated": source_excl,
            "below_minflux": minflux_excl,
            "too_few_cadences": fin_counts < fin_floor,
            "zero_mean_sky": sky_excl,
            "glitchy": glitchy,
            "low_snr": snr_cut,
        }
        remaining = np.ones((ny, nx), dtype=bool)
        counts: dict[str, int] = {}
        for name in REMOVED_CRITERIA:
            counts[name] = int(np.sum(remaining & removed[name]))
            remaining &= ~removed[name]
        return counts

    def _contaminant_floor() -> tuple[float, float] | None:
        """Smallest ``(phi, psi)`` over the pixels that passed every criterion before the contaminant cut."""
        if physical is None or physical.rule != "per_star" or physical.phi is None or physical.psi is None:
            return None
        reach = base_mask & (fin_counts > 0) & ~sat_mask & ~qual_excl & ~halo_excl
        reach &= np.isfinite(physical.phi) & np.isfinite(physical.psi)
        if not np.any(reach):
            return None
        return float(np.min(physical.phi[reach])), float(np.min(physical.psi[reach]))

    def _none_survived(stage: str, counts: dict[str, int]) -> ValueError:
        detail = ", ".join(f"{k}={v}" for k, v in counts.items() if v)
        message = (
            f"No valid halo pixels survived {stage}. Pixels removed per criterion, in order: "
            f"{detail or 'none'}."
        )
        floor_ = _contaminant_floor()
        if floor_ is not None and physical is not None and counts.get("contaminated", 0) > 0:
            dil_cut = int(np.sum(physical.cut_dilution & ~halo_excl)) if physical.cut_dilution is not None else 0
            var_cut = int(np.sum(physical.cut_variability & ~halo_excl)) if physical.cut_variability is not None else 0
            over_dil = floor_[0] > (physical.dilution_limit or np.inf)
            over_var = floor_[1] > (physical.variability_limit or np.inf)
            binding = (
                "both limits bind"
                if over_dil and over_var
                else "the dilution limit binds"
                if over_dil
                else "the variability limit binds"
                if over_var
                else "no single pixel passes both limits at once"
            )
            message += (
                f" The per-star contaminant cut removed them: {binding}. The smallest summed "
                f"contaminant-to-halo ratio on any pixel that reached it is {floor_[0]:.3g} "
                f"(dilution limit {physical.dilution_limit:.3g}) and the smallest variability-weighted "
                f"ratio {floor_[1]:.3g} (limit {physical.variability_limit:.3g}); "
                f"{dil_cut} pixels exceed the first and {var_cut} the second. The catalogue is too "
                "crowded for this target at these limits; the limits are not loosened automatically."
            )
        return ValueError(message)

    no_pixels = np.zeros((ny, nx), dtype=bool)
    if not np.any(cand_pix):
        raise _none_survived("spatial quality and saturation masking", _waterfall(no_pixels, no_pixels))

    cand_r, cand_c = np.where(cand_pix)
    cand_before_prune = cand_pix.copy()
    min_thresh = float(minflux)
    all_cand_finite, no_cand_glitch = _scan_candidate_cadences(
        flux_arr, good_idx, cand_r, cand_c, flux_scale=flux_scale, min_thresh=min_thresh
    )
    n_all_fin = int(np.sum(all_cand_finite))
    if n_all_fin > 0 and int(np.sum(all_cand_finite & ~no_cand_glitch)) > 0.10 * n_all_fin:
        pruned_pix = _prune_disjoint_glitch_pixels(
            flux_arr, good_idx, cand_pix, flux_scale=flux_scale, min_thresh=min_thresh
        )
        if np.any(pruned_pix) and not np.array_equal(pruned_pix, cand_pix):
            cand_pix = pruned_pix
            cand_r, cand_c = np.where(cand_pix)
            all_cand_finite, no_cand_glitch = _scan_candidate_cadences(
                flux_arr, good_idx, cand_r, cand_c, flux_scale=flux_scale, min_thresh=min_thresh
            )

    if not np.any(all_cand_finite):
        raise ValueError("No cadences with all-finite candidate halo pixels survived.")
    keep_cad = (
        no_cand_glitch
        if int(np.sum(no_cand_glitch)) >= max(2, min_valid_cad)
        else all_cand_finite
    )
    dropped_glitch[good_idx[~keep_cad]] = True
    cad_mask[good_idx[~keep_cad]] = False

    fast_cadence = dt_days is not None and 0.0 < float(dt_days) <= _CR_FAST_CADENCE_DAYS
    if mask_cosmic_rays and cand_r.size >= 5 and (fast_cadence or crmiten is False):
        scan_idx = good_idx[keep_cad]
        is_cr, impulse, stamp_sum = _localized_cosmic_ray_cadences(
            flux_arr,
            scan_idx,
            cand_r,
            cand_c,
            flux_scale=flux_scale,
            dt_days=float(dt_days) if dt_days is not None else None,
            times=times,
        )
        drop_cr = _stamp_dominating_cosmic_rays(is_cr, impulse, stamp_sum)
        if np.any(drop_cr) and int(np.sum(~drop_cr)) >= max(2, min_valid_cad):
            dropped_cosmic[scan_idx[drop_cr]] = True
            cad_mask[scan_idx[drop_cr]] = False

    snr_excl = np.zeros((ny, nx), dtype=bool)
    if float(min_snr) > 0.0:
        final_idx = np.flatnonzero(cad_mask)
        sum_p = np.zeros(cand_r.size, dtype=np.float64)
        for start in range(0, final_idx.size, _MASK_CHUNK_CADENCES):
            sub = np.asarray(flux_arr[final_idx[start : start + _MASK_CHUNK_CADENCES]][:, cand_r, cand_c], dtype=np.float64)
            if flux_scale != 1.0:
                sub = sub * flux_scale
            sum_p += np.sum(sub, axis=0)
        mean_cand = sum_p / float(final_idx.size)

        eff_dt_days = float(dt_days) if (dt_days is not None and float(dt_days) > 0.0) else (1.0 / 48.0)
        dt_sec = max(eff_dt_days * 86400.0, 1.0)
        # Normalize per-cadence SNR to 2-min (120 s) equivalent exposure time so 20 s, 2 min,
        # and 30 min cadences select identical apertures: SNR_2min = SNR_cad * sqrt(120 / dt_sec).
        cadence_to_2min = math.sqrt(120.0 / dt_sec)

        if flux_err is not None:
            err_arr = np.asarray(flux_err)
            if err_arr.shape != (n_cad, ny, nx):
                raise ValueError(f"flux_err shape {err_arr.shape} does not match {(n_cad, ny, nx)}.")
            err_sub = np.asarray(err_arr[final_idx][:, cand_r, cand_c], dtype=np.float64)
            if flux_err_scale != 1.0:
                err_sub = err_sub * flux_err_scale
            for k in range(cand_r.size):
                pos_e = err_sub[:, k]
                pos_e = pos_e[np.isfinite(pos_e) & (pos_e > 0.0)]
                if pos_e.size > 0:
                    snr_2min = (mean_cand[k] / float(np.median(pos_e))) * cadence_to_2min
                    if snr_2min < float(min_snr):
                        snr_excl[cand_r[k], cand_c[k]] = True
        else:
            bg_shot = np.zeros(cand_r.size, dtype=np.float64)
            if bkg_arr is not None and bkgsub:
                bkg_sub = np.asarray(bkg_arr[final_idx][:, cand_r, cand_c], dtype=np.float64)
                if flux_bkg_scale != 1.0:
                    bkg_sub = bkg_sub * flux_bkg_scale
                for k in range(cand_r.size):
                    fin_b = bkg_sub[:, k]
                    fin_b = fin_b[np.isfinite(fin_b)]
                    if fin_b.size > 0:
                        bg_shot[k] = max(float(np.median(fin_b)), 0.0)
            shot_err_2min = np.sqrt((np.maximum(mean_cand, 0.0) + bg_shot) / 120.0)
            snr_2min = np.where(shot_err_2min > 0.0, mean_cand / shot_err_2min, 0.0)
            snr_excl[cand_r, cand_c] = snr_2min < float(min_snr)

    final_pix = cand_pix & ~snr_excl
    removed_counts = _waterfall(cand_before_prune & ~cand_pix, snr_excl)
    if not np.any(final_pix):
        raise _none_survived("spatial masking and min_snr filtering", removed_counts)

    strap = (
        (pq & np.uint16(PixelQuality.STRAP_COL)) != 0 if pq is not None else np.zeros((ny, nx), bool)
    )
    profile = None if physical is None else physical.profile
    band_edges: tuple[float, ...] = ()
    band_counts: tuple[int, ...] = ()
    if physical is not None:
        radius = np.hypot(
            np.arange(ny)[:, None] - physical.centre[0], np.arange(nx)[None, :] - physical.centre[1]
        )
        band_edges, band_counts = radius_band_counts(
            radius, final_pix, None if profile is None or halo_fraction is None else profile.r_halo
        )
    report = EligibilityReport(
        removed=removed_counts,
        n_eligible=int(final_pix.sum()),
        n_eligible_strap=int(np.sum(final_pix & strap)),
        profile=profile,
        registration=None if physical is None else physical.registration,
        contaminant_tolerance=(
            float(contaminant_tolerance)
            if physical is not None and physical.contaminated is not None and physical.rule == "tolerance"
            else None
        ),
        n_catalogue_stars=0 if physical is None else physical.n_stars,
        core_sigma_pix=None if physical is None else physical.core_sigma_pix,
        flux_scale=1.0 if physical is None else physical.flux_scale,
        band_edges_pix=band_edges,
        band_counts=band_counts,
        contaminant_fraction=None if physical is None else physical.phi,
        median_image=None if physical is None else physical.median_image,
        strap_mask=strap,
        sky_source=sky_source,
        sky_cadences=sky_cadences,
        **_per_star_report(physical, removed_counts, source_excl, base_mask, fin_counts, sat_mask,
                           qual_excl, halo_excl, band_edges, (ny, nx), _contaminant_floor()),
    )

    return HaloMaskResult(
        pixel_mask=final_pix,
        cadence_mask=cad_mask,
        saturated_mask=sat_mask,
        quality_excluded_mask=qual_excl,
        snr_excluded_mask=snr_excl,
        source_excluded_mask=source_excl,
        _sky_excluded_mask=sky_excl,
        eligibility=report,
        pointing_cadence_mask=dropped_pointing,
        glare_cadence_mask=dropped_glare,
        glitch_cadence_mask=dropped_glitch,
        cosmic_ray_cadence_mask=dropped_cosmic,
    )
