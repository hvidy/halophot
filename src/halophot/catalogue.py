"""Field stars from a catalogue: load, move to the epoch of observation, project onto the stamp.

:func:`find_stars` returns the :class:`Stars` of the field with the target itself taken out.
Two rules use them:

* the default, in :mod:`halophot.contaminants`, predicts how much light each star puts in
  each pixel;
* the older ``local_contrast`` rule, here, blanks a disc around each star
  (:func:`mask_background_stars`, :func:`remove_stars`).
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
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
from scipy.special import erfinv

from ._contract import PixelQuality, read_bkgsub_state, resolve_cache_dir
from .config import MaskConfig
from .observation import Cube, detector_for, median_image, typical_step
from .tpf import (
    column_unit,
    estimate_target_mag,
    integration_seconds,
    is_integrated_unit,
    median_time,
    tpf_attribute,
    tpf_wcs,
)
from .variability import GAIA_EPOCH, assign_variability, gaia_to_tmag, read_gaia_sources

_OPTICAL_CORE_SIGMA_ARCSEC = 2.0
#: Width of a Gaussian that puts 50% of its light in one pixel.
_DETECTOR_PRF_SIGMA_PIX = float(0.5 / (math.sqrt(2.0) * erfinv(math.sqrt(0.5))))
_ZODIACAL_SKY_MAG_PER_ARCSEC2 = 22.0


@dataclass(frozen=True)
class Stars:
    """Catalogue stars on the stamp, one array element per star."""

    col: np.ndarray  # pixels
    row: np.ndarray
    ra: np.ndarray  # degrees, at the epoch of observation
    dec: np.ndarray
    mag: np.ndarray | None
    #: Pixels between a star and the target if they may be blended, else infinity.
    blend_distance: np.ndarray
    variability: np.ndarray | None = None  # assumed fractional variability
    label: np.ndarray | None = None  # class behind that number

    def select(self, which: np.ndarray) -> Stars:
        """The stars picked by a boolean or index array."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return Stars(**{k: None if v is None else v[which] for k, v in values.items()})

    def join(self, other: Stars) -> Stars:
        """These stars followed by ``other``. A field that neither table has stays ``None``."""
        joined = {}
        for name in (f.name for f in fields(self)):
            mine, theirs = getattr(self, name), getattr(other, name)
            if (mine is None) != (theirs is None):
                raise ValueError(f"Only one of the two star tables has {name!r}.")
            joined[name] = None if mine is None else np.concatenate([mine, theirs])
        return Stars(**joined)


# -------------------------------------------------------------------- scales and positions


def pixel_scale_arcsec(wcs: WCS | None) -> float:
    """Pixel size in arcsec; 21 (*TESS*) without a celestial WCS."""
    if wcs is None or not wcs.has_celestial:
        return 21.0
    scales = np.asarray(proj_plane_pixel_scales(wcs.celestial), dtype=np.float64)
    scales = scales[np.isfinite(scales) & (scales > 0.0)]
    return float(np.sqrt(np.prod(scales[:2])) * 3600.0) if scales.size else 21.0


def _psf_sigma_pix(pixel_scale: float) -> float:
    return math.hypot(_OPTICAL_CORE_SIGMA_ARCSEC / pixel_scale, _DETECTOR_PRF_SIGMA_PIX)


def _sky_mag_limit(pixel_scale: float) -> float:
    """Magnitude of a star as bright as the zodiacal sky in one pixel."""
    # The star puts half (0.50) of its light in one pixel. The sky there covers pixel_scale^2.
    return _ZODIACAL_SKY_MAG_PER_ARCSEC2 - 2.5 * math.log10(max(pixel_scale**2, 1e-6) / 0.50)


def _target_radius_arcsec(pixel_scale: float) -> float:
    """A catalogue star closer than this to the target position may be the target."""
    return max(1.5 * pixel_scale, 6.0)


def sky_position(coord: SkyCoord | tuple[float, float] | None) -> SkyCoord | None:
    """``coord`` (a ``SkyCoord`` or ``(ra, dec)`` in degrees) in ICRS; ``None`` if unknown."""
    if coord is None:
        return None
    if isinstance(coord, SkyCoord):
        position = coord.icrs
    else:
        position = SkyCoord(ra=float(coord[0]) * u.deg, dec=float(coord[1]) * u.deg, frame="icrs")
    known = np.all(np.isfinite([position.ra.deg, position.dec.deg]))
    return position if known else None


def _coerce_obs_time(obs_time: Time | str | float | None, wcs: WCS) -> Time | None:
    """One time of observation, from ``obs_time`` or, without it, from the WCS header.

    A ``Time`` array gives its median. A plain number is a Julian year (1900-2200), a Julian
    date (above 2.4e6) or else a modified Julian date.
    """
    if isinstance(obs_time, Time):
        jd = np.atleast_1d(np.asarray(np.ma.filled(obs_time.tdb.jd, np.nan), dtype=np.float64))
        jd = jd[np.isfinite(jd)]
        if jd.size == 0:
            raise ValueError("obs_time Time array contains no finite timestamps.")
        return Time(float(np.median(jd)), format="jd", scale="tdb")
    if isinstance(obs_time, int | float | np.floating):
        value = float(obs_time)
        if not math.isfinite(value):
            return None
        kind = "jyear" if 1900.0 <= value <= 2200.0 else "jd" if value > 2.4e6 else "mjd"
        return Time(value, format=kind, scale="tdb")
    if isinstance(obs_time, str) and obs_time.strip():
        return Time(obs_time, scale="utc")

    mjd = float(getattr(wcs.wcs, "mjdobs", np.nan))
    if math.isfinite(mjd) and mjd > 0.0:
        return Time(mjd, format="mjd", scale="tdb")
    date = getattr(wcs.wcs, "dateobs", "")
    if isinstance(date, str) and date.strip():
        with contextlib.suppress(ValueError):
            return Time(date.strip(), scale="utc")
    return None


# --------------------------------------------------------------------- loading a catalogue


def _load_catalog_table(source: Table | str | os.PathLike[str]) -> Table:
    if isinstance(source, Table):
        return source
    path = Path(source)
    formats = {
        ".parquet": "parquet",
        ".pq": "parquet",
        ".fits": "fits",
        ".fit": "fits",
        ".fts": "fits",
        ".ecsv": "ascii.ecsv",
    }
    kind = formats.get(path.suffix.lower())
    try:
        return Table.read(path, format=kind) if kind else Table.read(path)
    except ImportError as exc:
        if kind != "parquet":
            raise
        raise ImportError(
            "Reading Parquet star catalogues requires 'pyarrow'. "
            "Install it with `pip install pyarrow` or supply a FITS/ECSV catalogue."
        ) from exc


#: Name and magnitude column of the MAST catalogues that accept a magnitude cut.
_MAST_MAGNITUDE = {"tic": ("TIC", "Tmag"), "gaia": ("Gaia", "phot_g_mean_mag")}


def _run_catalog_query(
    catalogs: Any, center: SkyCoord, radius_deg: float, *, catalog: str, max_mag: float | None
) -> Table:
    """Cone search on MAST, asking the server to leave out stars fainter than ``max_mag``.

    A cone around a long bleed stamp holds millions of faint stars. If the server refuses the
    magnitude cut, the whole cone is fetched.
    """
    named = _MAST_MAGNITUDE.get(catalog.strip().lower())
    query = getattr(catalogs, "query_criteria", None)
    if named and callable(query) and max_mag is not None and math.isfinite(max_mag):
        name, mag_column = named
        with contextlib.suppress(Exception):
            return query(
                coordinates=center,
                radius=radius_deg * u.deg,
                catalog=name,
                **{mag_column: [-5.0, float(max_mag)]},
            )
    return catalogs.query_region(center, radius=radius_deg * u.deg, catalog=catalog)


@contextlib.contextmanager
def _cache_in(client: Any, cache_dir: Path) -> Iterator[None]:
    """Make an ``astroquery`` client cache in ``cache_dir``, then restore its own setting."""
    name = "_cache_location" if hasattr(client, "_cache_location") else "cache_location"
    unset = object()
    previous = getattr(client, name, unset)
    client.cache_location = str(cache_dir)
    try:
        yield
    finally:
        if previous is unset:
            with contextlib.suppress(AttributeError):
                del client.cache_location
        else:
            setattr(client, name, previous)


def _query_mast(wcs: WCS, shape: tuple[int, int], config: MaskConfig, max_mag: float) -> Table:
    """Download the stars in a cone that covers the stamp."""
    if config.offline:
        raise RuntimeError(
            "Live catalogue queries are disabled when offline=True; "
            "pass a pre-cached Astropy Table via catalog_table."
        )
    cache_dir = resolve_cache_dir(config.cache_dir, strict_hpc=config.strict_hpc, create=True)
    ny, nx = shape
    centre = wcs.celestial.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0)
    corners = wcs.celestial.pixel_to_world(
        np.array([-0.5, nx - 0.5, -0.5, nx - 0.5]), np.array([-0.5, -0.5, ny - 0.5, ny - 0.5])
    )
    # Out to the farthest corner, with a margin of 15% and two pixels.
    radius_deg = float(np.max(centre.separation(corners).deg)) * 1.15
    radius_deg += 2.0 * pixel_scale_arcsec(wcs) / 3600.0
    try:
        from astroquery.mast import Catalogs
    except ImportError as exc:
        raise ImportError(
            "Live MAST star-catalogue queries require 'astroquery'. "
            "Install it with `pip install astroquery` or pass a pre-cached `catalog_table`."
        ) from exc
    with _cache_in(Catalogs, cache_dir):
        return _run_catalog_query(
            Catalogs, centre, radius_deg, catalog=config.catalog, max_mag=max_mag
        )


# ------------------------------------------------------------- columns, and proper motion

_MAG_COLUMNS = ("tmag", "phot_g_mean_mag", "kepmag", "mag", "vmag", "gmag")
#: How much fainter than ``target_mag`` the target may be in a catalogue's own band.
_MAG_TOLERANCE = {"vmag": 6.5, "phot_g_mean_mag": 4.5, "gmag": 4.5}


def _find_column(table: Table, names: tuple[str, ...]) -> str | None:
    """The first of ``names`` (lower case) that ``table`` has, in the table's own spelling."""
    present = {c.lower(): c for c in table.colnames}
    return next((present[name] for name in names if name in present), None)


def _is_gaia(table: Table, catalog: str) -> bool:
    """Whether positions in ``table`` are Gaia's (epoch 2016) rather than the TIC's (2000)."""
    columns = {c.lower() for c in table.colnames}
    if "gaia" in catalog.lower():
        return True
    if columns & {"tic", "ticid", "posflag"}:
        return False
    if {"id", "tmag"} <= columns and "source_id" not in columns:
        return False
    return bool(
        columns & {"source_id", "phot_g_mean_mag", "gmag", "dr3_source_id", "dr2_source_id"}
    )


def _magnitudes(table: Table) -> tuple[np.ndarray | None, float]:
    """Best available magnitude of each star, and the tolerance for recognising the target."""
    present = {c.lower(): c for c in table.colnames}
    names = [name for name in _MAG_COLUMNS if name in present]
    if not names:
        return None, 0.0
    mag = np.full(len(table), np.nan)
    for name in names:
        values = np.asarray(table[present[name]], dtype=np.float64)
        mag = np.where(np.isfinite(mag) | ~np.isfinite(values), mag, values)
    return mag, _MAG_TOLERANCE.get(names[0], 3.0)


def _propagate_catalogue_coords(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    table: Table,
    *,
    catalog: str,
    obs_time: Time | None,
    ra_col: str | None = None,
    dec_col: str | None = None,
) -> tuple[SkyCoord, SkyCoord, SkyCoord]:
    """Positions as listed, at J2000, and at ``obs_time``, using the proper motions if present."""
    listed = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    pm_ra_col = _find_column(table, ("pmra", "pm_ra"))
    pm_dec_col = _find_column(table, ("pmdec", "pm_dec", "pmde"))
    if pm_ra_col is None or pm_dec_col is None:
        return listed, listed, listed
    pm_ra = np.asarray(table[pm_ra_col], dtype=np.float64)
    pm_dec = np.asarray(table[pm_dec_col], dtype=np.float64)
    has_pm = np.isfinite(pm_ra) & np.isfinite(pm_dec)
    if not np.any(has_pm):
        return listed, listed, listed

    ra_name, dec_name = (ra_col or "").lower(), (dec_col or "").lower()
    if ra_name == "raj2000" or dec_name == "dej2000":
        default_epoch = 2000.0
    elif ra_name == "ra_icrs" or dec_name in ("de_icrs", "dec_icrs") or _is_gaia(table, catalog):
        default_epoch = GAIA_EPOCH
    else:
        default_epoch = 2000.0
    epoch = np.full(len(table), default_epoch)
    epoch_col = _find_column(table, ("ref_epoch", "epoch"))
    if epoch_col is not None:
        given = np.asarray(table[epoch_col], dtype=np.float64)
        epoch = np.where(np.isfinite(given) & (given > 1900.0), given, epoch)

    moving = SkyCoord(
        ra=ra_deg * u.deg,
        dec=dec_deg * u.deg,
        pm_ra_cosdec=np.where(has_pm, pm_ra, 0.0) * (u.mas / u.yr),
        pm_dec=np.where(has_pm, pm_dec, 0.0) * (u.mas / u.yr),
        obstime=Time(epoch, format="jyear", scale="tdb"),
        frame="icrs",
    )

    def at(time: Time) -> SkyCoord:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ErfaWarning)
            moved = moving.apply_space_motion(new_obstime=time)
        return SkyCoord(ra=moved.ra, dec=moved.dec, frame="icrs")

    j2000 = at(Time(2000.0, format="jyear", scale="tdb"))
    return listed, j2000, listed if obs_time is None else at(obs_time)


# ------------------------------------------------------------------- the stars of a field


def _split_off_target(
    positions: tuple[SkyCoord, SkyCoord, SkyCoord],
    mag: np.ndarray | None,
    target: SkyCoord | None,
    target_mag: float | None,
    mag_tolerance: float,
    exclusion_arcsec: float | None,
    default_arcsec: float,
) -> tuple[np.ndarray, SkyCoord | None]:
    """Return which stars are *not* the target, and where the target is.

    With an explicit ``exclusion_arcsec`` every star inside it goes. Otherwise the target is
    the brightest star within ``default_arcsec``, unless that one is much too faint, and only
    its own duplicate entries go with it: a companion stays in the list.
    """
    observed = positions[-1]
    everything = np.ones(len(observed), dtype=bool)
    if target is None:
        return everything, None
    radius = default_arcsec if exclusion_arcsec is None else float(exclusion_arcsec)
    separation = np.min([p.separation(target).arcsec for p in positions], axis=0)
    near = (separation <= radius) & (radius > 0.0)
    if exclusion_arcsec is not None:
        return ~near, None
    if mag is None:
        return ~near, target
    if not np.any(near):
        return everything, target
    candidates = np.flatnonzero(near)
    brightest = candidates[int(np.argmin(mag[candidates]))]
    if target_mag is not None and mag[brightest] > target_mag + mag_tolerance:
        return everything, target
    entry = observed[brightest]
    same_star = (observed.separation(entry).arcsec <= 2.0) & (mag <= mag[brightest] + 0.5)
    return ~same_star, entry


def _to_pixels(wcs: WCS, coords: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
    col, row = wcs.celestial.world_to_pixel(coords)
    return np.atleast_1d(np.asarray(col, float)), np.atleast_1d(np.asarray(row, float))


def _project(
    wcs: WCS, coords: SkyCoord, mag: np.ndarray | None, target: SkyCoord | None = None
) -> Stars:
    """Put stars on the pixel grid and note which are close enough to blend with ``target``."""
    col, row = _to_pixels(wcs, coords)
    blend_distance = np.full(col.shape, np.inf)
    if target is not None:
        scale = pixel_scale_arcsec(wcs)
        blend_arcsec = max(1.5 * scale, 2.0 * _psf_sigma_pix(scale) * scale)
        close = np.atleast_1d(coords.separation(target).arcsec < blend_arcsec)
        target_col, target_row = wcs.celestial.world_to_pixel(target)
        distance = np.hypot(col - float(target_col), row - float(target_row))
        blend_distance = np.where(close, distance, np.inf)
    ra, dec = np.atleast_1d(coords.icrs.ra.deg), np.atleast_1d(coords.icrs.dec.deg)
    return Stars(col, row, ra, dec, mag, blend_distance)


def find_stars(
    wcs: WCS | None,
    shape: tuple[int, int],
    config: MaskConfig,
    *,
    target: SkyCoord | None,
    target_mag: float | None,
    obs_time: Time | str | float | None,
) -> Stars | None:
    """Load the catalogue and project it onto the stamp, without the target.

    Stars fainter than ``config.mag_limit`` (or, without one, than the zodiacal sky in one
    pixel) are left out. Returns ``None`` when no star remains.
    """
    if shape[0] < 1 or shape[1] < 1:
        raise ValueError(f"Invalid stamp shape {shape}; expected positive (ny, nx).")
    if wcs is None or not wcs.has_celestial:
        raise ValueError("A valid celestial astropy.wcs.WCS is required to project star masks.")
    scale = pixel_scale_arcsec(wcs)
    faint_limit = _sky_mag_limit(scale) if config.mag_limit is None else float(config.mag_limit)
    epoch = _coerce_obs_time(obs_time, wcs)
    if config.catalog_table is None:
        table = _query_mast(wcs, shape, config, faint_limit)
    else:
        table = _load_catalog_table(config.catalog_table)
    if len(table) == 0:
        return None

    ra_names = ("ra", "raj2000", "ra_deg", "ra_icrs")
    dec_names = ("dec", "dej2000", "dec_deg", "dec_icrs", "de_icrs")
    if _is_gaia(table, config.catalog):  # VizieR's Gaia tables list J2000 as well as ICRS
        ra_names = ("ra_icrs", "ra", "ra_deg", "raj2000")
        dec_names = ("de_icrs", "dec_icrs", "dec", "dec_deg", "dej2000")
    ra_col, dec_col = _find_column(table, ra_names), _find_column(table, dec_names)
    if ra_col is None or dec_col is None:
        raise ValueError(
            f"Catalogue table with columns {table.colnames} lacks recognizable RA/Dec columns."
        )
    ra = np.asarray(table[ra_col], dtype=np.float64)
    dec = np.asarray(table[dec_col], dtype=np.float64)
    mag, mag_tolerance = _magnitudes(table)
    valid = np.isfinite(ra) & np.isfinite(dec)
    if mag is not None:
        valid &= np.isfinite(mag)
        mag = mag[valid]
    if not np.any(valid):
        return None

    positions = _propagate_catalogue_coords(
        ra[valid],
        dec[valid],
        table[valid],
        catalog=config.catalog,
        obs_time=epoch,
        ra_col=ra_col,
        dec_col=dec_col,
    )
    if target_mag is not None and not math.isfinite(float(target_mag)):
        target_mag = None
    keep, target_entry = _split_off_target(
        positions,
        mag,
        target,
        target_mag,
        mag_tolerance,
        config.target_exclusion_arcsec,
        _target_radius_arcsec(scale),
    )
    if not np.any(keep):
        return None
    if config.star_radius_pix is not None and config.star_radius_pix <= 0.0:
        raise ValueError(f"radius_pix must be > 0, got {config.star_radius_pix!r}.")
    if mag is not None:
        keep &= mag <= faint_limit
        if not np.any(keep):
            return None
        mag = mag[keep]
    return _project(wcs, positions[-1][keep], mag, target_entry)


def add_gaia(
    stars: Stars,
    wcs: WCS,
    config: MaskConfig,
    *,
    target: SkyCoord | None,
    obs_time: Time | str | float | None,
) -> Stars:
    """Give every star an assumed variability, and add the Gaia stars the catalogue lacks.

    Stars take the variability of their Gaia class (:func:`~halophot.variability.classify_gaia`);
    those without a match, and all of them without a ``gaia_table``, take
    ``variability_class``. Gaia sources brighter than ``gaia_mag_limit`` that match no
    catalogue star are appended if they fall inside the area the catalogue covers.
    """
    floor, value = float(config.variability_floor), float(config.variability_class)
    gaia = None
    if config.gaia_table is not None:
        epoch = _coerce_obs_time(obs_time, wcs)
        gaia = read_gaia_sources(
            config.gaia_table,
            epoch_jyear=None if epoch is None else float(epoch.jyear),
            band_uhz=config.oscillation_band_uhz,
            floor=floor,
            value=value,
        )
    variability, label = assign_variability(stars.ra, stars.dec, gaia, fallback=max(value, floor))
    stars = replace(stars, variability=variability, label=label)
    if gaia is None or config.gaia_mag_limit is None or stars.mag is None:
        return stars
    on_grid = np.isfinite(stars.col) & np.isfinite(stars.row)
    if not np.any(on_grid):
        return stars

    new = np.flatnonzero(
        np.isfinite(gaia.ra) & np.isfinite(gaia.dec) & (gaia.g_mag < float(config.gaia_mag_limit))
    )
    if new.size == 0:
        return stars
    coords = SkyCoord(ra=gaia.ra[new] * u.deg, dec=gaia.dec[new] * u.deg)
    known = SkyCoord(ra=stars.ra * u.deg, dec=stars.dec * u.deg)
    unknown = coords.match_to_catalog_sky(known)[1].arcsec > 2.0
    if target is not None:
        limit = _target_radius_arcsec(pixel_scale_arcsec(wcs))
        unknown &= coords.separation(target).arcsec > limit
    if not np.any(unknown):
        return stars
    new = new[unknown]
    added = replace(
        _project(wcs, coords[unknown], gaia_to_tmag(gaia.g_mag[new], gaia.bp_rp[new])),
        ra=gaia.ra[new],
        dec=gaia.dec[new],
        variability=gaia.variability[new],
        label=gaia.label[new],
    )
    col, row = stars.col[on_grid], stars.row[on_grid]
    inside = (added.col >= np.min(col)) & (added.col <= np.max(col))
    inside &= (added.row >= np.min(row)) & (added.row <= np.max(row))
    return stars.join(added.select(inside))


# ------------------------------------------------------------ the older rule: blank a disc

_LOCAL_CONTRAST_MAG = 5.0  # mask stars brighter than 1e-2 of the local wing flux
_CROWDING_MAX_MASKED = 0.70
_CROWDING_STEP_MAG = 0.5
_CROWDING_BRIGHTEST_LIMIT = 11.0


def _draw_discs(
    stars: Stars,
    faint_limit: float | np.ndarray,
    shape: tuple[int, int],
    sigma_pix: float,
    radius_pix: float | None,
) -> np.ndarray:
    """Mask a disc around every star brighter than ``faint_limit`` (one value, or one per star).

    The disc ends where the star has faded to the peak of a star at the limit,
    ``r^2 = 2 sigma^2 ln(10) / 2.5 (faint_limit - mag) + 0.5``, unless ``radius_pix`` is
    given. A star whose disc would reach the target is a blend of it, and is left alone.
    """
    ny, nx = shape
    drawn = np.isfinite(stars.col) & np.isfinite(stars.row)
    radius = np.full(stars.col.shape, max(2.0 * sigma_pix, 1.0))
    if stars.mag is not None:
        drawn &= stars.mag <= faint_limit
        excess = np.maximum(faint_limit - stars.mag, 0.0)
        radius = np.sqrt(2.0 * (sigma_pix**2) * (math.log(10.0) / 2.5) * excess + 0.5)
    if radius_pix is not None:
        radius = np.full(stars.col.shape, float(radius_pix))
    drawn &= ~(stars.blend_distance <= radius)

    mask = np.zeros(shape, dtype=bool)
    for col, row, r in zip(stars.col[drawn], stars.row[drawn], radius[drawn], strict=True):
        r0, r1 = max(math.floor(row - r), 0), min(math.ceil(row + r), ny - 1)
        c0, c1 = max(math.floor(col - r), 0), min(math.ceil(col + r), nx - 1)
        if r0 <= r1 and c0 <= c1:
            yy, xx = np.ogrid[r0 : r1 + 1, c0 : c1 + 1]
            mask[r0 : r1 + 1, c0 : c1 + 1] |= (xx - col) ** 2 + (yy - row) ** 2 <= r**2
    return mask


def _local_contrast_limits(
    col: np.ndarray, row: np.ndarray, local_flux: np.ndarray, *, zp: float
) -> np.ndarray:
    """Faint limit of each star: 5 mag fainter than the light already in its pixel.

    ``local_flux`` (e-/s per pixel) is median-filtered first, so that a star cannot hide
    itself behind its own peak.
    """
    smooth = _nan_median_5x5(np.asarray(local_flux, dtype=np.float64))
    ny, nx = smooth.shape
    c = np.clip(np.rint(np.nan_to_num(col)), 0, nx - 1).astype(np.int64)
    r = np.clip(np.rint(np.nan_to_num(row)), 0, ny - 1).astype(np.int64)
    return zp - 2.5 * np.log10(np.maximum(smooth[r, c], 1.0)) + _LOCAL_CONTRAST_MAG


def _nan_median_5x5(image: np.ndarray) -> np.ndarray:
    """5x5 median of the positive part of ``image``, ignoring NaN; 0 where all are NaN."""
    clean = np.where(np.isfinite(image), np.maximum(image, 0.0), np.nan)
    padded = np.pad(clean, 2, mode="edge")
    out = np.zeros(clean.shape)
    for r in range(clean.shape[0]):
        windows = np.lib.stride_tricks.sliding_window_view(padded[r : r + 5], (5, 5))
        windows = windows.reshape(clean.shape[1], 25)
        known = np.any(np.isfinite(windows), axis=1)
        if np.any(known):
            out[r, known] = np.nanmedian(windows[known], axis=1)
    return out


def background_star_mask(
    wcs: WCS | None,
    shape: tuple[int, int],
    config: MaskConfig,
    *,
    target: SkyCoord | None,
    target_mag: float | None,
    obs_time: Time | str | float | None,
    local_flux: np.ndarray | None,
    mission: str | None,
) -> np.ndarray:
    """:func:`mask_background_stars` with its options in ``config``."""
    stars = find_stars(wcs, shape, config, target=target, target_mag=target_mag, obs_time=obs_time)
    if stars is None:
        return np.zeros(shape, dtype=bool)
    scale = pixel_scale_arcsec(wcs)

    def discs(faint_limit: float | np.ndarray) -> np.ndarray:
        return _draw_discs(stars, faint_limit, shape, _psf_sigma_pix(scale), config.star_radius_pix)

    if config.mag_limit is not None:
        return discs(float(config.mag_limit))
    detector = detector_for(mission, scale)
    limit = _sky_mag_limit(scale)
    local_limit: float | np.ndarray = np.inf
    counted = np.ones(shape, dtype=bool)
    if local_flux is not None:
        local_flux = np.asarray(local_flux, dtype=np.float64)
        local_limit = _local_contrast_limits(
            stars.col, stars.row, local_flux, zp=detector.zero_point
        )
        finite = np.isfinite(local_flux)
        for choice in (finite & (local_flux < detector.saturation_rate), finite):
            if np.any(choice):
                counted = choice
                break
    mask = discs(np.minimum(local_limit, limit))
    if stars.mag is None or (local_flux is None and shape[0] * shape[1] < 100):
        return mask
    # In a crowded field the discs can cover the whole stamp: leave out the faintest stars,
    # half a magnitude at a time, until 30% of the unsaturated pixels are free.
    brightest, step = min(_CROWDING_BRIGHTEST_LIMIT, limit), 0
    reduced = limit
    while float(np.mean(mask[counted])) > _CROWDING_MAX_MASKED and reduced > brightest:
        step += 1
        reduced = max(limit - _CROWDING_STEP_MAG * step, brightest)
        mask = discs(np.minimum(local_limit, reduced))
    return mask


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

    With an explicit ``mag_limit`` every catalogue star brighter than it is masked. Otherwise
    stars are masked down to the brightness of the zodiacal sky in one pixel (about 14.6 mag
    for *TESS*, 18.2 for *Kepler*/*K2*), and when ``local_flux_2d`` (the median image in e-/s)
    is given, only if they are also within 5 mag of the light already in their pixel. So the
    wing of a bright target hides faint stars near its core, while faint eclipsing binaries
    far down a bleed stamp are still masked. At least 30% of the unsaturated pixels are kept.

    ``mission`` selects the zero point and saturation rate (from the pixel size when ``None``).
    """
    shape = (int(shape[0]), int(shape[1]))
    if local_flux_2d is not None and np.shape(local_flux_2d) != shape:
        raise ValueError(
            f"local_flux_2d shape {np.shape(local_flux_2d)} does not match stamp shape {shape}."
        )
    config = MaskConfig(
        catalog_table=catalog_table,
        catalog=catalog,
        offline=offline,
        cache_dir=cache_dir,
        strict_hpc=strict_hpc,
        target_exclusion_arcsec=target_exclusion_arcsec,
        mag_limit=mag_limit,
        star_radius_pix=radius_pix,
    )
    return background_star_mask(
        wcs,
        shape,
        config,
        target=sky_position(target_coord),
        target_mag=target_mag,
        obs_time=obs_time,
        local_flux=local_flux_2d,
        mission=mission,
    )


def _tpf_rates(tpf: Any) -> tuple[Cube, Cube | None]:
    """The flux of a target pixel file, and the background to add back to it, in e-/s."""
    scale = 1.0
    if is_integrated_unit(column_unit(tpf, "FLUX", getattr(tpf.flux, "unit", None))):
        time = getattr(tpf, "time", None)
        times = np.zeros(0) if time is None else np.asarray(time.value, dtype=np.float64)
        scale = 1.0 / integration_seconds(tpf, typical_step(times[np.isfinite(times)]))
    flux = Cube(np.asarray(getattr(tpf.flux, "value", tpf.flux)), scale)

    background = tpf_attribute(tpf, "flux_bkg")
    if background is None or not read_bkgsub_state(tpf, warn_legacy_mundey=False):
        return flux, None
    unit = column_unit(tpf, "FLUX_BKG", getattr(background, "unit", None))
    values = np.asarray(getattr(background, "value", background))
    return flux, Cube(values, scale if is_integrated_unit(unit) else 1.0)


def _blank_pixels(tpf: Any, mask: np.ndarray) -> Any:
    """A copy of ``tpf`` with the masked pixels set to NaN and flagged ``SOURCE_MASK``."""
    hdus = []
    for i, hdu in enumerate(tpf.hdu):
        if i == 1 and isinstance(hdu, fits.BinTableHDU):
            hdu = fits.BinTableHDU(hdu.data.copy(), hdu.header.copy(), name=hdu.name)
        else:
            hdu = hdu.copy()
        hdus.append(hdu)
    hdus = fits.HDUList(hdus)
    flux = np.array(hdus[1].data["FLUX"], copy=True)
    flux[:, mask] = np.nan
    hdus[1].data["FLUX"][:] = flux
    if "PIXEL_QUALITY" not in hdus:
        hdus.append(fits.ImageHDU(np.zeros(mask.shape, dtype=np.uint16), name="PIXEL_QUALITY"))
    quality = np.asarray(hdus["PIXEL_QUALITY"].data, dtype=np.uint16).copy()
    quality[mask] |= np.uint16(PixelQuality.SOURCE_MASK)
    hdus["PIXEL_QUALITY"].data = quality
    masked = copy.copy(tpf)
    masked.hdu = hdus
    return masked


def remove_stars(
    tpf: Any,
    *,
    wcs: WCS | None = None,
    target_coord: SkyCoord | tuple[float, float] | None = None,
    target_mag: float | None = None,
    obs_time: Time | str | float | None = None,
    mission: str | None = None,
    **catalogue_options: Any,
) -> Any:
    """Mask background contaminant stars on a ``TargetPixelFile`` or 3D flux array via WCS.

    The other options (``catalog_table``, ``catalog``, ``offline``, ``cache_dir``,
    ``strict_hpc``, ``target_exclusion_arcsec``, ``mag_limit``, ``radius_pix``) are those of
    :func:`mask_background_stars`. Returns a copy; the input is not changed.
    """
    is_tpf = hasattr(tpf, "hdu") and hasattr(tpf, "flux")
    if is_tpf:
        wcs = wcs if wcs is not None else tpf_wcs(tpf)
        if wcs is None or not wcs.has_celestial:
            raise ValueError("TargetPixelFile has no valid celestial WCS for remove_stars.")
        ra, dec = tpf_attribute(tpf, "ra"), tpf_attribute(tpf, "dec")
        if target_coord is None and ra is not None and dec is not None:
            target_coord = (float(ra), float(dec))
        obs_time = obs_time if obs_time is not None else median_time(tpf)
        mission = mission if mission is not None else tpf_attribute(tpf, "mission")
        flux, sky = _tpf_rates(tpf)
    else:
        array = np.asarray(tpf)
        if array.ndim != 3:
            raise TypeError(
                "remove_stars expects a lightkurve.TargetPixelFile or 3D (N_cad, ny, nx) array; "
                f"got {type(tpf).__name__} with ndim={array.ndim}."
            )
        if wcs is None:
            raise ValueError(
                "remove_stars on a raw 3D flux array requires a celestial astropy.wcs.WCS via wcs=..."
            )
        flux, sky = Cube(array), None

    if target_mag is None:
        target_mag = estimate_target_mag(
            tpf=tpf if is_tpf else None,
            flux=flux.data,
            detector=detector_for(mission, pixel_scale_arcsec(wcs)),
            flux_scale=flux.scale,
        )
    mask = mask_background_stars(
        wcs,
        flux.shape[1:],
        target_coord=target_coord,
        target_mag=target_mag,
        obs_time=obs_time,
        local_flux_2d=median_image(flux, np.arange(flux.shape[0]), add_sky=sky),
        mission=mission,
        **catalogue_options,
    )
    if is_tpf:
        return _blank_pixels(tpf, mask)
    out = np.array(array, dtype=np.result_type(array.dtype, np.float32), copy=True)
    out[:, mask] = np.nan
    return out
