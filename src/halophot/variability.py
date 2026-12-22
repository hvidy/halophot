"""Assumed fractional variability of catalogue stars, from Gaia DR3.

The per-star contaminant rule (:mod:`halophot.eligibility`) needs ``a_j``, the
fractional variability of catalogue star ``j`` in the target's oscillation band.
Almost no field star has a measured value, so it is assigned from what Gaia says
the star is:

* ``variability_class`` (default 5e-3) for stars Gaia flags ``VARIABLE``
  (``phot_variable_flag``), for instability-strip stars, and for giants and
  subgiants whose asteroseismic ``nu_max`` falls inside the target's oscillation
  band, or is unknown (no ``logg``/``Teff``). Without a band every giant counts as
  in band.
* ``variability_floor`` (default 1e-3) for every other matched star. Measured on
  Pollux field stars, the in-band excess of bright wing pixels after removing the
  pointing signal is below about 1e-3; fainter stars sit at their own photon noise,
  which is already budgeted in the limit.
* ``variability_class`` for stars with no Gaia match, and for every star when no
  Gaia table was given, so that the rule degrades safely to roughly the dilution
  limit instead of trusting what it does not know.

Class cuts follow the Gaia census made for the Pollux field (BP-RP against a main
sequence in absolute G; parallax signal-to-noise at least 5 needed to classify).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table

__all__ = [
    "DEFAULT_VARIABILITY_CLASS",
    "DEFAULT_VARIABILITY_FLOOR",
    "GaiaSources",
    "assign_variability",
    "classify_gaia",
    "gaia_to_tmag",
    "load_gaia_table",
    "read_gaia_sources",
]

DEFAULT_VARIABILITY_FLOOR: float = 1.0e-3
DEFAULT_VARIABILITY_CLASS: float = 5.0e-3
#: Reference solar ``nu_max`` (muHz) and Teff (K) for the scaling relation.
_NUMAX_SUN_UHZ = 3090.0
_TEFF_SUN = 5777.0
_LOGG_SUN = 4.438
#: Main-sequence locus: BP-RP against absolute G (M_G).
_MS = np.array(
    [
        [0.3, 2.3],
        [0.5, 3.5],
        [0.82, 4.7],
        [1.0, 5.5],
        [1.4, 6.8],
        [1.8, 8.0],
        [2.5, 10.5],
        [3.5, 12.5],
    ]
)
GAIA_EPOCH = 2016.0  # reference epoch (Julian year) of Gaia DR3 positions


@dataclass(frozen=True)
class GaiaSources:
    """Gaia stars at the epoch of observation, each with a class and an assumed variability."""

    ra: np.ndarray  # degrees
    dec: np.ndarray
    g_mag: np.ndarray
    bp_rp: np.ndarray
    label: np.ndarray
    variability: np.ndarray


def _column(table: Table, name: str) -> np.ndarray | None:
    """The column called ``name`` in any case, with masked numbers as NaN; ``None`` if absent."""
    names = {c.lower(): c for c in table.colnames}
    if name not in names:
        return None
    column = table[names[name]]
    if hasattr(column, "filled") and np.issubdtype(column.dtype, np.floating):
        column = column.filled(np.nan)
    return np.asarray(column)


def _numbers(table: Table, name: str) -> np.ndarray:
    """The column called ``name`` as ``float64``, all NaN if absent."""
    column = _column(table, name)
    return np.full(len(table), np.nan) if column is None else np.asarray(column, dtype=float)


def load_gaia_table(source: Table | str | os.PathLike[str]) -> Table:
    """Read a Gaia table from an Astropy table or a CSV/ECSV/FITS/Parquet file."""
    if isinstance(source, Table):
        return source
    path = os.fspath(source)
    if path.lower().endswith(".parquet"):
        import pandas as pd

        return Table.from_pandas(pd.read_parquet(path))
    if path.lower().endswith(".csv"):
        return Table.read(path, format="ascii.csv")
    return Table.read(path)


def gaia_to_tmag(g_mag: np.ndarray, bp_rp: np.ndarray) -> np.ndarray:
    """TESS magnitude from Gaia ``G`` and ``BP-RP`` (Stassun et al. 2019, valid below 2.7).

    Stars without a colour use ``BP-RP = 1`` (a Sun-like star), a fair guess to a few
    hundredths of a magnitude in ``T``.
    """
    colour = np.where(np.isfinite(bp_rp), np.clip(bp_rp, -0.5, 2.7), 1.0)
    return (
        np.asarray(g_mag, dtype=float)
        - 0.00522555 * colour**3
        + 0.0891337 * colour**2
        - 0.633923 * colour
        + 0.0324473
    )


def classify_gaia(
    gaia: Table,
    *,
    band_uhz: tuple[float, float] | None = None,
    floor: float = DEFAULT_VARIABILITY_FLOOR,
    value: float = DEFAULT_VARIABILITY_CLASS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return each Gaia source's class label and assumed variability ``a_j``.

    A source with ``phot_variable_flag == "VARIABLE"``, an instability-strip star
    (``0.2 <= BP-RP <= 0.75`` and at most 1 mag above the main sequence), or a giant
    or subgiant (``BP-RP >= 0.7`` and at least 1 mag above it) whose ``nu_max``
    ``3090 (g/g_sun) (Teff/5777)^-1/2`` muHz lies inside ``band_uhz`` (or is unknown, or
    ``band_uhz`` is ``None``) gets ``value``; any other source gets ``floor``.
    """
    n = len(gaia)
    flag = _column(gaia, "phot_variable_flag")
    is_var = (
        np.zeros(n, dtype=bool) if flag is None else np.char.upper(flag.astype(str)) == "VARIABLE"
    )
    g_mag, bp_rp = _numbers(gaia, "phot_g_mean_mag"), _numbers(gaia, "bp_rp")
    plx, plx_err = _numbers(gaia, "parallax"), _numbers(gaia, "parallax_error")
    poe = _numbers(gaia, "parallax_over_error")
    snr = np.where(np.isfinite(poe), poe, plx / np.where(plx_err > 0, plx_err, np.nan))
    has_plx = (plx > 0) & (snr >= 5.0) & np.isfinite(bp_rp)
    with np.errstate(invalid="ignore", divide="ignore"):
        # Absolute magnitude from a parallax in mas: M = m + 5 log10(parallax) - 10, no extinction.
        abs_g = g_mag + 5.0 * np.log10(np.clip(plx, 1e-6, None)) - 10.0
    d_ms = abs_g - np.interp(np.where(np.isfinite(bp_rp), bp_rp, 0.0), _MS[:, 0], _MS[:, 1])
    # Giants are red and lie at least 1 mag above the main sequence (1.5 mag for the reddest).
    giant = has_plx & (bp_rp >= 0.7) & (d_ms <= -1.0) & ~((bp_rp >= 1.8) & (d_ms > -1.5))
    # Colours of delta Scuti and gamma Doradus stars, not far below the main sequence.
    strip = has_plx & ~giant & (bp_rp >= 0.2) & (bp_rp <= 0.75) & (d_ms <= 1.0)
    logg, teff = _numbers(gaia, "logg_gspphot"), _numbers(gaia, "teff_gspphot")
    with np.errstate(invalid="ignore"):
        # Scaling relation: nu_max goes as g / sqrt(Teff).
        numax = _NUMAX_SUN_UHZ * 10.0 ** (logg - _LOGG_SUN) * (teff / _TEFF_SUN) ** -0.5
    if band_uhz is None:
        in_band = np.ones(n, dtype=bool)
    else:  # unknown nu_max counts as in band
        lo, hi = float(band_uhz[0]), float(band_uhz[1])
        in_band = ~np.isfinite(numax) | ((numax >= lo) & (numax <= hi))
    label = np.full(n, "quiet", dtype=object)
    label[giant & in_band] = "giant_in_band"
    label[strip] = "instability_strip"
    label[is_var] = "variable_flag"
    return label, np.where(label == "quiet", float(floor), max(float(value), float(floor)))


def read_gaia_sources(
    source: Table | str | os.PathLike[str],
    *,
    epoch_jyear: float | None = None,
    band_uhz: tuple[float, float] | None = None,
    floor: float = DEFAULT_VARIABILITY_FLOOR,
    value: float = DEFAULT_VARIABILITY_CLASS,
) -> GaiaSources:
    """Read a Gaia table, classify its stars and move them by proper motion to ``epoch_jyear``."""
    table = load_gaia_table(source)
    label, variability = classify_gaia(table, band_uhz=band_uhz, floor=floor, value=value)
    ra, dec = _numbers(table, "ra"), _numbers(table, "dec")
    if epoch_jyear is not None:
        years = float(epoch_jyear) - GAIA_EPOCH
        pm_ra = np.nan_to_num(_numbers(table, "pmra"))
        pm_dec = np.nan_to_num(_numbers(table, "pmdec"))
        # The pmra of Gaia includes cos(dec). There are 3.6e6 mas in a degree.
        ra = ra + pm_ra / np.cos(np.deg2rad(dec)) * years / 3.6e6
        dec = dec + pm_dec * years / 3.6e6
    return GaiaSources(
        ra, dec, _numbers(table, "phot_g_mean_mag"), _numbers(table, "bp_rp"), label, variability
    )


def assign_variability(
    ra: np.ndarray,
    dec: np.ndarray,
    gaia: GaiaSources | None,
    *,
    fallback: float,
    match_arcsec: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Variability and class label of the catalogue stars at ``(ra, dec)`` (degrees).

    Each star takes the values of the nearest Gaia source within ``match_arcsec``. Stars
    without one, and every star when ``gaia`` is ``None``, get ``fallback``.
    """
    variability = np.full(len(ra), float(fallback))
    label = np.full(len(ra), "no_gaia_match", dtype=object)
    known = (
        np.zeros(0)
        if gaia is None
        else np.flatnonzero(np.isfinite(gaia.ra) & np.isfinite(gaia.dec))
    )
    if gaia is None or known.size == 0 or len(ra) == 0:
        return variability, label
    sources = SkyCoord(ra=gaia.ra[known] * u.deg, dec=gaia.dec[known] * u.deg)
    nearest, separation, _ = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).match_to_catalog_sky(sources)
    matched = separation.arcsec <= match_arcsec
    source = known[nearest[matched]]
    variability[matched] = gaia.variability[source]
    label[matched] = gaia.label[source]
    return variability, label
