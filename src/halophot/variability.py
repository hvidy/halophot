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

import numpy as np
from astropy.table import Table

__all__ = [
    "DEFAULT_VARIABILITY_CLASS",
    "DEFAULT_VARIABILITY_FLOOR",
    "GaiaClasses",
    "StarVariability",
    "assign_variability",
    "classify_gaia",
    "gaia_column",
    "gaia_to_tmag",
    "load_gaia_table",
]

DEFAULT_VARIABILITY_FLOOR: float = 1.0e-3
DEFAULT_VARIABILITY_CLASS: float = 5.0e-3
#: Reference solar ``nu_max`` (muHz) and Teff (K) for the scaling relation.
_NUMAX_SUN_UHZ = 3090.0
_TEFF_SUN = 5777.0
_LOGG_SUN = 4.438
#: Main-sequence locus: BP-RP against absolute G (M_G).
_MS = np.array(
    [[0.3, 2.3], [0.5, 3.5], [0.82, 4.7], [1.0, 5.5], [1.4, 6.8], [1.8, 8.0], [2.5, 10.5], [3.5, 12.5]]
)
#: Class names, in the order they are reported.
CLASS_NAMES: tuple[str, ...] = (
    "variable_flag",
    "instability_strip",
    "giant_in_band",
    "quiet",
    "no_gaia_match",
)


@dataclass(frozen=True)
class GaiaClasses:
    """Per-Gaia-source class labels and variability."""

    label: np.ndarray  # str per source
    variability: np.ndarray  # a_j per source (floor already applied)


@dataclass(frozen=True)
class StarVariability:
    """Variability assigned to each catalogue star, and how many fell in each class."""

    value: np.ndarray  # a_j per catalogue star
    label: np.ndarray  # str per star
    counts: dict[str, int]
    n_fallback: int  # stars given ``variability_class`` for want of Gaia information


def gaia_column(table: Table, name: str) -> np.ndarray | None:
    lowered = {c.lower(): c for c in table.colnames}
    if name.lower() not in lowered:
        return None  # absent column; masked entries of a present one come back as NaN
    col = table[lowered[name.lower()]]
    data = col.filled(np.nan) if hasattr(col, "filled") and np.issubdtype(col.dtype, np.floating) else col
    return np.asarray(data)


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
    return np.asarray(g_mag, dtype=float) - 0.00522555 * colour**3 + 0.0891337 * colour**2 - 0.633923 * colour + 0.0324473


def classify_gaia(
    gaia: Table,
    *,
    band_uhz: tuple[float, float] | None = None,
    floor: float = DEFAULT_VARIABILITY_FLOOR,
    value: float = DEFAULT_VARIABILITY_CLASS,
) -> GaiaClasses:
    """Label each Gaia source and give it an assumed variability ``a_j``.

    A source with ``phot_variable_flag == "VARIABLE"``, an instability-strip star
    (``0.2 <= BP-RP <= 0.75`` and at most 1 mag above the main sequence), or a giant
    or subgiant (``BP-RP >= 0.7`` and at least 1 mag above it) whose ``nu_max``
    ``3090 (g/g_sun) (Teff/5777)^-1/2`` muHz lies inside ``band_uhz`` (or is unknown, or
    ``band_uhz`` is ``None``) gets ``value``; any other source gets ``floor``.
    """
    n = len(gaia)
    nan = np.full(n, np.nan)

    def col(name: str) -> np.ndarray:
        data = gaia_column(gaia, name)
        return nan if data is None else np.asarray(data, dtype=float)

    flag = gaia_column(gaia, "phot_variable_flag")
    is_var = np.zeros(n, dtype=bool) if flag is None else np.char.upper(np.asarray(flag).astype(str)) == "VARIABLE"
    g_mag, bp_rp, plx = col("phot_g_mean_mag"), col("bp_rp"), col("parallax")
    plx_err = col("parallax_error")
    poe = col("parallax_over_error")
    snr = np.where(np.isfinite(poe), poe, plx / np.where(plx_err > 0, plx_err, np.nan))
    has_plx = (plx > 0) & (snr >= 5.0) & np.isfinite(bp_rp)
    with np.errstate(invalid="ignore", divide="ignore"):
        abs_g = g_mag + 5.0 * np.log10(np.clip(plx, 1e-6, None)) - 10.0
    d_ms = abs_g - np.interp(np.where(np.isfinite(bp_rp), bp_rp, 0.0), _MS[:, 0], _MS[:, 1])
    giant = has_plx & (bp_rp >= 0.7) & (d_ms <= -1.0) & ~((bp_rp >= 1.8) & (d_ms > -1.5))
    strip = has_plx & ~giant & (bp_rp >= 0.2) & (bp_rp <= 0.75) & (d_ms <= 1.0)
    logg, teff = col("logg_gspphot"), col("teff_gspphot")
    with np.errstate(invalid="ignore"):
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
    variability = np.where(label == "quiet", float(floor), max(float(value), float(floor)))
    return GaiaClasses(label=label, variability=variability.astype(float))


def assign_variability(
    star_ra: np.ndarray,
    star_dec: np.ndarray,
    gaia: Table | None,
    *,
    epoch_jyear: float | None = None,
    band_uhz: tuple[float, float] | None = None,
    floor: float = DEFAULT_VARIABILITY_FLOOR,
    value: float = DEFAULT_VARIABILITY_CLASS,
    match_arcsec: float = 2.0,
    gaia_classes: GaiaClasses | None = None,
) -> StarVariability:
    """Assumed variability of catalogue stars at ``(star_ra, star_dec)`` (degrees, epoch of observation).

    Gaia positions (epoch 2016.0) are moved by proper motion to ``epoch_jyear`` and the
    nearest source within ``match_arcsec`` is taken. Unmatched stars, and every star
    when ``gaia`` is ``None``, get ``value``.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    n = len(star_ra)
    fallback = max(float(value), float(floor))
    out = np.full(n, fallback)
    label = np.full(n, "no_gaia_match", dtype=object)
    if gaia is not None and len(gaia) > 0 and n > 0:
        classes = gaia_classes or classify_gaia(gaia, band_uhz=band_uhz, floor=floor, value=value)
        ra = np.asarray(gaia_column(gaia, "ra"), dtype=float)
        dec = np.asarray(gaia_column(gaia, "dec"), dtype=float)
        dt = 0.0 if epoch_jyear is None else float(epoch_jyear) - 2016.0
        pmra, pmdec = gaia_column(gaia, "pmra"), gaia_column(gaia, "pmdec")
        if pmra is not None and pmdec is not None and dt != 0.0:
            pmra = np.nan_to_num(np.asarray(pmra, dtype=float))
            pmdec = np.nan_to_num(np.asarray(pmdec, dtype=float))
            ra = ra + pmra / np.cos(np.deg2rad(dec)) * dt / 3.6e6
            dec = dec + pmdec * dt / 3.6e6
        good = np.isfinite(ra) & np.isfinite(dec)
        if np.any(good):
            idx_good = np.flatnonzero(good)
            cat = SkyCoord(ra=ra[good] * u.deg, dec=dec[good] * u.deg)
            stars = SkyCoord(ra=np.asarray(star_ra) * u.deg, dec=np.asarray(star_dec) * u.deg)
            idx, sep, _ = stars.match_to_catalog_sky(cat)
            hit = sep.arcsec <= match_arcsec
            src = idx_good[idx]
            out[hit] = classes.variability[src[hit]]
            label[hit] = classes.label[src[hit]]
    counts = {name: int(np.sum(label == name)) for name in CLASS_NAMES}
    return StarVariability(
        value=out, label=label, counts=counts, n_fallback=int(np.sum(label == "no_gaia_match"))
    )

