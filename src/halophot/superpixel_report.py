"""What summing saturated columns did, for ``lc.meta``, the FITS header and the FITS table.

Every FITS name is written next to the attribute that it stores: to add a table column, add a
:func:`_column` field to :class:`SuperpixelUnit`; to add a header card, add a :func:`_card`
field to :class:`SuperpixelReport`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Table

_NAN = float("nan")


def _column(name: str, fits_format: str = "D", **options: Any) -> Any:
    """A field that is also the column ``name`` of the ``SUPERPIXELS`` table."""
    return dataclasses.field(metadata={"column": name, "format": fits_format}, **options)


def _card(key: str, comment: str, **options: Any) -> Any:
    """A field that is also the card ``key`` of the primary header."""
    return dataclasses.field(metadata={"card": key, "comment": comment}, **options)


@dataclass(frozen=True)
class SuperpixelUnit:
    """One saturated column: the rows that would be summed, and how good the sum is.

    The sum runs over the rows ``row_lo`` to ``row_hi``, both included. An unresolved binary
    with one saturated run is one blended unit; a column with several runs (``n_runs > 1``)
    is never offered. That the sum responds to flux with a gain of 1 is an assumption
    supported by comparisons on real data, not a calibration.
    """

    col: int = _column("COL", "J")
    row_lo: int = _column("ROW_LO", "J")
    row_hi: int = _column("ROW_HI", "J")
    #: First and last saturated row.
    core_lo: int = _column("CORE_LO", "J")
    core_hi: int = _column("CORE_HI", "J")
    n_rows: int = _column("N_ROWS", "J")
    n_runs: int = _column("N_RUNS", "J")
    #: ``"CONTAINED"`` or ``"EDGE"``.
    classification: str = _column("CLASS", "12A")
    reaches_ccd_edge: bool = _column("CCD_EDGE", "L")
    offered: bool = _column("OFFERED", "L")
    #: Why the column was not offered (empty if it was).
    drop_reason: str = _column("DROP_REASON", "28A")
    mean_flux_e_per_s: float = _column("MEAN_FLUX")
    #: Share of the flux of the whole stamp.
    flux_fraction: float = _column("FLUX_FRAC")
    #: Cadences without charge at the ends of the sum. ``oos`` (out of sample) means that the
    #: rows were chosen from the other half of the light curve.
    valid_cadence_fraction: float = _column("VALID_FRAC")
    oos_valid_cadence_fraction: float = _column("OOS_VALID_FRAC")
    #: Flux in the outer rows divided by the sum: median and scatter over the cadences.
    leak_fraction_median: float = _column("LEAK_MED")
    leak_fraction_mad: float = _column("LEAK_MAD")
    oos_leak_fraction_median: float = _column("OOS_LEAK_MED")
    oos_leak_fraction_mad: float = _column("OOS_LEAK_MAD")
    #: Predicted relative errors, and the measured scatter between neighbouring cadences.
    photon_err_rel: float = _column("PHOT_ERR_REL")
    bkg_err_rel: float = _column("BKG_ERR_REL")
    smear_err_rel: float = _column("SMEAR_ERR_REL")
    total_model_err_rel: float = _column("MODEL_ERR_REL")
    sigma_hf_rel: float = _column("SIGMA_HF_REL")
    sigma_hf_over_photon: float = _column("SIGMA_OVER_PHOT")
    #: Correlation with the pointing, as measured and after removing slow trends.
    pos_corr1_r_raw: float = _column("PC1_R_RAW")
    pos_corr2_r_raw: float = _column("PC2_R_RAW")
    pos_corr1_r_hp: float = _column("PC1_R_HP")
    pos_corr2_r_hp: float = _column("PC2_R_HP")
    #: Weight in the light curve, and share of its flux.
    raw_weight: float = _column("RAW_WEIGHT", default=0.0)
    flux_contribution: float = _column("CONTRIBUTION", default=0.0)
    #: The column runs off one end, so only the rows from the star's row on are summed.
    from_star_row: bool = False


@dataclass(frozen=True)
class SuperpixelReport:
    """The run as a whole, and one :class:`SuperpixelUnit` per saturated column."""

    mode: str = _card("SPMODE", "Superpixel mode (none or contained)")
    full_well_rate_e_per_s: float = _card("SPFW", "[e-/s] Full-well rate for E1 superpixels")
    full_well_source: str = _card("SPFWSRC", "Source of SPFW full-well rate")
    sat_rate_e_per_s: float
    low_rate_e_per_s: float
    ccd_row0: int | None
    units: tuple[SuperpixelUnit, ...]
    n_saturated_cols: int = _card("SPNSAT", "Saturated columns inspected")
    n_contained_offered: int = _card("SPNCONT", "Contained superpixel units offered")
    n_contained_dropped: int = _card("SPNDROP", "Contained units dropped by quality gates")
    n_edge_cols: int = _card("SPNEDGE", "Edge bleed columns excluded (not offered)")
    n_ccd_edge_cols: int = _card("SPNCCDE", "Columns reaching CCD row 1 or 2048")
    n_halo_pixels: int = _card("SPNHALO", "Unsaturated halo pixels offered")
    n_good_cadences_before: int
    n_invalid_cadences_dropped: int = _card("SPNINV", "Cadences dropped: unit envelope excursion")
    n_glitch_cadences_dropped: int
    stamp_flux_e_per_s: float
    contained_flux_fraction: float = _card("SPFCONT", "Stamp flux fraction in offered units")
    edge_flux_fraction: float = _card("SPFEDGE", "Stamp flux fraction in excluded EDGE cols")
    halo_flux_fraction: float = _card("SPFHALO", "Stamp flux fraction in eligible halo")
    contained_weight_contribution: float = _card(
        "SPWCONT", "Light-curve flux share from superpixels", default=0.0
    )
    halo_weight_contribution: float = _card(
        "SPWHALO", "Light-curve flux share from halo pixels", default=0.0
    )
    lc_sigma_hf_rel: float = _card(
        "SPSIGHF", "Measured lag-1 MAD/sqrt(2) rel scatter", default=_NAN
    )
    lc_model_err_rel: float = _card(
        "SPSIGPH", "Median detector model relative flux_err", default=_NAN
    )
    scatter_factor: float = _card("SPSCATF", "Empirical scatter / detector flux_err", default=_NAN)
    half1_to_half2_oos_sigma_hf_rel: float = _card(
        "SPOOS12", "Out-of-sample rel scatter half1->half2", default=_NAN
    )
    half2_to_half1_oos_sigma_hf_rel: float = _card(
        "SPOOS21", "Out-of-sample rel scatter half2->half1", default=_NAN
    )
    lc_pos_corr1_r_raw: float = _card("SPPC1R", "Raw LC correlation with POS_CORR1", default=_NAN)
    lc_pos_corr2_r_raw: float = _card("SPPC2R", "Raw LC correlation with POS_CORR2", default=_NAN)
    lc_pos_corr1_r_hp: float = _card(
        "SPPC1HP", "High-pass LC correlation with POS_CORR1", default=_NAN
    )
    lc_pos_corr2_r_hp: float = _card(
        "SPPC2HP", "High-pass LC correlation with POS_CORR2", default=_NAN
    )
    assumed_gain: float = _card("SPGAIN", "Assumed signal gain (uncalibrated=1.0)", default=1.0)
    gain_method: str = _card(
        "SPGAINM", "Signal gain determination method", default="assumed_contained_1"
    )
    error_model: str = _card(
        "SPERRMOD", "Model used for FLUX_ERR column", default="photon_sky_read_coh"
    )
    gain_error: float = _card("SPGAINER", "Approx. error of SPGAIN from edge columns", default=_NAN)
    #: Contained columns that the start of the columns summed from the star's row came from.
    n_response_cols: int = 0

    def header_cards(self) -> dict[str, tuple[Any, str]]:
        """``{key: (value, comment)}`` for the primary header, without NaN and infinity."""
        cards: dict[str, tuple[Any, str]] = {}
        for key, (name, comment) in _CARDS.items():
            value = getattr(self, name)
            if self.mode == "all":
                comment = _ALL_COMMENTS.get(key, comment)
            value = value.item() if isinstance(value, np.generic) else value
            if not isinstance(value, float) or np.isfinite(value):
                cards[key] = (value, comment)
        return cards

    def to_table(self) -> Table:
        """One row per saturated column, in order of ``COL``."""
        units = sorted(self.units, key=lambda unit: unit.col)
        return Table(
            {
                name: np.array([getattr(unit, attribute) for unit in units], dtype=dtype)
                for name, attribute, _, dtype in _COLUMNS
            }
        )


#: ``{header key: (attribute of the report, comment)}``.
_CARDS: dict[str, tuple[str, str]] = {
    f.metadata["card"]: (f.name, f.metadata["comment"])
    for f in dataclasses.fields(SuperpixelReport)
    if "card" in f.metadata
}
SUPERPIXEL_CARDS: dict[str, str] = {key: comment for key, (_, comment) in _CARDS.items()}
#: Comments that are different with ``superpixels="all"``.
_ALL_COMMENTS: dict[str, str] = {
    "SPMODE": "Superpixel mode (none, contained or all)",
    "SPNEDGE": "Edge bleed columns, used or not",
}
_DTYPES = {"J": "i4", "L": "?", "D": "f8", "12A": "U12", "28A": "U28"}
#: ``(column, attribute of the unit, FITS format, numpy dtype)``.
_COLUMNS: tuple[tuple[str, str, str, str], ...] = tuple(
    (f.metadata["column"], f.name, f.metadata["format"], _DTYPES[f.metadata["format"]])
    for f in dataclasses.fields(SuperpixelUnit)
    if "column" in f.metadata
)


def superpixels_hdu(
    reports: list[SuperpixelReport], *, number_segments: bool = False
) -> fits.BinTableHDU:
    """The ``SUPERPIXELS`` table of one or more reports.

    ``number_segments`` puts a ``SEGMENT`` column first that counts the reports from 1.
    """
    tables = [report.to_table() for report in reports]
    columns = [
        fits.Column(name, fits_format, array=np.concatenate([np.asarray(t[name]) for t in tables]))
        for name, _, fits_format, _ in _COLUMNS
    ]
    if number_segments:
        number = np.repeat(np.arange(1, len(tables) + 1, dtype=np.int32), [len(t) for t in tables])
        columns.insert(0, fits.Column("SEGMENT", "J", array=number))
    return fits.BinTableHDU.from_columns(columns, name="SUPERPIXELS")
