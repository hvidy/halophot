"""Contained-column superpixel construction, cross-half validation, and contribution-space solve.

Used by ``extract_halo_lightcurve(..., superpixels="contained")`` (TESS 20-s and
2-min data only). All rates are in e-/s per pixel; ``fw`` is the full-well rate
(:func:`resolve_full_well_rate`, default :data:`DEFAULT_TESS_FULL_WELL_RATE_E_PER_S`).

Units
-----
For each column, ``p99[r]`` is the 99th percentile over good cadences of the
calibrated (background added back) flux in row ``r``. A pixel is *saturated* where
``p99 >= SAT_WELL_FRACTION * fw``. Only columns that cross the target's own saturated
blob are candidates: the 8-connected saturated component with the most flux (other
saturated stars in the stamp are ignored). A candidate column's saturated rows span
``[core_lo, core_hi]``. Rule E1 walks outward from each end of the core until
``E1_CONSECUTIVE_LOW_ROWS`` rows in a row fall below ``TRAIL_LOW_WELL_FRACTION * fw``,
then adds ``E1_MARGIN_ROWS`` more rows, giving the inclusive envelope
``[row_lo, row_hi]``. The column is ``"EDGE"`` (not offered) if any of the
``EDGE_ZONE_ROWS`` rows at either end of the stamp exceeds the low threshold or the
walk ran off the stamp. With at least 4 good cadences the same test is repeated on
the p99 of each half of the light curve (first and second half of the good
cadences, each giving its own envelope); the column is ``"CONTAINED"`` only if it is
contained in the full light curve and in both halves (a column not saturated in one
half is ``"EDGE"``). A column whose envelope reaches CCD row 1 or 2048 is also
``"EDGE"``.

Every candidate column is reported; it becomes an *offered unit* unless
``SuperpixelUnit.drop_reason`` gives a reason: ``"ccd_edge"`` or ``"edge"`` (above),
``"multiple_runs"`` (more than one saturated run), ``"pixel_quality"`` (flagged
pixels), ``"too_few_finite_cadences"`` (``MIN_FINITE_CADENCE_FRACTION``),
``"invalid_cadence_fraction"`` (``MAX_INVALID_CADENCE_FRACTION``, see below) or
``"non_positive_flux"``.

Each offered unit is one fixed superpixel, the background-subtracted column sum::

    U_k(t) = sum_{r = row_lo .. row_hi} F(t, r, col)

A cadence is invalid for unit ``k`` (flagged ``SUPERPIXEL_INVALID``) when, in
calibrated flux, any of the outer ``VALIDITY_END_ROWS`` rows at either end of the
envelope ``[row_lo, row_hi]`` reaches ``TRAIL_LOW_WELL_FRACTION * fw``, i.e. charge
may have bled out of the sum. With the half split, the same test is also applied
out of sample: a cadence in one half must also pass it on the envelope built from
the other half.

Solve
-----
The design matrix stacks the ``K`` offered unit series above the ``M`` halo pixel
series, shape ``(K + M, N)``. :func:`solve_in_contribution_space` divides each
row by its mean (its rms where the mean is not positive), runs
:func:`~halophot.optimise.optimise_halo` on that matrix with the Charbonnier
``epsilon`` rescaled to match the unscaled problem, and maps the weights back to
the physical rows. Its second return value is each row's share of the light
curve's mean flux (``SPWCONT`` / ``SPWHALO`` in the header).
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy import ndimage
from scipy.signal import savgol_filter

from ._contract import BkgCovariance
from .config import SUPERPIXEL_MODES
from .lp import lp_option_error
from .objectives import resolve_objective
from .observation import TESS_SAT_RATE_E_PER_S
from .optimise import (
    HaloFitResult,
    OptimConfig,
    _compute_charbonnier_eps_eff,
    cadence_scaled_savgol_window,
    optimise_halo,
)

__all__ = [
    "DEFAULT_TESS_FULL_WELL_RATE_E_PER_S",
    "E1_CONSECUTIVE_LOW_ROWS",
    "E1_MARGIN_ROWS",
    "EDGE_ZONE_ROWS",
    "ENVELOPE_PERCENTILE",
    "MAX_INVALID_CADENCE_FRACTION",
    "MIN_FINITE_CADENCE_FRACTION",
    "MIN_PLATEAU_PIXELS",
    "SAT_WELL_FRACTION",
    "SUPERPIXEL_MAX_CADENCE_SEC",
    "SUPERPIXEL_MODES",
    "TESS_CCD_ROWS",
    "TRAIL_LOW_WELL_FRACTION",
    "VALIDITY_END_ROWS",
    "SuperpixelReport",
    "SuperpixelUnit",
    "build_superpixel_units",
    "compare_binned_fast_vs_2min_units",
    "extract_offered_unit_series",
    "finalize_superpixel_report",
    "resolve_ccd_row_origin",
    "resolve_full_well_rate",
    "solve_in_contribution_space",
    "validate_superpixel_mode",
]

SUPERPIXEL_MAX_CADENCE_SEC: float = 180.0
DEFAULT_TESS_FULL_WELL_RATE_E_PER_S: float = 1.0e5
MIN_PLATEAU_PIXELS: int = 10
ENVELOPE_PERCENTILE: float = 99.0
SAT_WELL_FRACTION: float = 0.80
TRAIL_LOW_WELL_FRACTION: float = 0.10
E1_CONSECUTIVE_LOW_ROWS: int = 3
E1_MARGIN_ROWS: int = 10
EDGE_ZONE_ROWS: int = 10
VALIDITY_END_ROWS: int = 5
MAX_INVALID_CADENCE_FRACTION: float = 0.05
MIN_FINITE_CADENCE_FRACTION: float = 0.85
TESS_CCD_ROWS: int = 2048

_GAUSS_MAD_SCALE: float = 1.482602218505602
_STREAM_CHUNK_CADENCES: int = 8192

_SP_HEADER_COMMENTS: dict[str, str] = {
    "SPMODE": "Superpixel mode (none or contained)",
    "SPFW": "[e-/s] Full-well rate for E1 superpixels",
    "SPFWSRC": "Source of SPFW full-well rate",
    "SPNSAT": "Saturated columns inspected",
    "SPNCONT": "Contained superpixel units offered",
    "SPNDROP": "Contained units dropped by quality gates",
    "SPNEDGE": "Edge bleed columns excluded (not offered)",
    "SPNCCDE": "Columns reaching CCD row 1 or 2048",
    "SPNHALO": "Unsaturated halo pixels offered",
    "SPNINV": "Cadences dropped: unit envelope excursion",
    "SPFCONT": "Stamp flux fraction in offered units",
    "SPFEDGE": "Stamp flux fraction in excluded EDGE cols",
    "SPFHALO": "Stamp flux fraction in eligible halo",
    "SPWCONT": "Light-curve flux share from superpixels",
    "SPWHALO": "Light-curve flux share from halo pixels",
    "SPSIGHF": "Measured lag-1 MAD/sqrt(2) rel scatter",
    "SPSIGPH": "Median detector model relative flux_err",
    "SPSCATF": "Empirical scatter / detector flux_err",
    "SPOOS12": "Out-of-sample rel scatter half1->half2",
    "SPOOS21": "Out-of-sample rel scatter half2->half1",
    "SPPC1R": "Raw LC correlation with POS_CORR1",
    "SPPC2R": "Raw LC correlation with POS_CORR2",
    "SPPC1HP": "High-pass LC correlation with POS_CORR1",
    "SPPC2HP": "High-pass LC correlation with POS_CORR2",
    "SPGAIN": "Assumed signal gain (uncalibrated=1.0)",
    "SPGAINM": "Signal gain determination method",
    "SPERRMOD": "Model used for FLUX_ERR column",
}


@dataclass(frozen=True)
class SuperpixelUnit:
    """One saturated-column E1 row-envelope candidate and its error/validity diagnostics.

    A contained superpixel sums a fixed contiguous row slice ``[row_lo, row_hi]``
    (inclusive) in a single column ``col`` after background subtraction. An
    unresolved binary sharing a single contiguous saturated run forms one
    blended unit; a column with two or more disconnected
    saturated runs (``n_runs > 1``) is conservatively dropped rather than split.
    Unit signal gain of 1.0 for contained units is an assumption supported by
    real-data regression rather than an independently calibrated detector
    property.
    """

    col: int
    row_lo: int
    row_hi: int
    core_lo: int
    core_hi: int
    n_rows: int
    n_runs: int
    classification: str  # "CONTAINED" or "EDGE"
    reaches_ccd_edge: bool
    offered: bool
    drop_reason: str
    mean_flux_e_per_s: float
    flux_fraction: float
    valid_cadence_fraction: float
    oos_valid_cadence_fraction: float
    leak_fraction_median: float
    leak_fraction_mad: float
    oos_leak_fraction_median: float
    oos_leak_fraction_mad: float
    photon_err_rel: float
    bkg_err_rel: float
    smear_err_rel: float
    total_model_err_rel: float
    sigma_hf_rel: float
    sigma_hf_over_photon: float
    pos_corr1_r_raw: float
    pos_corr2_r_raw: float
    pos_corr1_r_hp: float
    pos_corr2_r_hp: float
    raw_weight: float = 0.0
    flux_contribution: float = 0.0


@dataclass(frozen=True)
class SuperpixelReport:
    """Run-level superpixel summary, FITS header cards, and per-column unit table."""

    mode: str
    full_well_rate_e_per_s: float
    full_well_source: str
    sat_rate_e_per_s: float
    low_rate_e_per_s: float
    ccd_row0: int | None
    units: tuple[SuperpixelUnit, ...]
    n_saturated_cols: int
    n_contained_offered: int
    n_contained_dropped: int
    n_edge_cols: int
    n_ccd_edge_cols: int
    n_halo_pixels: int
    n_good_cadences_before: int
    n_invalid_cadences_dropped: int
    n_glitch_cadences_dropped: int
    stamp_flux_e_per_s: float
    contained_flux_fraction: float
    edge_flux_fraction: float
    halo_flux_fraction: float
    contained_weight_contribution: float = 0.0
    halo_weight_contribution: float = 0.0
    lc_sigma_hf_rel: float = float("nan")
    lc_model_err_rel: float = float("nan")
    scatter_factor: float = float("nan")
    half1_to_half2_oos_sigma_hf_rel: float = float("nan")
    half2_to_half1_oos_sigma_hf_rel: float = float("nan")
    lc_pos_corr1_r_raw: float = float("nan")
    lc_pos_corr2_r_raw: float = float("nan")
    lc_pos_corr1_r_hp: float = float("nan")
    lc_pos_corr2_r_hp: float = float("nan")
    assumed_gain: float = 1.0
    gain_method: str = "assumed_contained_1"
    error_model: str = "photon_sky_read_coh"

    def header_cards(self) -> dict[str, tuple[Any, str]]:
        """Return <=8-character primary FITS header ``(value, comment)`` cards (finite values only)."""
        raw_items: tuple[tuple[str, Any], ...] = (
            ("SPMODE", str(self.mode)),
            ("SPFW", float(self.full_well_rate_e_per_s)),
            ("SPFWSRC", str(self.full_well_source)[:20]),
            ("SPNSAT", int(self.n_saturated_cols)),
            ("SPNCONT", int(self.n_contained_offered)),
            ("SPNDROP", int(self.n_contained_dropped)),
            ("SPNEDGE", int(self.n_edge_cols)),
            ("SPNCCDE", int(self.n_ccd_edge_cols)),
            ("SPNHALO", int(self.n_halo_pixels)),
            ("SPNINV", int(self.n_invalid_cadences_dropped)),
            ("SPFCONT", float(self.contained_flux_fraction)),
            ("SPFEDGE", float(self.edge_flux_fraction)),
            ("SPFHALO", float(self.halo_flux_fraction)),
            ("SPWCONT", float(self.contained_weight_contribution)),
            ("SPWHALO", float(self.halo_weight_contribution)),
            ("SPSIGHF", float(self.lc_sigma_hf_rel)),
            ("SPSIGPH", float(self.lc_model_err_rel)),
            ("SPSCATF", float(self.scatter_factor)),
            ("SPOOS12", float(self.half1_to_half2_oos_sigma_hf_rel)),
            ("SPOOS21", float(self.half2_to_half1_oos_sigma_hf_rel)),
            ("SPPC1R", float(self.lc_pos_corr1_r_raw)),
            ("SPPC2R", float(self.lc_pos_corr2_r_raw)),
            ("SPPC1HP", float(self.lc_pos_corr1_r_hp)),
            ("SPPC2HP", float(self.lc_pos_corr2_r_hp)),
            ("SPGAIN", float(self.assumed_gain)),
            ("SPGAINM", str(self.gain_method)),
            ("SPERRMOD", str(self.error_model)),
        )
        cards: dict[str, tuple[Any, str]] = {}
        for key, value in raw_items:
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and not np.isfinite(value):
                continue
            cards[key] = (value, _SP_HEADER_COMMENTS[key])
        return cards

    def to_table(self) -> Table:
        """Return an Astropy Table with one row per saturated column (sorted by ``col``)."""
        sorted_units = sorted(self.units, key=lambda item: item.col)
        return Table(
            {
                "COL": np.array([u.col for u in sorted_units], dtype=np.int32),
                "ROW_LO": np.array([u.row_lo for u in sorted_units], dtype=np.int32),
                "ROW_HI": np.array([u.row_hi for u in sorted_units], dtype=np.int32),
                "CORE_LO": np.array([u.core_lo for u in sorted_units], dtype=np.int32),
                "CORE_HI": np.array([u.core_hi for u in sorted_units], dtype=np.int32),
                "N_ROWS": np.array([u.n_rows for u in sorted_units], dtype=np.int32),
                "N_RUNS": np.array([u.n_runs for u in sorted_units], dtype=np.int32),
                "CLASS": np.array([u.classification for u in sorted_units], dtype="U12"),
                "CCD_EDGE": np.array([u.reaches_ccd_edge for u in sorted_units], dtype=bool),
                "OFFERED": np.array([u.offered for u in sorted_units], dtype=bool),
                "DROP_REASON": np.array([u.drop_reason for u in sorted_units], dtype="U28"),
                "MEAN_FLUX": np.array(
                    [u.mean_flux_e_per_s for u in sorted_units], dtype=np.float64
                ),
                "FLUX_FRAC": np.array([u.flux_fraction for u in sorted_units], dtype=np.float64),
                "VALID_FRAC": np.array(
                    [u.valid_cadence_fraction for u in sorted_units], dtype=np.float64
                ),
                "OOS_VALID_FRAC": np.array(
                    [u.oos_valid_cadence_fraction for u in sorted_units], dtype=np.float64
                ),
                "LEAK_MED": np.array(
                    [u.leak_fraction_median for u in sorted_units], dtype=np.float64
                ),
                "LEAK_MAD": np.array([u.leak_fraction_mad for u in sorted_units], dtype=np.float64),
                "OOS_LEAK_MED": np.array(
                    [u.oos_leak_fraction_median for u in sorted_units], dtype=np.float64
                ),
                "OOS_LEAK_MAD": np.array(
                    [u.oos_leak_fraction_mad for u in sorted_units], dtype=np.float64
                ),
                "PHOT_ERR_REL": np.array(
                    [u.photon_err_rel for u in sorted_units], dtype=np.float64
                ),
                "BKG_ERR_REL": np.array([u.bkg_err_rel for u in sorted_units], dtype=np.float64),
                "SMEAR_ERR_REL": np.array(
                    [u.smear_err_rel for u in sorted_units], dtype=np.float64
                ),
                "MODEL_ERR_REL": np.array(
                    [u.total_model_err_rel for u in sorted_units], dtype=np.float64
                ),
                "SIGMA_HF_REL": np.array([u.sigma_hf_rel for u in sorted_units], dtype=np.float64),
                "SIGMA_OVER_PHOT": np.array(
                    [u.sigma_hf_over_photon for u in sorted_units], dtype=np.float64
                ),
                "PC1_R_RAW": np.array([u.pos_corr1_r_raw for u in sorted_units], dtype=np.float64),
                "PC2_R_RAW": np.array([u.pos_corr2_r_raw for u in sorted_units], dtype=np.float64),
                "PC1_R_HP": np.array([u.pos_corr1_r_hp for u in sorted_units], dtype=np.float64),
                "PC2_R_HP": np.array([u.pos_corr2_r_hp for u in sorted_units], dtype=np.float64),
                "RAW_WEIGHT": np.array([u.raw_weight for u in sorted_units], dtype=np.float64),
                "CONTRIBUTION": np.array(
                    [u.flux_contribution for u in sorted_units], dtype=np.float64
                ),
            }
        )

    def to_fits_hdu(self) -> fits.BinTableHDU:
        """Return a ``BinTableHDU`` named ``'SUPERPIXELS'`` with all per-unit columns."""
        tbl = self.to_table()
        col_specs: tuple[tuple[str, str], ...] = (
            ("COL", "J"),
            ("ROW_LO", "J"),
            ("ROW_HI", "J"),
            ("CORE_LO", "J"),
            ("CORE_HI", "J"),
            ("N_ROWS", "J"),
            ("N_RUNS", "J"),
            ("CLASS", "12A"),
            ("CCD_EDGE", "L"),
            ("OFFERED", "L"),
            ("DROP_REASON", "28A"),
            ("MEAN_FLUX", "D"),
            ("FLUX_FRAC", "D"),
            ("VALID_FRAC", "D"),
            ("OOS_VALID_FRAC", "D"),
            ("LEAK_MED", "D"),
            ("LEAK_MAD", "D"),
            ("OOS_LEAK_MED", "D"),
            ("OOS_LEAK_MAD", "D"),
            ("PHOT_ERR_REL", "D"),
            ("BKG_ERR_REL", "D"),
            ("SMEAR_ERR_REL", "D"),
            ("MODEL_ERR_REL", "D"),
            ("SIGMA_HF_REL", "D"),
            ("SIGMA_OVER_PHOT", "D"),
            ("PC1_R_RAW", "D"),
            ("PC2_R_RAW", "D"),
            ("PC1_R_HP", "D"),
            ("PC2_R_HP", "D"),
            ("RAW_WEIGHT", "D"),
            ("CONTRIBUTION", "D"),
        )
        cols = [
            fits.Column(name=name, format=fmt, array=np.asarray(tbl[name]))
            for name, fmt in col_specs
        ]
        return fits.BinTableHDU.from_columns(cols, name="SUPERPIXELS")


def validate_superpixel_mode(
    mode: str, *, mission: str | None, dt_days: float, solver: str | None = None
) -> str:
    """Return the cleaned superpixel mode, raising ``ValueError`` if it cannot run here.

    ``"contained"`` needs TESS data (``mission`` of ``None`` or empty is accepted),
    a cadence ``dt_days`` of at most :data:`SUPERPIXEL_MAX_CADENCE_SEC` (20-s or
    2-min data), and the default L-BFGS solver (``solver="lp"`` is refused, with the
    wording shared with :func:`halophot.optimise.optimise_halo` and the command line).
    ``"none"`` is always accepted.
    """
    cleaned = str(mode).strip().lower()
    if cleaned not in SUPERPIXEL_MODES:
        raise ValueError(f"superpixels must be one of {SUPERPIXEL_MODES}, got {mode!r}.")
    if cleaned == "none":
        return "none"

    if mission is not None and str(mission).strip().upper() not in ("", "TESS"):
        raise ValueError(
            f"superpixels='contained' is only supported for TESS observations, got mission={mission!r}."
        )
    if solver == "lp":
        raise ValueError(lp_option_error(None, superpixels=cleaned))
    dt_sec = float(dt_days) * 86400.0
    if not np.isfinite(dt_sec) or dt_sec <= 0.0 or dt_sec > SUPERPIXEL_MAX_CADENCE_SEC:
        raise ValueError(
            f"superpixels='contained' supports TESS 20-s and 2-min cadences "
            f"(<= {SUPERPIXEL_MAX_CADENCE_SEC:.0f} s), got dt={dt_sec:.1f} s."
        )
    return "contained"


def resolve_ccd_row_origin(tpf_obj: Any | None) -> int | None:
    """Return the 1-based CCD row of stamp row 0 when available, else ``None``."""
    if tpf_obj is None:
        return None
    try:
        row_val = getattr(tpf_obj, "row", None)
    except (AttributeError, KeyError):
        row_val = None
    if (
        isinstance(row_val, int | np.integer)
        and not isinstance(row_val, bool)
        and int(row_val) >= 1
    ):
        return int(row_val)

    hdul = getattr(tpf_obj, "hdu", None)
    if hdul is None:
        return None
    headers: list[Any] = []
    if len(hdul) > 1:
        headers.append(hdul[1].header)
    if "APERTURE" in hdul:
        headers.append(hdul["APERTURE"].header)
    elif len(hdul) > 2:
        headers.append(hdul[2].header)
    if len(hdul) > 0:
        headers.append(hdul[0].header)

    for hdr in headers:
        if not hasattr(hdr, "get"):
            continue
        for key in ("2CRV5P", "2CRV4P", "CRVAL2P"):
            val = hdr.get(key)
            if val is None or isinstance(val, bool | np.bool_):
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fval) and fval >= 1.0:
                return int(round(fval))
    return None


def resolve_full_well_rate(
    tpf_obj: Any | None,
    p99_cal: np.ndarray,
    *,
    config_full_well: float | None = None,
) -> tuple[float, str]:
    """Resolve CCD full-well electron rate (e-/s) and its provenance label."""
    if config_full_well is not None:
        fw = float(config_full_well)
        if not np.isfinite(fw) or fw <= 0.0:
            raise ValueError(f"full_well_rate must be finite and > 0, got {config_full_well!r}.")
        return fw, "config"

    if tpf_obj is not None:
        hdul = getattr(tpf_obj, "hdu", None)
        if hdul is not None:
            for idx in (0, 1):
                if len(hdul) <= idx:
                    continue
                hdr = hdul[idx].header
                if hasattr(hdr, "get"):
                    val = hdr.get("FULLWELL")
                    if val is not None and not isinstance(val, bool | np.bool_):
                        try:
                            fval = float(val)
                        except (TypeError, ValueError):
                            fval = float("nan")
                        if np.isfinite(fval) and fval > 0.0:
                            return fval, "header"

    p99_arr = np.asarray(p99_cal, dtype=np.float64)
    plateau = p99_arr[np.isfinite(p99_arr) & (p99_arr >= TESS_SAT_RATE_E_PER_S)]
    if plateau.size >= MIN_PLATEAU_PIXELS:
        return float(np.median(plateau)), "measured_plateau"

    return DEFAULT_TESS_FULL_WELL_RATE_E_PER_S, "default_tess"


def _e1_column_bounds(
    p99_col: np.ndarray,
    *,
    sat_rate: float,
    low_rate: float,
) -> tuple[int, int, int, int, int, bool, bool, str]:
    """Apply fixed rule-E1 envelope expansion and edge-zone classification to one column."""
    ny = p99_col.shape[0]
    sat = np.isfinite(p99_col) & (p99_col >= sat_rate)
    rows = np.flatnonzero(sat)
    core_lo = int(rows[0])
    core_hi = int(rows[-1])
    padded = np.concatenate(([0], sat.astype(np.int8), [0]))
    n_runs = int(np.sum(np.diff(padded) == 1))

    def _walk(start: int, step: int) -> tuple[int, bool]:
        consec = 0
        r = start + step
        while 0 <= r < ny:
            val = p99_col[r]
            if not np.isfinite(val) or val < low_rate:
                consec += 1
                if consec >= E1_CONSECUTIVE_LOW_ROWS:
                    bound = int(np.clip(r + step * E1_MARGIN_ROWS, 0, ny - 1))
                    return bound, True
            else:
                consec = 0
            r += step
        return (ny - 1 if step > 0 else 0), False

    row_lo, found_lo = _walk(core_lo, -1)
    row_hi, found_hi = _walk(core_hi, +1)

    low_zone = p99_col[: min(EDGE_ZONE_ROWS, ny)]
    high_zone = p99_col[max(0, ny - EDGE_ZONE_ROWS) :]
    hot_lo = bool(np.any(np.isfinite(low_zone) & (low_zone > low_rate))) or (not found_lo)
    hot_hi = bool(np.any(np.isfinite(high_zone) & (high_zone > low_rate))) or (not found_hi)
    cls = "EDGE" if (hot_lo or hot_hi) else "CONTAINED"
    return row_lo, row_hi, core_lo, core_hi, n_runs, hot_lo, hot_hi, cls


def _outer_end_rows(lo: int, hi: int) -> np.ndarray:
    """Return sorted unique indices of the outer ``VALIDITY_END_ROWS`` rows at each end of ``[lo, hi]``."""
    return np.unique(
        np.concatenate(
            [
                np.arange(lo, min(lo + VALIDITY_END_ROWS, hi + 1), dtype=np.intp),
                np.arange(max(lo, hi + 1 - VALIDITY_END_ROWS), hi + 1, dtype=np.intp),
            ]
        )
    )


def _robust_median_and_mad(values: np.ndarray) -> tuple[float, float]:
    """Return ``(median, 1.4826 * MAD)`` over finite entries, or ``(nan, nan)`` when empty."""
    fin = values[np.isfinite(values)]
    if fin.size == 0:
        return float("nan"), float("nan")
    med = float(np.median(fin))
    mad = float(_GAUSS_MAD_SCALE * np.median(np.abs(fin - med)))
    return med, mad


def _contiguous_step_mask(times: np.ndarray, *, gap_tol: float = 0.25) -> np.ndarray:
    """Return boolean mask of length ``N - 1`` marking contiguous cadences within ``(1 + gap_tol) * dt_med``."""
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.size < 2:
        return np.zeros(0, dtype=bool)
    dt = np.diff(t_arr)
    pos = dt[np.isfinite(dt) & (dt > 0.0)]
    if pos.size == 0:
        return np.zeros(t_arr.size - 1, dtype=bool)
    dt_med = float(np.median(pos))
    return np.isfinite(dt) & (dt > 0.0) & (dt <= (1.0 + float(gap_tol)) * dt_med)


def _lag1_mad_sigma(series: np.ndarray, step_ok: np.ndarray) -> float:
    """Return lag-1 ``1.4826 * MAD / sqrt(2)`` over contiguous finite differences."""
    y = np.asarray(series, dtype=np.float64)
    if y.size < 2 or step_ok.size != y.size - 1:
        return float("nan")
    dy = np.diff(y)
    ok = step_ok & np.isfinite(dy)
    if not np.any(ok):
        return float("nan")
    d = dy[ok]
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    return float(_GAUSS_MAD_SCALE * mad / math.sqrt(2.0))


def _pos_corr_correlations(
    series: np.ndarray,
    pos_corr: np.ndarray | None,
    *,
    dt_days: float,
) -> tuple[float, float]:
    """Return ``(r_raw, r_hp)`` Pearson correlations against a pointing series."""
    if pos_corr is None:
        return float("nan"), float("nan")
    y = np.asarray(series, dtype=np.float64)
    p = np.asarray(pos_corr, dtype=np.float64)
    if y.shape != p.shape:
        return float("nan"), float("nan")
    ok = np.isfinite(y) & np.isfinite(p)
    if int(np.sum(ok)) < 3:
        return float("nan"), float("nan")
    yv = y[ok]
    pv = p[ok]
    if float(np.std(yv)) > 0.0 and float(np.std(pv)) > 0.0:
        r_raw = float(np.corrcoef(yv, pv)[0, 1])
    else:
        r_raw = float("nan")

    win = cadence_scaled_savgol_window(dt_days, window_days=0.5)
    if yv.size >= win:
        y_hp = yv - savgol_filter(yv, window_length=win, polyorder=2, mode="interp")
        p_hp = pv - savgol_filter(pv, window_length=win, polyorder=2, mode="interp")
    else:
        y_hp = np.diff(yv)
        p_hp = np.diff(pv)
    if y_hp.size >= 2 and float(np.std(y_hp)) > 0.0 and float(np.std(p_hp)) > 0.0:
        r_hp = float(np.corrcoef(y_hp, p_hp)[0, 1])
    else:
        r_hp = float("nan")
    return r_raw, r_hp


def _reconstruct_cal_and_sub(
    flux_slice: np.ndarray,
    bkg_slice: np.ndarray | None,
    *,
    bkgsub: bool,
    flux_scale: float,
    flux_bkg_scale: float,
    sky_fallback: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cal_rate, sub_rate)`` in ``float64`` e-/s for a slice without full-cube copies."""
    f = np.asarray(flux_slice, dtype=np.float64)
    if flux_scale != 1.0:
        f = f * float(flux_scale)
    if bkg_slice is not None:
        b = np.asarray(bkg_slice, dtype=np.float64)
        if flux_bkg_scale != 1.0:
            b = b * float(flux_bkg_scale)
        if bkgsub:
            sub = f
            cal = np.where(np.isfinite(b), sub + b, sub)
        else:
            cal = f
            sub = cal - b
    else:
        sub = f
        cal = sub + sky_fallback if sky_fallback != 0.0 else sub
    return cal, sub


def _eval_envelope_chunk(
    cal_col: np.ndarray,
    sub_col: np.ndarray,
    lo: int,
    hi: int,
    *,
    low_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate finite mask, unit sum, outer-row validity, and leak fraction on a column chunk."""
    ends = _outer_end_rows(lo, hi)
    sub_sl = sub_col[:, lo : hi + 1]
    cal_ends = cal_col[:, ends]
    all_fin = np.all(np.isfinite(sub_sl), axis=1) & np.all(np.isfinite(cal_ends), axis=1)
    unit_sum = np.where(all_fin, np.sum(sub_sl, axis=1), np.nan)
    end_max_cal = np.max(np.where(np.isfinite(cal_ends), cal_ends, np.inf), axis=1)
    valid_env = all_fin & (end_max_cal < low_rate)
    denom = np.where(np.abs(unit_sum) > 1e-12, unit_sum, np.nan)
    leak_env = np.sum(sub_col[:, ends], axis=1) / denom
    return all_fin, unit_sum, valid_env, leak_env


def build_superpixel_units(
    flux_view: np.ndarray,
    *,
    good_cadence_mask: np.ndarray,
    halo_pixel_mask: np.ndarray,
    tpf_obj: Any | None = None,
    flux_bkg_view: np.ndarray | None = None,
    flux_err_view: np.ndarray | None = None,
    flux_bkg_err_view: np.ndarray | None = None,
    smear_err_2d: np.ndarray | None = None,
    bkg_cov: BkgCovariance | None = None,
    bg_mask_2d: np.ndarray | None = None,
    bkg_order: int | None = None,
    shot_var_2d: np.ndarray | None = None,
    bkgsub: bool = True,
    dt_days: float = 120.0 / 86400.0,
    flux_scale: float = 1.0,
    flux_bkg_scale: float = 1.0,
    flux_err_scale: float = 1.0,
    flux_bkg_err_scale: float = 1.0,
    sky_level: float | None = None,
    full_well_rate: float | None = None,
    pos_corr1: np.ndarray | None = None,
    pos_corr2: np.ndarray | None = None,
    pixel_quality_2d: np.ndarray | None = None,
) -> tuple[SuperpixelReport, np.ndarray, np.ndarray, np.ndarray]:
    """Identify saturated columns, build E1 superpixels, validate cross-half, and budget errors."""
    # Deferred import avoids a circular dependency and keeps `import halophot.superpixels` light.
    from .lightcurve import compute_coherent_flux_err

    if tpf_obj is not None and not bkgsub and flux_bkg_view is None:
        raise ValueError(
            "superpixels='contained' requires background-subtracted FLUX (BKGSUB=True) "
            "or a non-zero FLUX_BKG column."
        )

    n_cad, ny, nx = flux_view.shape
    good_mask = np.asarray(good_cadence_mask, dtype=bool)
    if good_mask.shape != (n_cad,):
        raise ValueError(f"good_cadence_mask shape {good_mask.shape} does not match ({n_cad},).")
    good_idx = np.flatnonzero(good_mask)
    if good_idx.size == 0:
        raise ValueError("good_cadence_mask contains no valid cadences.")

    halo_in = np.asarray(halo_pixel_mask, dtype=bool)
    if halo_in.shape != (ny, nx):
        raise ValueError(f"halo_pixel_mask shape {halo_in.shape} does not match {(ny, nx)}.")

    sky_fallback = float(sky_level or 0.0) if flux_bkg_view is None else 0.0
    do_halves = good_idx.size >= 4
    half = good_idx.size // 2

    # Step A: stream row-by-row so peak RAM stays O(N_good * nx) without full-cube copies.
    p99_cal = np.full((ny, nx), np.nan, dtype=np.float64)
    med_sub = np.full((ny, nx), np.nan, dtype=np.float64)
    med_cal = np.full((ny, nx), np.nan, dtype=np.float64)
    p99_cal_h1 = np.full((ny, nx), np.nan, dtype=np.float64) if do_halves else None
    p99_cal_h2 = np.full((ny, nx), np.nan, dtype=np.float64) if do_halves else None

    for r in range(ny):
        f_row = flux_view[good_idx, r, :]
        b_row = flux_bkg_view[good_idx, r, :] if flux_bkg_view is not None else None
        cal_row, sub_row = _reconstruct_cal_and_sub(
            f_row,
            b_row,
            bkgsub=bkgsub,
            flux_scale=flux_scale,
            flux_bkg_scale=flux_bkg_scale,
            sky_fallback=sky_fallback,
        )
        fin_cal = np.any(np.isfinite(cal_row), axis=0)
        if np.any(fin_cal):
            p99_cal[r, fin_cal] = np.nanpercentile(cal_row[:, fin_cal], ENVELOPE_PERCENTILE, axis=0)
            med_cal[r, fin_cal] = np.nanmedian(cal_row[:, fin_cal], axis=0)
        fin_sub = np.any(np.isfinite(sub_row), axis=0)
        if np.any(fin_sub):
            med_sub[r, fin_sub] = np.nanmedian(sub_row[:, fin_sub], axis=0)
        if do_halves and p99_cal_h1 is not None and p99_cal_h2 is not None:
            cal_h1 = cal_row[:half]
            fin_h1 = np.any(np.isfinite(cal_h1), axis=0)
            if np.any(fin_h1):
                p99_cal_h1[r, fin_h1] = np.nanpercentile(
                    cal_h1[:, fin_h1], ENVELOPE_PERCENTILE, axis=0
                )
            cal_h2 = cal_row[half:]
            fin_h2 = np.any(np.isfinite(cal_h2), axis=0)
            if np.any(fin_h2):
                p99_cal_h2[r, fin_h2] = np.nanpercentile(
                    cal_h2[:, fin_h2], ENVELOPE_PERCENTILE, axis=0
                )

    stamp_flux_e_per_s = float(
        np.sum(np.where(np.isfinite(med_sub) & (med_sub > 0.0), med_sub, 0.0))
    )
    fw_rate, fw_source = resolve_full_well_rate(tpf_obj, p99_cal, config_full_well=full_well_rate)
    sat_rate = SAT_WELL_FRACTION * fw_rate
    low_rate = TRAIL_LOW_WELL_FRACTION * fw_rate
    ccd_row0 = resolve_ccd_row_origin(tpf_obj)

    # Resolve timestamps over good_idx for contiguous lag-1 scatter diagnostics.
    t_good: np.ndarray | None = None
    if tpf_obj is not None:
        try:
            tpf_time = getattr(tpf_obj, "time", None)
        except (AttributeError, KeyError):
            tpf_time = None
        if tpf_time is not None:
            t_all = np.asarray(getattr(tpf_time, "value", tpf_time), dtype=np.float64)
            if t_all.shape == (n_cad,):
                t_good = t_all[good_idx]
    if t_good is None:
        t_good = good_idx.astype(np.float64) * float(dt_days)
    step_ok_good = _contiguous_step_mask(t_good, gap_tol=0.25)

    pc1_good = (
        np.asarray(pos_corr1, dtype=np.float64)[good_idx]
        if (pos_corr1 is not None and np.shape(pos_corr1) == (n_cad,))
        else None
    )
    pc2_good = (
        np.asarray(pos_corr2, dtype=np.float64)[good_idx]
        if (pos_corr2 is not None and np.shape(pos_corr2) == (n_cad,))
        else None
    )

    dt_sec = max(float(dt_days) * 86400.0, 1.0)
    # Candidates are limited to the target's own saturated blob: the 8-connected component of
    # saturated pixels carrying the most flux. Disconnected saturated stars are not offered.
    sat_img = np.isfinite(p99_cal) & (p99_cal >= sat_rate)
    blob_labels, n_blobs = ndimage.label(sat_img, structure=np.ones((3, 3), dtype=int))
    target_blob = np.zeros_like(sat_img)
    if n_blobs >= 1:
        blob_flux = ndimage.sum(
            np.where(np.isfinite(med_sub), np.maximum(med_sub, 0.0), 0.0),
            blob_labels,
            index=np.arange(1, n_blobs + 1),
        )
        target_blob = blob_labels == (int(np.argmax(blob_flux)) + 1)
    sat_cols = [c for c in range(nx) if bool(np.any(target_blob[:, c]))]
    bad_pq_bits = np.uint16(0)
    if pixel_quality_2d is not None:
        from ._contract import PixelQuality

        bad_pq_bits = np.uint16(PixelQuality.SMEAR_UNRESOLVED | PixelQuality.SOURCE_MASK)

    units: list[SuperpixelUnit] = []
    multi_run_cols: list[int] = []
    any_offered_invalid = np.zeros(good_idx.size, dtype=bool)
    any_offered_nonfin = np.zeros(good_idx.size, dtype=bool)
    updated_halo_mask = halo_in.copy()
    has_bg_mask = bg_mask_2d is not None and bool(np.any(bg_mask_2d))
    eff_bg_mask = bg_mask_2d if has_bg_mask else None
    eff_bkgsub_for_bkg_err = bool(bkgsub or (flux_bkg_view is not None))

    # Steps B, C, D, E per saturated column in ascending order.
    for col in sat_cols:
        row_lo, row_hi, core_lo, core_hi, n_runs, hot_lo, hot_hi, cls_full = _e1_column_bounds(
            p99_cal[:, col], sat_rate=sat_rate, low_rate=low_rate
        )
        if do_halves and p99_cal_h1 is not None and p99_cal_h2 is not None:
            col_h1 = p99_cal_h1[:, col]
            if bool(np.any(np.isfinite(col_h1) & (col_h1 >= sat_rate))):
                lo1, hi1, _, _, _, _, _, cls1 = _e1_column_bounds(
                    col_h1, sat_rate=sat_rate, low_rate=low_rate
                )
            else:
                # Not saturated in this half: non-stationary, so it cannot be validated.
                lo1, hi1, cls1 = row_lo, row_hi, "EDGE"

            col_h2 = p99_cal_h2[:, col]
            if bool(np.any(np.isfinite(col_h2) & (col_h2 >= sat_rate))):
                lo2, hi2, _, _, _, _, _, cls2 = _e1_column_bounds(
                    col_h2, sat_rate=sat_rate, low_rate=low_rate
                )
            else:
                lo2, hi2, cls2 = row_lo, row_hi, "EDGE"
        else:
            lo1, hi1, cls1 = row_lo, row_hi, cls_full
            lo2, hi2, cls2 = row_lo, row_hi, cls_full

        cls = (
            "CONTAINED"
            if (cls_full == "CONTAINED" and cls1 == "CONTAINED" and cls2 == "CONTAINED")
            else "EDGE"
        )
        reaches_ccd_edge = False
        if ccd_row0 is not None:
            touches_low_ccd = (ccd_row0 <= 1) and (hot_lo or row_lo == 0)
            touches_high_ccd = (ccd_row0 + ny - 1 >= TESS_CCD_ROWS) and (hot_hi or row_hi == ny - 1)
            reaches_ccd_edge = bool(touches_low_ccd or touches_high_ccd)
        if reaches_ccd_edge:
            cls = "EDGE"

        # Stream column time series in bounded chunks over good_idx.
        n_good = good_idx.size
        all_fin_full = np.zeros(n_good, dtype=bool)
        unit_sum_full = np.full(n_good, np.nan, dtype=np.float64)
        valid_full = np.zeros(n_good, dtype=bool)
        leak_full = np.full(n_good, np.nan, dtype=np.float64)
        valid_oos = np.zeros(n_good, dtype=bool)
        leak_oos = np.full(n_good, np.nan, dtype=np.float64)

        for start in range(0, n_good, _STREAM_CHUNK_CADENCES):
            stop = min(start + _STREAM_CHUNK_CADENCES, n_good)
            idx_c = good_idx[start:stop]
            f_col = flux_view[idx_c, :, col]
            b_col = flux_bkg_view[idx_c, :, col] if flux_bkg_view is not None else None
            cal_c, sub_c = _reconstruct_cal_and_sub(
                f_col,
                b_col,
                bkgsub=bkgsub,
                flux_scale=flux_scale,
                flux_bkg_scale=flux_bkg_scale,
                sky_fallback=sky_fallback,
            )
            af, us, vf, lf = _eval_envelope_chunk(cal_c, sub_c, row_lo, row_hi, low_rate=low_rate)
            all_fin_full[start:stop] = af
            unit_sum_full[start:stop] = us
            valid_full[start:stop] = vf
            leak_full[start:stop] = lf

            if do_halves:
                if start < half:
                    h1_end = min(stop, half) - start
                    _, _, v_o1, l_o1 = _eval_envelope_chunk(
                        cal_c[:h1_end], sub_c[:h1_end], lo2, hi2, low_rate=low_rate
                    )
                    valid_oos[start : start + h1_end] = v_o1
                    leak_oos[start : start + h1_end] = l_o1
                if stop > half:
                    h2_beg = max(start, half) - start
                    _, _, v_o2, l_o2 = _eval_envelope_chunk(
                        cal_c[h2_beg:], sub_c[h2_beg:], lo1, hi1, low_rate=low_rate
                    )
                    valid_oos[start + h2_beg : stop] = v_o2
                    leak_oos[start + h2_beg : stop] = l_o2
            else:
                valid_oos[start:stop] = vf
                leak_oos[start:stop] = lf

        valid_combined = valid_full & valid_oos
        finite_frac = float(np.mean(all_fin_full))
        valid_frac = float(np.mean(valid_combined))
        oos_valid_frac = float(np.mean(valid_oos))
        leak_med, leak_mad = _robust_median_and_mad(leak_full[valid_full])
        oos_leak_med, oos_leak_mad = _robust_median_and_mad(leak_oos[valid_oos])

        fin_vals = unit_sum_full[all_fin_full]
        mean_flux = float(np.mean(fin_vals)) if fin_vals.size > 0 else float("nan")

        # Step C: offering / dropping rules in strict priority order.
        if reaches_ccd_edge:
            offered = False
            drop_reason = "ccd_edge"
        elif cls != "CONTAINED":
            offered = False
            drop_reason = "edge"
        elif n_runs > 1:
            offered = False
            drop_reason = "multiple_runs"
            multi_run_cols.append(col)
        elif pixel_quality_2d is not None and bool(
            np.any((np.asarray(pixel_quality_2d)[row_lo : row_hi + 1, col] & bad_pq_bits) != 0)
        ):
            offered = False
            drop_reason = "pixel_quality"
        elif finite_frac < MIN_FINITE_CADENCE_FRACTION:
            offered = False
            drop_reason = "too_few_finite_cadences"
        elif (1.0 - valid_frac) > MAX_INVALID_CADENCE_FRACTION:
            offered = False
            drop_reason = "invalid_cadence_fraction"
        elif not np.isfinite(mean_flux) or mean_flux <= 0.0:
            offered = False
            drop_reason = "non_positive_flux"
        else:
            offered = True
            drop_reason = ""

        # Step D: update halo pixel mask & cadence drop masks for offered units only.
        if offered:
            updated_halo_mask[:, col] = False
            any_offered_nonfin |= ~all_fin_full
            any_offered_invalid |= (~valid_combined) & all_fin_full

        # Step E: per-unit error budget and high-frequency / pointing diagnostics.
        n_rows = row_hi - row_lo + 1
        denom = (
            max(abs(mean_flux), 1e-30)
            if (np.isfinite(mean_flux) and abs(mean_flux) > 1e-30)
            else 1.0
        )
        wm_u = np.zeros((ny, nx), dtype=np.float64)
        wm_u[row_lo : row_hi + 1, col] = 1.0

        if flux_err_view is not None:
            err_phot = compute_coherent_flux_err(
                wm_u,
                flux_err=flux_err_view,
                flux=flux_view,
                smear_err=None,
                bkg_cov=None,
                flux_bkg_err=None,
                shot_var=shot_var_2d,
                bkgsub=bkgsub,
                bkg_order=None,
                norm_factor=denom,
                flux_scale=flux_scale,
                flux_err_scale=flux_err_scale,
            )
            ep_good = err_phot[good_idx]
            photon_err_rel = (
                float(np.nanmedian(ep_good)) if np.any(np.isfinite(ep_good)) else float("nan")
            )
        elif shot_var_2d is not None:
            sv_sl = shot_var_2d[row_lo : row_hi + 1, col]
            sv_sum = float(np.sum(np.where(np.isfinite(sv_sl) & (sv_sl > 0.0), sv_sl, 0.0)))
            if sv_sum > 0.0:
                photon_err_rel = math.sqrt(sv_sum) / denom
            else:
                cal_sl = med_cal[row_lo : row_hi + 1, col]
                cal_pos = np.where(np.isfinite(cal_sl) & (cal_sl > 0.0), cal_sl, 0.0)
                photon_err_rel = math.sqrt(float(np.sum(cal_pos)) / dt_sec) / denom
        else:
            cal_sl = med_cal[row_lo : row_hi + 1, col]
            cal_pos = np.where(np.isfinite(cal_sl) & (cal_sl > 0.0), cal_sl, 0.0)
            photon_err_rel = math.sqrt(float(np.sum(cal_pos)) / dt_sec) / denom

        if bkg_cov is not None or flux_bkg_err_view is not None:
            err_bkg = compute_coherent_flux_err(
                wm_u,
                flux_err=None,
                flux=flux_view,
                smear_err=None,
                bkg_cov=bkg_cov,
                flux_bkg_err=flux_bkg_err_view,
                bg_mask=eff_bg_mask,
                shot_var=None,
                bkgsub=eff_bkgsub_for_bkg_err,
                bkg_order=bkg_order,
                norm_factor=denom,
                flux_scale=flux_scale,
                flux_bkg_err_scale=flux_bkg_err_scale,
            )
            eb_good = err_bkg[good_idx]
            bkg_err_rel = float(np.nanmedian(eb_good)) if np.any(np.isfinite(eb_good)) else 0.0
        else:
            bkg_err_rel = 0.0

        if smear_err_2d is not None:
            err_smear = compute_coherent_flux_err(
                wm_u,
                flux_err=None,
                flux=flux_view,
                smear_err=smear_err_2d,
                bkg_cov=None,
                flux_bkg_err=None,
                shot_var=None,
                bkgsub=bkgsub,
                bkg_order=bkg_order,
                norm_factor=denom,
                flux_scale=flux_scale,
            )
            es_good = err_smear[good_idx]
            smear_err_rel = float(np.nanmedian(es_good)) if np.any(np.isfinite(es_good)) else 0.0
        else:
            smear_err_rel = 0.0

        if flux_err_view is not None:
            err_tot = compute_coherent_flux_err(
                wm_u,
                flux_err=flux_err_view,
                flux=flux_view,
                smear_err=smear_err_2d,
                bkg_cov=bkg_cov,
                flux_bkg_err=flux_bkg_err_view,
                bg_mask=eff_bg_mask,
                shot_var=shot_var_2d,
                bkgsub=bkgsub,
                bkg_order=bkg_order,
                norm_factor=denom,
                flux_scale=flux_scale,
                flux_err_scale=flux_err_scale,
                flux_bkg_err_scale=flux_bkg_err_scale,
            )
            et_good = err_tot[good_idx]
            total_model_err_rel = (
                float(np.nanmedian(et_good))
                if np.any(np.isfinite(et_good))
                else math.hypot(photon_err_rel, bkg_err_rel, smear_err_rel)
            )
        else:
            total_model_err_rel = math.hypot(photon_err_rel, bkg_err_rel, smear_err_rel)

        y_u = unit_sum_full / denom
        sigma_hf_rel = _lag1_mad_sigma(y_u, step_ok_good)
        sigma_hf_over_photon = (
            float(sigma_hf_rel / photon_err_rel)
            if (np.isfinite(sigma_hf_rel) and np.isfinite(photon_err_rel) and photon_err_rel > 0.0)
            else float("nan")
        )
        pc1_r_raw, pc1_r_hp = _pos_corr_correlations(y_u, pc1_good, dt_days=dt_days)
        pc2_r_raw, pc2_r_hp = _pos_corr_correlations(y_u, pc2_good, dt_days=dt_days)

        flux_frac = (
            float(mean_flux / stamp_flux_e_per_s)
            if (np.isfinite(mean_flux) and stamp_flux_e_per_s > 0.0)
            else 0.0
        )

        units.append(
            SuperpixelUnit(
                col=int(col),
                row_lo=int(row_lo),
                row_hi=int(row_hi),
                core_lo=int(core_lo),
                core_hi=int(core_hi),
                n_rows=int(n_rows),
                n_runs=int(n_runs),
                classification=cls,
                reaches_ccd_edge=reaches_ccd_edge,
                offered=offered,
                drop_reason=drop_reason,
                mean_flux_e_per_s=mean_flux,
                flux_fraction=flux_frac,
                valid_cadence_fraction=valid_frac,
                oos_valid_cadence_fraction=oos_valid_frac,
                leak_fraction_median=leak_med,
                leak_fraction_mad=leak_mad,
                oos_leak_fraction_median=oos_leak_med,
                oos_leak_fraction_mad=oos_leak_mad,
                photon_err_rel=photon_err_rel,
                bkg_err_rel=bkg_err_rel,
                smear_err_rel=smear_err_rel,
                total_model_err_rel=total_model_err_rel,
                sigma_hf_rel=sigma_hf_rel,
                sigma_hf_over_photon=sigma_hf_over_photon,
                pos_corr1_r_raw=pc1_r_raw,
                pos_corr2_r_raw=pc2_r_raw,
                pos_corr1_r_hp=pc1_r_hp,
                pos_corr2_r_hp=pc2_r_hp,
            )
        )

    if multi_run_cols:
        warnings.warn(
            f"Skipping saturated column(s) {multi_run_cols} with multiple saturated runs.",
            UserWarning,
            stacklevel=2,
        )

    sp_invalid_cad = np.zeros(n_cad, dtype=bool)
    sp_glitch_cad = np.zeros(n_cad, dtype=bool)
    n_contained_offered = sum(1 for u in units if u.offered)
    if n_contained_offered > 0:
        sp_glitch_cad[good_idx[any_offered_nonfin]] = True
        sp_invalid_cad[good_idx[any_offered_invalid & ~any_offered_nonfin]] = True

    n_contained_dropped = sum(1 for u in units if u.classification == "CONTAINED" and not u.offered)
    n_edge_cols = sum(1 for u in units if u.classification == "EDGE")
    n_ccd_edge_cols = sum(1 for u in units if u.reaches_ccd_edge)

    contained_flux_fraction = float(sum(max(u.flux_fraction, 0.0) for u in units if u.offered))
    edge_flux_fraction = float(
        sum(max(u.flux_fraction, 0.0) for u in units if u.classification == "EDGE")
    )
    halo_flux_sum = float(
        np.sum(np.where(updated_halo_mask & np.isfinite(med_sub) & (med_sub > 0.0), med_sub, 0.0))
    )
    halo_flux_fraction = halo_flux_sum / stamp_flux_e_per_s if stamp_flux_e_per_s > 0.0 else 0.0

    report = SuperpixelReport(
        mode="contained",
        full_well_rate_e_per_s=fw_rate,
        full_well_source=fw_source,
        sat_rate_e_per_s=sat_rate,
        low_rate_e_per_s=low_rate,
        ccd_row0=ccd_row0,
        units=tuple(units),
        n_saturated_cols=len(units),
        n_contained_offered=n_contained_offered,
        n_contained_dropped=n_contained_dropped,
        n_edge_cols=n_edge_cols,
        n_ccd_edge_cols=n_ccd_edge_cols,
        n_halo_pixels=int(np.sum(updated_halo_mask)),
        n_good_cadences_before=int(good_idx.size),
        n_invalid_cadences_dropped=int(np.sum(sp_invalid_cad)),
        n_glitch_cadences_dropped=int(np.sum(sp_glitch_cad)),
        stamp_flux_e_per_s=stamp_flux_e_per_s,
        contained_flux_fraction=contained_flux_fraction,
        edge_flux_fraction=edge_flux_fraction,
        halo_flux_fraction=halo_flux_fraction,
    )
    return report, updated_halo_mask, sp_invalid_cad, sp_glitch_cad


def extract_offered_unit_series(
    flux_view: np.ndarray,
    units: tuple[SuperpixelUnit, ...],
    act_idx: np.ndarray,
    *,
    flux_bkg_view: np.ndarray | None = None,
    bkgsub: bool = True,
    flux_scale: float = 1.0,
    flux_bkg_scale: float = 1.0,
    chunk_cadences: int = 8192,
) -> np.ndarray:
    """Stream background-subtracted column sums ``(K, len(act_idx))`` for offered units."""
    offered = sorted((u for u in units if u.offered), key=lambda item: item.col)
    idx_arr = np.asarray(act_idx, dtype=np.intp)
    n_act = idx_arr.size
    out = np.empty((len(offered), n_act), dtype=np.float64)
    if not offered or n_act == 0:
        return out

    step = max(1, int(chunk_cadences))
    for k, unit in enumerate(offered):
        r_slice = slice(unit.row_lo, unit.row_hi + 1)
        col = unit.col
        for start in range(0, n_act, step):
            stop = min(start + step, n_act)
            cads = idx_arr[start:stop]
            f_ch = np.asarray(flux_view[cads, r_slice, col], dtype=np.float64)
            if flux_scale != 1.0:
                f_ch = f_ch * float(flux_scale)
            if not bkgsub and flux_bkg_view is not None:
                b_ch = np.asarray(flux_bkg_view[cads, r_slice, col], dtype=np.float64)
                if flux_bkg_scale != 1.0:
                    b_ch = b_ch * float(flux_bkg_scale)
                f_ch = f_ch - b_ch
            out[k, start:stop] = np.sum(f_ch, axis=1)
    return out


def solve_in_contribution_space(
    design_active: np.ndarray,
    times_active: np.ndarray,
    *,
    w_init_phys: np.ndarray | None = None,
    config: OptimConfig | None = None,
) -> tuple[HaloFitResult, np.ndarray]:
    """Run ``optimise_halo`` in row-normalized contribution space with matched Charbonnier ``eps_eff``."""
    p_mat = np.asarray(design_active, dtype=np.float64)
    if p_mat.ndim != 2 or p_mat.shape[0] < 1 or p_mat.shape[1] < 2:
        raise ValueError(
            f"design_active must be 2D (K + M, N_act) with >= 1 feature and >= 2 cadences, "
            f"got shape {p_mat.shape}."
        )
    if not np.all(np.isfinite(p_mat)):
        raise ValueError("design_active contains non-finite values.")
    t_arr = np.asarray(times_active, dtype=np.float64)
    if t_arr.shape != (p_mat.shape[1],):
        raise ValueError(f"times_active shape {t_arr.shape} does not match ({p_mat.shape[1]},).")

    p_bar = np.mean(p_mat, axis=1)
    p_rms = np.sqrt(np.mean(np.square(p_mat), axis=1))
    scales = np.where(p_bar > 0.0, p_bar, np.maximum(p_rms, 1e-12))
    q_mat = p_mat / scales[:, None]

    cfg = config or OptimConfig()
    pos = np.diff(t_arr)
    pos = pos[pos > 0.0]
    dt_nom = float(np.median(pos)) if pos.size > 0 else (1.0 / 48.0)
    obj_name, _ = resolve_objective(cfg.objective)

    eps_phys = _compute_charbonnier_eps_eff(
        p_mat,
        t_arr,
        dt_nom,
        obj_name=obj_name,
        lag=int(cfg.lag),
        epsilon=float(cfg.epsilon),
        gap_tol=float(cfg.gap_tol),
    )
    eps_q1 = _compute_charbonnier_eps_eff(
        q_mat,
        t_arr,
        dt_nom,
        obj_name=obj_name,
        lag=int(cfg.lag),
        epsilon=1.0,
        gap_tol=float(cfg.gap_tol),
    )
    epsilon_adj = (
        float(eps_phys / max(eps_q1, 1e-30))
        if (eps_phys > 0.0 and eps_q1 > 0.0)
        else float(cfg.epsilon)
    )

    theta_init: np.ndarray | None = None
    if w_init_phys is not None:
        w_arr = np.asarray(w_init_phys, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape != (p_mat.shape[0],):
            raise ValueError(f"w_init_phys must have shape ({p_mat.shape[0]},), got {w_arr.shape}.")
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError("w_init_phys must be finite and non-negative.")
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0.0:
            raise ValueError("w_init_phys must have a positive sum.")
        ws = w_arr * scales
        ws_sum = float(np.sum(ws))
        if ws_sum <= 0.0:
            raise ValueError("Scaled initial weights must have a positive sum.")
        theta_init = ws / ws_sum

    fit_q = optimise_halo(
        q_mat,
        t_arr,
        w_init=theta_init,
        config=dataclasses.replace(cfg, epsilon=epsilon_adj),
    )

    w_q = np.asarray(fit_q.weights, dtype=np.float64)
    unnorm = w_q / scales
    u_sum = float(np.sum(unnorm))
    w_raw = unnorm / u_sum if (np.isfinite(u_sum) and u_sum > 0.0) else np.full_like(w_q, np.nan)
    raw_flux = w_raw @ p_mat
    inliers = np.asarray(fit_q.inlier_mask, dtype=bool)
    norm_denom = float(np.mean(raw_flux[inliers])) if np.any(inliers) else float(np.mean(raw_flux))
    norm_flux = raw_flux / (
        norm_denom if (np.isfinite(norm_denom) and abs(norm_denom) > 1e-30) else 1.0
    )

    pos_bar = np.maximum(p_bar, 0.0)
    c_denom = float(np.dot(w_raw, pos_bar))
    contrib = (
        (w_raw * pos_bar) / c_denom if (np.isfinite(c_denom) and c_denom > 0.0) else w_q.copy()
    )

    if fit_q.jackknife_weights is not None:
        jk_q = np.asarray(fit_q.jackknife_weights, dtype=np.float64)
        jk_phys = np.full_like(jk_q, np.nan, dtype=np.float64)
        for b in range(jk_q.shape[0]):
            row_q = jk_q[b]
            if np.all(np.isfinite(row_q)):
                u_r = row_q / scales
                s_u = float(np.sum(u_r))
                if np.isfinite(s_u) and s_u > 0.0:
                    jk_phys[b] = u_r / s_u
        valid_rows = np.all(np.isfinite(jk_phys), axis=1)
        b_valid = jk_phys[valid_rows]
        b_eff = b_valid.shape[0]
        if b_eff >= 2:
            mean_jk = np.mean(b_valid, axis=0)
            w_std: np.ndarray | None = np.sqrt(
                ((b_eff - 1.0) / float(b_eff)) * np.sum(np.square(b_valid - mean_jk), axis=0)
            )
        else:
            w_std = np.full(w_raw.shape, np.nan, dtype=np.float64)
    else:
        jk_phys = None
        w_std = fit_q.weight_std

    fit_phys = dataclasses.replace(
        fit_q,
        weights=w_raw,
        raw_flux=raw_flux,
        norm_flux=norm_flux,
        weight_std=w_std,
        jackknife_weights=jk_phys,
    )
    return fit_phys, contrib


def finalize_superpixel_report(
    report: SuperpixelReport,
    *,
    design_active: np.ndarray,
    times_active: np.ndarray,
    raw_weights: np.ndarray,
    contributions: np.ndarray,
    lc_flux_norm: np.ndarray,
    lc_flux_err_rel: np.ndarray,
    act_idx: np.ndarray,
    n_halo_pixels: int,
    halo_med_flux_sum_e_per_s: float,
    optim_config: OptimConfig,
    pos_corr1: np.ndarray | None = None,
    pos_corr2: np.ndarray | None = None,
    dt_days: float = 120.0 / 86400.0,
) -> SuperpixelReport:
    """Attach solver weights, flux shares, scatter factor, pointing correlations, and OOS scatter."""
    offered_cols = [u.col for u in sorted(report.units, key=lambda item: item.col) if u.offered]
    k_units = len(offered_cols)
    col_to_k = {col: idx for idx, col in enumerate(offered_cols)}

    w_arr = np.asarray(raw_weights, dtype=np.float64)
    c_arr = np.asarray(contributions, dtype=np.float64)

    updated_units: list[SuperpixelUnit] = []
    for unit in sorted(report.units, key=lambda item: item.col):
        if unit.offered and unit.col in col_to_k:
            k_idx = col_to_k[unit.col]
            updated_units.append(
                dataclasses.replace(
                    unit,
                    raw_weight=float(w_arr[k_idx]),
                    flux_contribution=float(c_arr[k_idx]),
                )
            )
        else:
            updated_units.append(dataclasses.replace(unit, raw_weight=0.0, flux_contribution=0.0))

    halo_flux_fraction = (
        float(halo_med_flux_sum_e_per_s) / max(report.stamp_flux_e_per_s, 1e-30)
        if report.stamp_flux_e_per_s > 0.0
        else 0.0
    )
    contained_weight_contribution = float(np.sum(c_arr[:k_units])) if k_units > 0 else 0.0
    halo_weight_contribution = float(np.sum(c_arr[k_units:])) if c_arr.size > k_units else 0.0

    idx_arr = np.asarray(act_idx, dtype=np.intp)
    t_act = np.asarray(times_active, dtype=np.float64)
    y_act = np.asarray(lc_flux_norm, dtype=np.float64)[idx_arr]
    err_act = np.asarray(lc_flux_err_rel, dtype=np.float64)[idx_arr]

    step_ok_act = _contiguous_step_mask(t_act, gap_tol=0.25)
    lc_sigma_hf_rel = _lag1_mad_sigma(y_act, step_ok_act)
    lc_model_err_rel = (
        float(np.nanmedian(err_act)) if np.any(np.isfinite(err_act)) else float("nan")
    )
    scatter_factor = (
        float(lc_sigma_hf_rel / lc_model_err_rel)
        if (
            np.isfinite(lc_sigma_hf_rel)
            and np.isfinite(lc_model_err_rel)
            and lc_model_err_rel > 0.0
        )
        else float("nan")
    )

    n_full = int(np.asarray(lc_flux_norm).shape[0])
    pc1_act = (
        np.asarray(pos_corr1, dtype=np.float64)[idx_arr]
        if (pos_corr1 is not None and np.shape(pos_corr1) == (n_full,))
        else None
    )
    pc2_act = (
        np.asarray(pos_corr2, dtype=np.float64)[idx_arr]
        if (pos_corr2 is not None and np.shape(pos_corr2) == (n_full,))
        else None
    )
    pc1_r_raw, pc1_r_hp = _pos_corr_correlations(y_act, pc1_act, dt_days=dt_days)
    pc2_r_raw, pc2_r_hp = _pos_corr_correlations(y_act, pc2_act, dt_days=dt_days)

    oos12 = float("nan")
    oos21 = float("nan")
    if k_units >= 1 and t_act.size >= 20:
        mid = t_act.size // 2
        oos_cfg = dataclasses.replace(optim_config, compute_uncertainty=False, sigclip=False)
        fit1, _ = solve_in_contribution_space(design_active[:, :mid], t_act[:mid], config=oos_cfg)
        raw2 = fit1.weights @ design_active[:, mid:]
        m2 = float(np.mean(raw2))
        y2 = raw2 / (m2 if (np.isfinite(m2) and abs(m2) > 1e-30) else 1.0)
        oos12 = _lag1_mad_sigma(y2, _contiguous_step_mask(t_act[mid:], gap_tol=0.25))

        fit2, _ = solve_in_contribution_space(design_active[:, mid:], t_act[mid:], config=oos_cfg)
        raw1 = fit2.weights @ design_active[:, :mid]
        m1 = float(np.mean(raw1))
        y1 = raw1 / (m1 if (np.isfinite(m1) and abs(m1) > 1e-30) else 1.0)
        oos21 = _lag1_mad_sigma(y1, _contiguous_step_mask(t_act[:mid], gap_tol=0.25))

    return dataclasses.replace(
        report,
        units=tuple(updated_units),
        n_halo_pixels=int(n_halo_pixels),
        halo_flux_fraction=halo_flux_fraction,
        contained_weight_contribution=contained_weight_contribution,
        halo_weight_contribution=halo_weight_contribution,
        lc_sigma_hf_rel=lc_sigma_hf_rel,
        lc_model_err_rel=lc_model_err_rel,
        scatter_factor=scatter_factor,
        half1_to_half2_oos_sigma_hf_rel=oos12,
        half2_to_half1_oos_sigma_hf_rel=oos21,
        lc_pos_corr1_r_raw=pc1_r_raw,
        lc_pos_corr2_r_raw=pc2_r_raw,
        lc_pos_corr1_r_hp=pc1_r_hp,
        lc_pos_corr2_r_hp=pc2_r_hp,
    )


def compare_binned_fast_vs_2min_units(
    fast_times_btjd: np.ndarray,
    fast_unit_flux_e_per_s: np.ndarray,
    slow_times_btjd: np.ndarray,
    slow_unit_flux_e_per_s: np.ndarray,
    *,
    fast_dt_sec: float = 20.0,
    slow_dt_sec: float = 120.0,
    sub_exposures_per_slow: int = 6,
    match_tol_sec: float = 2.0,
) -> dict[str, np.ndarray]:
    """Compare 20-s unit fluxes averaged onto 2-min cadences against native 2-min unit fluxes."""
    t_fast = np.asarray(fast_times_btjd, dtype=np.float64)
    f_fast = np.asarray(fast_unit_flux_e_per_s, dtype=np.float64)
    t_slow = np.asarray(slow_times_btjd, dtype=np.float64)
    f_slow = np.asarray(slow_unit_flux_e_per_s, dtype=np.float64)

    if t_fast.ndim != 1 or t_slow.ndim != 1:
        raise ValueError("fast_times_btjd and slow_times_btjd must be 1D arrays.")
    if f_fast.ndim != 2 or f_slow.ndim != 2:
        raise ValueError("fast_unit_flux_e_per_s and slow_unit_flux_e_per_s must be 2D (K, N).")
    if f_fast.shape[1] != t_fast.shape[0] or f_slow.shape[1] != t_slow.shape[0]:
        raise ValueError("Unit flux time axis length must match its timestamps.")
    if f_fast.shape[0] != f_slow.shape[0]:
        raise ValueError(
            f"Unit count mismatch: fast has {f_fast.shape[0]}, slow has {f_slow.shape[0]}."
        )
    if float(fast_dt_sec) <= 0.0 or float(slow_dt_sec) <= 0.0 or int(sub_exposures_per_slow) < 1:
        raise ValueError("Cadence durations and sub_exposures_per_slow must be positive.")

    k_units = f_fast.shape[0]
    fast_ok = np.isfinite(t_fast) & np.all(np.isfinite(f_fast), axis=0)
    tf = t_fast[fast_ok]
    ff = f_fast[:, fast_ok]
    order_f = np.argsort(tf)
    tf = tf[order_f]
    ff = ff[:, order_f]

    slow_ok = np.isfinite(t_slow) & np.all(np.isfinite(f_slow), axis=0)
    ts_all = t_slow[slow_ok]
    fs_all = f_slow[:, slow_ok]
    order_s = np.argsort(ts_all)
    ts_all = ts_all[order_s]
    fs_all = fs_all[:, order_s]

    half_win_days = (0.5 * float(slow_dt_sec) + float(match_tol_sec)) / 86400.0
    n_sub = int(sub_exposures_per_slow)
    lo_idx = np.searchsorted(tf, ts_all - half_win_days, side="left")
    hi_idx = np.searchsorted(tf, ts_all + half_win_days, side="right")
    matched = np.flatnonzero((hi_idx - lo_idx) == n_sub)
    n_matched = int(matched.size)

    if n_matched == 0:
        nan_k = np.full(k_units, np.nan, dtype=np.float64)
        return {
            "n_matched": np.asarray(0, dtype=np.int64),
            "mean_flux_e_per_s": nan_k.copy(),
            "mean_diff_over_mean": nan_k.copy(),
            "rms_diff_over_mean": nan_k.copy(),
            "photon_noise_rel": nan_k.copy(),
            "rms_diff_over_photon_noise": nan_k.copy(),
            "sigma_hf_2min_rel": nan_k.copy(),
            "rms_diff_over_sigma_hf": nan_k.copy(),
        }

    binned_20s = np.empty((k_units, n_matched), dtype=np.float64)
    slow_matched = fs_all[:, matched]
    t_matched = ts_all[matched]
    for j, m_idx in enumerate(matched):
        binned_20s[:, j] = np.mean(ff[:, lo_idx[m_idx] : hi_idx[m_idx]], axis=1)

    mean_flux = np.mean(slow_matched, axis=1)
    denom = np.where(np.abs(mean_flux) > 1e-30, mean_flux, np.nan)
    diff = slow_matched - binned_20s
    mean_diff_over_mean = np.mean(diff, axis=1) / denom
    rms_diff_over_mean = np.std(diff, axis=1) / denom
    photon_noise_rel = 1.0 / np.sqrt(np.maximum(mean_flux, 1.0) * float(slow_dt_sec))
    rms_diff_over_photon_noise = rms_diff_over_mean / photon_noise_rel

    step_ok = _contiguous_step_mask(t_matched, gap_tol=0.25)
    sigma_hf = np.array(
        [_lag1_mad_sigma(slow_matched[k] / denom[k], step_ok) for k in range(k_units)],
        dtype=np.float64,
    )
    rms_diff_over_sigma_hf = rms_diff_over_mean / np.where(
        np.isfinite(sigma_hf) & (sigma_hf > 0.0), sigma_hf, np.nan
    )

    return {
        "n_matched": np.asarray(n_matched, dtype=np.int64),
        "mean_flux_e_per_s": mean_flux,
        "mean_diff_over_mean": mean_diff_over_mean,
        "rms_diff_over_mean": rms_diff_over_mean,
        "photon_noise_rel": photon_noise_rel,
        "rms_diff_over_photon_noise": rms_diff_over_photon_noise,
        "sigma_hf_2min_rel": sigma_hf,
        "rms_diff_over_sigma_hf": rms_diff_over_sigma_hf,
    }
