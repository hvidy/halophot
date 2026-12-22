"""Command-line entry point for ``halo``."""

from __future__ import annotations

import warnings
from argparse import ArgumentParser, BooleanOptionalAction
from collections.abc import Sequence
from os.path import exists, join
from time import time as clock

import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from lightkurve.targetpixelfile import TargetPixelFile
from scipy.signal import savgol_filter

from ._contract import resolve_cache_dir
from .config import SUPERPIXEL_MODES
from .halo_tools import (
    diff_1,
    do_lc,
    get_annulus,
    plot_all,
    print_time,
    read_tpf,
    remove_stars,
    stitch,
    translate_greek,
)
from .lightcurve import extract_halo_lightcurve
from .lp import lp_option_error
from .optimise import OptimConfig, cadence_scaled_savgol_window
from .tpf import estimate_target_mag


def _parse_float_array(text: str) -> np.ndarray:
    stripped = text.strip().strip("[]").strip()
    if not stripped:
        raise ValueError("Expected one or more comma-separated float values.")
    return np.asarray([float(tok.strip()) for tok in stripped.split(",")], dtype=np.float64)


def _parse_int_array(text: str) -> list[int]:
    stripped = text.strip().strip("[]").strip()
    if not stripped:
        raise ValueError("Expected one or more comma-separated integer cadence indices.")
    return [int(tok.strip()) for tok in stripped.split(",")]


def _resolve_split_indices(
    ts: Table,
    *,
    split_times: np.ndarray | None,
    split_cadences: list[int] | None,
    campaign: int | None,
) -> list[int]:
    """Resolve time splits or cadence-index splits to strictly increasing 0-based slice indices."""
    if split_times is not None and split_cadences is not None:
        raise ValueError(
            "Pass at most one of --splits (time values) or --split-cadences (cadence indices)."
        )

    n_cad = len(ts)
    if n_cad < 4:
        raise ValueError(f"Cannot split TPF with only {n_cad} cadences.")

    if split_times is not None:
        times_arr = np.asarray(split_times, dtype=np.float64).ravel()
        if times_arr.size < 1 or not np.all(np.isfinite(times_arr)):
            raise ValueError("--splits must provide at least one finite timestamp.")
        t_col = np.asarray(ts["time"], dtype=np.float64)
        finite_t = t_col[np.isfinite(t_col)]
        if finite_t.size == 0:
            raise ValueError("TPF time column contains no finite timestamps.")
        t_min = float(np.min(finite_t))
        t_max = float(np.max(finite_t))
        sorted_times = np.sort(times_arr)
        if sorted_times[0] <= t_min or sorted_times[-1] >= t_max:
            raise ValueError(
                f"--splits timestamps {sorted_times.tolist()} must lie strictly inside "
                f"the observation time span ({t_min}, {t_max})."
            )
        indices = [int(np.min(np.where(t_col > t_val))) for t_val in sorted_times]
    elif split_cadences is not None:
        if len(split_cadences) < 1:
            raise ValueError("--split-cadences must provide at least one cadence index.")
        indices = sorted(int(idx) for idx in split_cadences)
    else:
        csplits: dict[int, list[int] | None] = {j: None for j in range(16)}
        csplits[4] = [550, 2200]
        default_splits = csplits.get(campaign) if campaign is not None else None
        if default_splits is None:
            raise ValueError(
                "--do-split requires split points via --splits, --split-cadences, or -c 4."
            )
        indices = list(default_splits)

    if indices[0] <= 0 or indices[-1] >= n_cad:
        raise ValueError(
            f"Split cadence indices {indices} must lie strictly inside (0, {n_cad})."
        )
    if len(set(indices)) != len(indices):
        raise ValueError(f"Split points map to duplicate cadence indices {indices}.")
    return indices


def build_parser() -> ArgumentParser:
    """Construct the ``halo`` CLI argument parser."""
    ap = ArgumentParser(description="halophot: K2 and TESS halo photometry with total variation.")
    ap.add_argument("fname", type=str, help="Input target pixel file name.")
    ap.add_argument("--data-dir", default="", type=str)
    ap.add_argument("--name", default="test", type=str, help="Target name")
    ap.add_argument(
        "-c",
        "--campaign",
        metavar="C",
        default=None,
        type=int,
        help="Campaign number (defaults to 4 in legacy K2 mode)",
    )
    ap.add_argument(
        "--objective",
        default="tv",
        type=str,
        help="Objective function: can be tv, tv_o2, l2v, l3v, owl, or tv_exp",
    )
    ap.add_argument(
        "--bitmask",
        default="default",
        type=str,
        help="Quality bitmask: can be default, hard, or hardest",
    )
    ap.add_argument("-sub", type=int, default=1, help="Subsampling parameter")
    ap.add_argument("--lag", type=int, default=1, help="Lag parameter")
    ap.add_argument("-maxiter", type=int, default=500, help="Maximum # iterations")
    ap.add_argument(
        "--solver",
        choices=("lbfgs", "lp"),
        default="lbfgs",
        help=(
            "Exact lag-1 TV via an LP ('lp') or smoothed L-BFGS ('lbfgs', default); 'lp' "
            "needs --hlsp-fits, --no-sigclip, --objective tv, --lag 1, --superpixels none and "
            "no --uncertainty, and ignores -maxiter, --random-init, and --analytic"
        ),
    )
    ap.add_argument(
        "--splits",
        default=None,
        type=_parse_float_array,
        help="Comma-separated time values (matching TPF TIME column) for kernel splits",
    )
    ap.add_argument(
        "--split-cadences",
        default=None,
        type=_parse_int_array,
        help="Comma-separated 0-based cadence indices for kernel splits",
    )
    ap.add_argument(
        "--rr",
        default=None,
        type=_parse_float_array,
        help="rmin, rmax (pix)",
    )
    ap.add_argument("--quiet", action="store_true", default=False, help="suppress messages")
    ap.add_argument("--save-dir", default=".", help="The directory to save the output file in")
    ap.add_argument("--do-plot", action="store_true", default=False, help="produce plots")
    ap.add_argument("--do-split", action="store_true", default=False, help="split campaign segments")
    ap.add_argument(
        "--random-init",
        action="store_true",
        default=False,
        help="initialize search with random seed",
    )
    ap.add_argument(
        "--minflux",
        type=float,
        default=None,
        help="Minimum flux to include (off by default in --hlsp-fits mode, where the halo-bearing floor applies; 100.0 in legacy mode)",
    )
    ap.add_argument(
        "--halo-fraction",
        type=float,
        default=None,
        help="--hlsp-fits mode: a pixel is eligible out to the radius where the fitted halo falls "
        "to this fraction of the sky (default 0.1; 0 switches the halo-bearing floor off)",
    )
    ap.add_argument(
        "--sky-level",
        type=float,
        default=None,
        help="--hlsp-fits mode: sky level in e-/s per pixel, used when the file has no FLUX_BKG column",
    )
    ap.add_argument(
        "--contaminant-rule",
        choices=("per_star", "tolerance", "flux_fraction", "local_contrast"),
        default=None,
        help="--hlsp-fits mode: how catalogue stars are masked. per_star (default): a pixel is kept if "
        "the summed star-to-halo ratio is at most --dilution-limit and the variability-weighted "
        "ratio is within the photon-noise budget; tolerance (alias flux_fraction): one limit, "
        "--contaminant-tolerance; local_contrast is the pre-2.1 rule",
    )
    ap.add_argument(
        "--contaminant-tolerance",
        type=float,
        default=None,
        help="--hlsp-fits mode, --contaminant-rule tolerance: largest allowed contaminant-to-target-halo "
        "ratio (default 4e-3)",
    )
    ap.add_argument(
        "--dilution-limit",
        type=float,
        default=None,
        help="--hlsp-fits mode, per_star rule: largest allowed summed star-to-halo ratio (default 0.02)",
    )
    ap.add_argument(
        "--sigma-phot",
        type=float,
        default=None,
        help="--hlsp-fits mode, per_star rule: photon-limited fractional noise per cadence of the light "
        "curve; the variability limit is sqrt(0.2) times this (default: estimated from the image)",
    )
    ap.add_argument(
        "--gaia-table",
        default=None,
        type=str,
        help="--hlsp-fits mode, per_star rule: Gaia DR3 table (CSV, ECSV, FITS or Parquet; columns source_id, "
        "ra, dec, pmra, pmdec, parallax, phot_g_mean_mag, bp_rp, phot_variable_flag, teff_gspphot, "
        "logg_gspphot) giving each star's class. Without it every star is assumed variable at "
        "--variability-class",
    )
    ap.add_argument(
        "--gaia-mag-limit",
        type=float,
        default=None,
        help="--hlsp-fits mode: also use Gaia stars brighter than this G the catalogue lacks (default 16; "
        "0 switches it off)",
    )
    ap.add_argument(
        "--oscillation-band",
        type=float,
        nargs=2,
        metavar=("LOW_UHZ", "HIGH_UHZ"),
        default=None,
        help="--hlsp-fits mode: the target's oscillation band in muHz; giants whose nu_max lies inside it "
        "count as variable (default: every giant does)",
    )
    ap.add_argument(
        "--variability-floor",
        type=float,
        default=None,
        help="--hlsp-fits mode, per_star rule: fractional variability assumed for quiet stars (default 1e-3)",
    )
    ap.add_argument(
        "--variability-class",
        type=float,
        default=None,
        help="--hlsp-fits mode, per_star rule: fractional variability assumed for flagged, in-band-giant, "
        "instability-strip and unmatched stars (default 5e-3)",
    )
    ap.add_argument(
        "--thresh",
        type=float,
        default=None,
        help="Saturation threshold fraction (defaults to -1.0 in --hlsp-fits mode, 0.8 in legacy mode)",
    )
    ap.add_argument(
        "--analytic",
        action="store_true",
        default=True,
        help="use analytic derivatives; orders of magnitude faster",
    )
    ap.add_argument(
        "--sigclip",
        action=BooleanOptionalAction,
        default=True,
        help="Exclude local flux outliers during weight optimization and record inlier_mask",
    )
    ap.add_argument(
        "--deathstar", action="store_true", default=False, help="remove background star pixels"
    )
    ap.add_argument(
        "--catalog-table",
        default=None,
        type=str,
        help="Path to pre-cached Gaia/TIC catalogue table for --deathstar / --offline",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        default=False,
        help="Disable live network catalogue queries (for HPC compute nodes)",
    )
    ap.add_argument(
        "--strict-hpc",
        action=BooleanOptionalAction,
        default=True,
        help="Reject cache paths under /fred/ to protect HPC inode quotas (default: True)",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        type=str,
        help="Explicit cache directory (defaults to $SCRATCH/.cache/tess_bright)",
    )
    ap.add_argument(
        "--legacy-tv",
        action="store_true",
        default=False,
        help="Deprecated no-op (halophot now optimizes physical simplex weights directly)",
    )
    ap.add_argument(
        "--hlsp-fits",
        action="store_true",
        default=False,
        help="Run v2.0 extract_halo_lightcurve and write HALOCVER=1 HLSP FITS with WEIGHTMAP",
    )
    ap.add_argument(
        "--uncertainty",
        action="store_true",
        default=False,
        help="Compute orbit block-jackknife pixel weight uncertainties in --hlsp-fits mode",
    )
    ap.add_argument(
        "--superpixels",
        choices=SUPERPIXEL_MODES,
        default="none",
        help="--hlsp-fits mode (TESS 20-s/2-min only): sum saturated columns whose E1 bleed "
        "envelope stays strictly inside the stamp into fixed column superpixels (default: none)",
    )
    ap.add_argument(
        "--full-well-rate",
        type=float,
        default=None,
        help="--hlsp-fits mode: override CCD full-well electron rate in e-/s for --superpixels contained",
    )
    return ap


def _read_tpf_header_context(fname: str) -> tuple[str, int | None, int | None, int | None]:
    """Read ``(mission_upper, sector, quarter, campaign)`` from Primary HDU 0 of ``fname``."""
    with fits.open(fname) as hdul:
        hdr0 = hdul[0].header
        raw_mission = hdr0.get("MISSION") or hdr0.get("TELESCOP") or ""
        mission_upper = str(raw_mission).strip().upper()
        sector = hdr0.get("SECTOR")
        quarter = hdr0.get("QUARTER")
        campaign = hdr0.get("CAMPAIGN")
    return (
        mission_upper,
        int(sector) if isinstance(sector, int | np.integer) and not isinstance(sector, bool) else None,
        int(quarter) if isinstance(quarter, int | np.integer) and not isinstance(quarter, bool) else None,
        int(campaign) if isinstance(campaign, int | np.integer) and not isinstance(campaign, bool) else None,
    )


def _read_tpf_wcs_and_target(fname: str) -> tuple[WCS | None, tuple[float, float] | None]:
    """Extract celestial WCS and (RA_OBJ, DEC_OBJ) from a TPF FITS file."""
    with fits.open(fname) as hdul:
        wcs_obj: WCS | None = None
        if "APERTURE" in hdul:
            cand = WCS(hdul["APERTURE"].header)
            if cand.has_celestial:
                wcs_obj = cand
        if wcs_obj is None and len(hdul) > 2:
            cand = WCS(hdul[2].header)
            if cand.has_celestial:
                wcs_obj = cand
        ra = hdul[0].header.get("RA_OBJ")
        dec = hdul[0].header.get("DEC_OBJ")
        tgt = (float(ra), float(dec)) if ra is not None and dec is not None else None
        return wcs_obj, tgt


def _read_tpf_obs_time(fname: str, ts: Table | None = None) -> Time | None:
    """Resolve mid-observation ``astropy.time.Time`` from TPF timestamps + BJDREF or DATE-OBS."""
    with fits.open(fname) as hdul:
        if ts is not None and "time" in ts.colnames:
            t_arr = np.asarray(ts["time"], dtype=np.float64)
            t_fin = t_arr[np.isfinite(t_arr)]
            if t_fin.size > 0:
                bjdrefi = None
                bjdreff = 0.0
                for hdu_idx in (1, 0):
                    if len(hdul) > hdu_idx and "BJDREFI" in hdul[hdu_idx].header:
                        bjdrefi = hdul[hdu_idx].header["BJDREFI"]
                        bjdreff = hdul[hdu_idx].header.get("BJDREFF", 0.0)
                        break
                if bjdrefi is not None:
                    jd_med = float(bjdrefi) + float(bjdreff or 0.0) + float(np.median(t_fin))
                    if np.isfinite(jd_med):
                        return Time(jd_med, format="jd", scale="tdb")
        for hdu_idx in (0, 1):
            if len(hdul) > hdu_idx:
                date_obs = hdul[hdu_idx].header.get("DATE-OBS")
                if isinstance(date_obs, str) and date_obs.strip():
                    try:
                        return Time(date_obs.strip(), scale="utc")
                    except ValueError:
                        continue
    return None


def _read_raw_tpf_times(fname: str) -> np.ndarray:
    """Read raw unfiltered ``TIME`` column from HDU 1 of ``fname``."""
    with fits.open(fname) as hdul:
        if len(hdul) <= 1 or hdul[1].data is None or "TIME" not in (hdul[1].data.names or ()):
            raise ValueError(f"TPF {fname!r} lacks a HDU 1 TIME column.")
        return np.asarray(hdul[1].data["TIME"], dtype=np.float64)


def _read_tpf_header_mag(fname: str) -> float | None:
    """Read primary target magnitude from TPF Primary HDU 0 header cards when available."""
    with fits.open(fname) as hdul:
        hdr0 = hdul[0].header
        for key in ("TESSMAG", "TMAG", "KEPMAG", "GMAG", "VMAG"):
            val = hdr0.get(key)
            if val is not None and not isinstance(val, bool):
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fval):
                    return fval
    return None


def _k2_campaign_time_mask(t_vals: np.ndarray, campaign: int | None) -> np.ndarray:
    """Return the standard *K2* Campaign 7/10/12/13 cadence-keep mask for ``t_vals``."""
    t_arr = np.asarray(t_vals, dtype=np.float64)
    if campaign == 13:
        m1 = np.logical_or(t_arr < 2988.2553329814764, t_arr > 2988.494)
        m2 = np.logical_and(m1, t_arr < 3064.016165412577)
        m3 = np.logical_or(m2, t_arr > 3064.75)
        m4 = np.logical_and(m3, t_arr < 3065.9776255118923)
        return np.logical_or(m4, t_arr > 3066.2225)
    if campaign == 10:
        return t_arr > 2760
    if campaign == 7:
        return t_arr > 2470
    if campaign == 12:
        return ~((t_arr > 2937.75) & (t_arr < 2938.8))
    return np.ones(t_arr.shape, dtype=bool)


def _attach_trend_and_whitened(ts: Table) -> None:
    """Populate gap-aware Savitzky-Golay ``trend`` and ``whitened`` columns on ``ts`` in-place."""
    fin_idx = np.flatnonzero(np.isfinite(ts["time"]) & np.isfinite(ts["corr_flux"]))
    if fin_idx.size == 0:
        raise ValueError("No finite timestamps and fluxes survived in detrended light curve.")
    t_fin = np.asarray(ts["time"][fin_idx], dtype=np.float64)
    f_fin = np.asarray(ts["corr_flux"][fin_idx], dtype=np.float64)

    diffs = np.diff(t_fin)
    pos_diffs = diffs[diffs > 0.0]
    dt_nom = float(np.median(pos_diffs)) if pos_diffs.size > 0 else (1.0 / 48.0)

    # Split at downlink / safe-mode gaps so smoothing never rings across multi-day breaks.
    gap_breaks = np.flatnonzero(diffs > 10.0 * dt_nom) + 1
    seg_bounds = [0, *gap_breaks.tolist(), fin_idx.size]
    scf = np.empty_like(f_fin)
    for lo, hi in zip(seg_bounds[:-1], seg_bounds[1:], strict=True):
        f_seg = f_fin[lo:hi]
        n_seg = f_seg.size
        if n_seg >= 5:
            win = cadence_scaled_savgol_window(dt_nom, window_days=3.0)
            win = min(win, n_seg if (n_seg % 2 == 1) else (n_seg - 1))
            if win >= 5:
                scf[lo:hi] = savgol_filter(f_seg, window_length=win, polyorder=3, mode="interp")
            else:
                scf[lo:hi] = savgol_filter(f_seg, window_length=3, polyorder=1, mode="interp")
        elif n_seg >= 3:
            scf[lo:hi] = savgol_filter(f_seg, window_length=3, polyorder=1, mode="interp")
        else:
            scf[lo:hi] = np.full(n_seg, float(np.median(f_seg)), dtype=np.float64)

    smooth = f_fin - scf + float(np.nanmedian(scf))
    med_smooth = float(np.nanmedian(smooth))
    if np.isfinite(med_smooth) and abs(med_smooth) > 1e-30:
        smooth = smooth / med_smooth

    ts["trend"] = np.full(len(ts), np.nan, dtype=np.float64)
    ts["trend"][fin_idx] = scf

    ts["whitened"] = np.full(len(ts), np.nan, dtype=np.float64)
    ts["whitened"][fin_idx] = smooth


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ``halo`` command-line workflow."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.solver == "lp":
        if not args.hlsp_fits:
            ap.error("--solver lp requires --hlsp-fits (legacy CLI mode is unsupported).")
        # Same rules and wording as the Python API (optimise_halo), spelled as flags.
        lp_error = lp_option_error(
            OptimConfig(
                objective=args.objective,
                lag=args.lag,
                sigclip=args.sigclip,
                compute_uncertainty=args.uncertainty,
            ),
            superpixels=args.superpixels,
            cli=True,
        )
        if lp_error is not None:
            ap.error(lp_error)

    if not exists(args.save_dir):
        raise FileNotFoundError(f"Save directory {args.save_dir!r} does not exist.")

    needs_live_cache = bool(args.deathstar and args.catalog_table is None and not args.offline)
    resolved_cache_dir = (
        resolve_cache_dir(args.cache_dir, strict_hpc=args.strict_hpc, create=True)
        if needs_live_cache
        else args.cache_dir
    )

    fname = join(args.data_dir, args.fname) if args.data_dir else args.fname
    if args.hlsp_fits:
        if args.random_init:
            warnings.warn(
                "--random-init is ignored in --hlsp-fits mode.",
                UserWarning,
                stacklevel=2,
            )
        eff_minflux = None if args.minflux is None else float(args.minflux)
        eff_thresh = -1.0 if args.thresh is None else float(args.thresh)

        tpf_lk = lk.read(fname, quality_bitmask=args.bitmask)
        if not isinstance(tpf_lk, TargetPixelFile):
            raise TypeError(
                f"Expected a 3D lightkurve.TargetPixelFile from {fname!r}, got {type(tpf_lk).__name__}."
            )

        mission_upper = str(getattr(tpf_lk, "mission", "") or "").strip().upper()
        sector = getattr(tpf_lk, "sector", None)
        quarter = getattr(tpf_lk, "quarter", None)
        tpf_camp = getattr(tpf_lk, "campaign", None)
        is_k2_tpf = (mission_upper == "K2") or (
            mission_upper == "KEPLER" and quarter is None and sector is None
        )
        if is_k2_tpf:
            if args.campaign is not None:
                eff_k2_campaign: int | None = int(args.campaign)
            elif tpf_camp is not None:
                eff_k2_campaign = int(tpf_camp)
            else:
                eff_k2_campaign = None
        else:
            eff_k2_campaign = None

        if eff_k2_campaign in {7, 10, 12, 13}:
            t_lk = np.asarray(tpf_lk.time.value, dtype=np.float64)
            tpf_lk = tpf_lk[_k2_campaign_time_mask(t_lk, eff_k2_campaign)]

        hlsp_splits: np.ndarray | None = None
        if args.do_split or args.splits is not None or args.split_cadences is not None:
            if args.splits is not None and args.split_cadences is not None:
                raise ValueError(
                    "Cannot specify both --splits (timestamps) and --split-cadences (indices)."
                )
            t_col = np.asarray(tpf_lk.time.value, dtype=np.float64)
            ts_hlsp = Table({"time": t_col})
            if args.splits is not None:
                _resolve_split_indices(
                    ts_hlsp,
                    split_times=args.splits,
                    split_cadences=None,
                    campaign=eff_k2_campaign,
                )
                hlsp_splits = np.sort(np.asarray(args.splits, dtype=np.float64).ravel())
            else:
                # Resolve integer cadence splits against raw unfiltered HDU 1 TIME (after
                # matching K2 Campaign 7/10/12/13 cuts) so --split-cadences and -c 4 match
                # legacy mode regardless of Lightkurve quality_bitmask filtering.
                raw_t = _read_raw_tpf_times(fname)
                if eff_k2_campaign in {7, 10, 12, 13}:
                    raw_t = raw_t[_k2_campaign_time_mask(raw_t, eff_k2_campaign)]
                split_indices = _resolve_split_indices(
                    Table({"time": raw_t}),
                    split_times=None,
                    split_cadences=args.split_cadences,
                    campaign=eff_k2_campaign,
                )
                split_ts: list[float] = []
                for idx_s in split_indices:
                    left_fin = raw_t[:idx_s][np.isfinite(raw_t[:idx_s])]
                    right_fin = raw_t[idx_s:][np.isfinite(raw_t[idx_s:])]
                    if left_fin.size == 0 or right_fin.size == 0:
                        raise ValueError(
                            f"Split cadence index {idx_s} lacks finite flanking timestamps."
                        )
                    split_ts.append(0.5 * (float(left_fin[-1]) + float(right_fin[0])))
                hlsp_splits = np.asarray(split_ts, dtype=np.float64)
                _resolve_split_indices(
                    ts_hlsp,
                    split_times=hlsp_splits,
                    split_cadences=None,
                    campaign=eff_k2_campaign,
                )

        rr_tuple = (float(args.rr[0]), float(args.rr[1])) if args.rr is not None else None
        eligibility_kwargs: dict[str, object] = {}
        if args.halo_fraction is not None:
            eligibility_kwargs["halo_fraction"] = (
                None if args.halo_fraction <= 0 else float(args.halo_fraction)
            )
        if args.sky_level is not None:
            eligibility_kwargs["sky_level"] = float(args.sky_level)
        if args.contaminant_rule is not None:
            eligibility_kwargs["contaminant_rule"] = args.contaminant_rule
        if args.contaminant_tolerance is not None:
            eligibility_kwargs["contaminant_tolerance"] = float(args.contaminant_tolerance)
        for attr in ("dilution_limit", "sigma_phot", "variability_floor", "variability_class"):
            if getattr(args, attr) is not None:
                eligibility_kwargs[attr] = float(getattr(args, attr))
        if args.gaia_table is not None:
            eligibility_kwargs["gaia_table"] = args.gaia_table
        if args.gaia_mag_limit is not None:
            eligibility_kwargs["gaia_mag_limit"] = None if args.gaia_mag_limit <= 0 else float(args.gaia_mag_limit)
        if args.oscillation_band is not None:
            eligibility_kwargs["oscillation_band_uhz"] = (
                float(args.oscillation_band[0]),
                float(args.oscillation_band[1]),
            )
        if args.full_well_rate is not None:
            eligibility_kwargs["full_well_rate"] = float(args.full_well_rate)
        lc = extract_halo_lightcurve(
            tpf_lk,
            rr=rr_tuple,
            split_times=hlsp_splits,
            sub=args.sub,
            objective=args.objective,
            lag=args.lag,
            legacy_tv=True if args.legacy_tv else None,
            maxiter=args.maxiter,
            sigclip=args.sigclip,
            solver=args.solver,
            thresh=eff_thresh,
            minflux=eff_minflux,
            remove_contaminants=args.deathstar,
            catalog_table=args.catalog_table,
            offline=args.offline,
            cache_dir=resolved_cache_dir,
            strict_hpc=args.strict_hpc,
            compute_uncertainty=args.uncertainty,
            superpixels=args.superpixels,
            **eligibility_kwargs,
        )
        out_fits = join(args.save_dir, f"{args.name}_halo_lc_{args.objective}.fits")
        # HaloLightCurve.to_fits runs the shared contract writer and then adds the
        # HALO_QUALITY column and the solver keywords, which the contract does not carry.
        lc.to_fits(out_fits, overwrite=True)
        if not args.quiet:
            print(f"Saved HALOCVER=1 halo light curve to {out_fits}")

        if args.do_plot:
            import matplotlib.pyplot as plt

            flux_vals = np.asarray(
                lc.flux.value if hasattr(lc.flux, "value") else lc.flux,
                dtype=np.float64,
            )
            plot_ts = Table(
                {
                    "time": np.asarray(lc.time.value, dtype=np.float64),
                    "corr_flux": flux_vals,
                }
            )
            _attach_trend_and_whitened(plot_ts)
            tpf_flux = np.asarray(
                tpf_lk.flux.value if hasattr(tpf_lk.flux, "value") else tpf_lk.flux,
                dtype=np.float64,
            )
            image = np.nansum(tpf_flux, axis=0)
            wmap_meta = np.asarray(lc.meta["WEIGHTMAP"], dtype=np.float64)
            wmap_2d = np.mean(wmap_meta, axis=0) if wmap_meta.ndim == 3 else wmap_meta
            wmap_legacy = wmap_2d.T
            masked_wmap = np.ma.array(
                wmap_legacy,
                mask=~np.isfinite(wmap_legacy) | (wmap_legacy <= 0.0),
            )
            formal_name = translate_greek(args.name).replace("_", " ")
            if sector is not None:
                obs_label = f"S{int(sector):02d}"
            elif quarter is not None:
                obs_label = f"Q{int(quarter):02d}"
            elif eff_k2_campaign is not None:
                obs_label = f"C{int(eff_k2_campaign):02d}"
            elif tpf_camp is not None:
                obs_label = f"C{int(tpf_camp):02d}"
            elif args.campaign is not None:
                obs_label = f"C{int(args.campaign):02d}"
            else:
                obs_label = "C04"
            out_png = join(args.save_dir, f"{args.name}_all_{args.objective}.png")
            fig = plot_all(
                plot_ts,
                image,
                masked_wmap,
                formal_name=f"{formal_name} - {obs_label}",
                save_file=out_png,
            )
            plt.close(fig)
            if not args.quiet:
                print(f"Everything saved to {out_png}")
        return

    if args.superpixels != "none":
        raise ValueError("--superpixels='contained' requires --hlsp-fits.")
    if args.uncertainty:
        warnings.warn(
            "--uncertainty requires --hlsp-fits and is ignored in legacy mode.",
            UserWarning,
            stacklevel=2,
        )
    if args.legacy_tv:
        warnings.warn(
            "--legacy-tv is only used in --hlsp-fits mode and is ignored in legacy mode.",
            UserWarning,
            stacklevel=2,
        )

    hdr_mission, hdr_sector, hdr_quarter, hdr_camp = _read_tpf_header_context(fname)
    is_legacy_k2 = (hdr_mission != "TESS") and (hdr_sector is None) and (hdr_quarter is None)
    eff_campaign = (
        int(args.campaign)
        if args.campaign is not None
        else (hdr_camp if hdr_camp is not None else 4)
    )
    eff_minflux = 100.0 if args.minflux is None else float(args.minflux)
    eff_thresh = 0.8 if args.thresh is None else float(args.thresh)

    tpf, ts = read_tpf(fname)

    if is_legacy_k2 and eff_campaign in {7, 10, 12, 13}:
        m_leg = _k2_campaign_time_mask(np.asarray(ts["time"], dtype=np.float64), eff_campaign)
        tpf, ts = tpf[m_leg, :, :], ts[m_leg]

    if not args.quiet:
        print(f"Loaded {args.fname}!")

    start = clock()

    # Estimate target_mag from header or unmasked stamp BEFORE get_annulus NaN-masks the core.
    eff_mission_legacy = hdr_mission if hdr_mission else ("K2" if is_legacy_k2 else "TESS")
    do_lc_mission = "tess" if eff_mission_legacy == "TESS" else "kepler"
    deathstar_target_mag: float | None = None
    if args.deathstar:
        deathstar_target_mag = _read_tpf_header_mag(fname)
        if deathstar_target_mag is None:
            deathstar_target_mag = estimate_target_mag(flux=tpf, mission=eff_mission_legacy)

    if args.rr is not None:
        rmin, rmax = args.rr
        if not args.quiet:
            print("Getting annulus from", rmin, "to", rmax)
        tpf = get_annulus(tpf, rmin, rmax)
        if not args.quiet:
            print("Using", np.sum(np.isfinite(tpf[0, :, :])), "pixels")

    if args.deathstar:
        if not args.quiet:
            print("Removing background stars")
        wcs_obj, tgt_coord = _read_tpf_wcs_and_target(fname)
        obs_time_cli = _read_tpf_obs_time(fname, ts)
        tpf = remove_stars(
            tpf,
            wcs=wcs_obj,
            target_coord=tgt_coord,
            target_mag=deathstar_target_mag,
            obs_time=obs_time_cli,
            mission=eff_mission_legacy,
            catalog_table=args.catalog_table,
            offline=args.offline,
            cache_dir=resolved_cache_dir,
            strict_hpc=args.strict_hpc,
        )

    if args.do_split:
        split_indices = _resolve_split_indices(
            ts,
            split_times=args.splits,
            split_cadences=args.split_cadences,
            campaign=eff_campaign,
        )
        if not args.quiet:
            print("First doing one run to establish weights")

        _full_tpf, _full_ts, _full_weights, full_wmap, pixelvector = do_lc(
            tpf,
            ts,
            (None, None),
            args.sub,
            maxiter=args.maxiter,
            random_init=args.random_init,
            thresh=eff_thresh,
            minflux=eff_minflux,
            analytic=args.analytic,
            sigclip=args.sigclip,
            verbose=not args.quiet,
            objective=args.objective,
            lag=args.lag,
            mission=do_lc_mission,
            bitmask=args.bitmask,
        )

        if not args.quiet:
            print("Splitting at cadence indices", split_indices)

        boundaries: list[int | None] = [None, *split_indices, None]
        seg_tables: list[Table] = []
        seg_wmaps: list[dict[str, object]] = []
        warm_weightmap = None if args.random_init else full_wmap["weightmap"]

        for low, high in zip(boundaries[:-1], boundaries[1:], strict=True):
            _seg_tpf, seg_ts, _seg_w, seg_wmap, _seg_pv = do_lc(
                tpf,
                ts,
                (low, high),
                args.sub,
                maxiter=args.maxiter,
                w_init=warm_weightmap,
                random_init=args.random_init,
                thresh=eff_thresh,
                minflux=eff_minflux,
                analytic=args.analytic,
                sigclip=args.sigclip,
                verbose=not args.quiet,
                objective=args.objective,
                lag=args.lag,
                mission=do_lc_mission,
                bitmask=args.bitmask,
            )
            seg_tables.append(seg_ts)
            seg_wmaps.append(seg_wmap)

        newts = stitch(seg_tables)
        wmap = {
            "initial_cadence": [wm["initial_cadence"] for wm in seg_wmaps],
            "final_cadence": [wm["final_cadence"] for wm in seg_wmaps],
            "sat_pixels": [wm["sat_pixels"] for wm in seg_wmaps],
            "weightmap": np.mean([wm["weightmap"] for wm in seg_wmaps], axis=0),
        }
    else:
        if not args.quiet:
            print("Not splitting")
        tpf, newts, _weights, wmap, pixelvector = do_lc(
            tpf,
            ts,
            (None, None),
            args.sub,
            maxiter=args.maxiter,
            random_init=args.random_init,
            thresh=eff_thresh,
            minflux=eff_minflux,
            analytic=args.analytic,
            sigclip=args.sigclip,
            verbose=not args.quiet,
            objective=args.objective,
            lag=args.lag,
            mission=do_lc_mission,
            bitmask=args.bitmask,
        )

    weightmap = wmap["weightmap"]
    if not args.quiet:
        print_time(clock() - start)

    opt_lc = newts["corr_flux"][:]
    finite_lc = opt_lc[np.isfinite(opt_lc)]
    tv1 = diff_1(finite_lc / np.nanmedian(opt_lc)) / float(np.size(finite_lc))
    if not args.quiet:
        print(f"Total variation per point (first order): {tv1:f} ")

    _attach_trend_and_whitened(newts)

    hdu = fits.PrimaryHDU(weightmap.T)
    cols = [fits.Column(name=key, format="D", array=newts[key]) for key in newts.keys()]
    tab = fits.BinTableHDU.from_columns(cols)

    hdul = fits.HDUList([hdu, tab])
    out_fits = join(args.save_dir, f"{args.name}_halo_lc_{args.objective}.fits")
    hdul.writeto(out_fits, overwrite=True)
    if not args.quiet:
        print(f"Saved halo-corrected light curve to {out_fits}")

    masked_weightmap = np.ma.array(weightmap, mask=np.isnan(weightmap))

    if args.do_plot:
        import matplotlib.pyplot as plt

        formal_name = translate_greek(args.name).replace("_", " ")
        if hdr_sector is not None:
            legacy_label = f"S{hdr_sector:02d}"
        elif hdr_quarter is not None:
            legacy_label = f"Q{hdr_quarter:02d}"
        else:
            legacy_label = f"C{eff_campaign:02d}"
        image = np.nansum(tpf, axis=0)
        out_png = join(args.save_dir, f"{args.name}_all_{args.objective}.png")
        fig = plot_all(
            newts,
            image,
            masked_weightmap,
            formal_name=f"{formal_name} - {legacy_label}",
            save_file=out_png,
        )
        plt.close(fig)
        if not args.quiet:
            print(f"Everything saved to {out_png}")


if __name__ == "__main__":
    main()
