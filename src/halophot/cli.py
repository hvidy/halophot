"""The ``halo`` command.

``--hlsp-fits`` runs :func:`~halophot.extract_halo_lightcurve` (:func:`_run_hlsp`). Without it
the command does what version 1 did, with the code in :mod:`halophot.halo_tools`
(:func:`_run_legacy`).
"""

from __future__ import annotations

import functools
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections.abc import Sequence
from os.path import exists, join
from time import time as clock
from typing import Any

import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from lightkurve.targetpixelfile import TargetPixelFile
from scipy.signal import savgol_filter

from ._contract import resolve_cache_dir
from ._warn import warn_user
from .config import SUPERPIXEL_MODES, MaskConfig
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
from .tpf import bare_array, estimate_target_mag, header_numbers

#: Default cuts of a K2 campaign, as cadence numbers (``--do-split`` without a time).
_CAMPAIGN_SPLITS: dict[int, list[int]] = {4: [550, 2200]}
#: K2 campaigns with a stretch of bad data that is always cut out.
_CAMPAIGNS_WITH_BAD_DATA = (7, 10, 12, 13)


# ------------------------------------------------------------------------ the options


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


def _add_eligibility_options(ap: ArgumentParser) -> None:
    """The options of ``--hlsp-fits`` that decide which pixels hold the halo of the target."""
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
    ap.add_argument(
        "--do-split", action="store_true", default=False, help="split campaign segments"
    )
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
    _add_eligibility_options(ap)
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


def _optim_config(args: Namespace) -> OptimConfig:
    """The solver options given on the command line."""
    return OptimConfig(
        objective=args.objective,
        lag=args.lag,
        maxiter=args.maxiter,
        sigclip=args.sigclip,
        solver=args.solver,
        compute_uncertainty=args.uncertainty,
    )


def _mask_config(args: Namespace) -> MaskConfig:
    """The masking options given on the command line; the others keep their defaults."""
    same_name = (
        "sub",
        "thresh",
        "minflux",
        "halo_fraction",
        "sky_level",
        "contaminant_rule",
        "contaminant_tolerance",
        "dilution_limit",
        "sigma_phot",
        "gaia_table",
        "gaia_mag_limit",
        "variability_floor",
        "variability_class",
        "catalog_table",
        "offline",
        "strict_hpc",
        "cache_dir",
        "superpixels",
        "full_well_rate",
    )
    options = {name: getattr(args, name) for name in same_name}
    options = {name: value for name, value in options.items() if value is not None}
    for name in ("halo_fraction", "gaia_mag_limit"):
        if options.get(name, 1.0) <= 0:  # 0 switches these off
            options[name] = None
    if args.rr is not None:
        options["rr"] = (float(args.rr[0]), float(args.rr[1]))
    if args.oscillation_band is not None:
        options["oscillation_band_uhz"] = tuple(args.oscillation_band)
    return MaskConfig(remove_contaminants=args.deathstar, **options)


# ----------------------------------------------------------------- reading the FITS file


def _read_tpf_header_context(fname: str) -> tuple[str, int | None, int | None, int | None]:
    """``(mission, sector, quarter, campaign)`` from the primary header; mission in capitals."""
    with fits.open(fname) as hdul:
        header = hdul[0].header

    def whole_number(key: str) -> int | None:
        value = header.get(key)
        is_number = isinstance(value, int | np.integer) and not isinstance(value, bool)
        return int(value) if is_number else None

    mission = header.get("MISSION") or header.get("TELESCOP") or ""
    return (
        str(mission).strip().upper(),
        whole_number("SECTOR"),
        whole_number("QUARTER"),
        whole_number("CAMPAIGN"),
    )


def _read_tpf_wcs_and_target(fname: str) -> tuple[WCS | None, tuple[float, float] | None]:
    """The celestial WCS and the ``(RA_OBJ, DEC_OBJ)`` of the target."""
    with fits.open(fname) as hdul:
        wcs = None
        for name, present in (("APERTURE", "APERTURE" in hdul), (2, len(hdul) > 2)):
            if wcs is None and present:
                candidate = WCS(hdul[name].header)
                wcs = candidate if candidate.has_celestial else None
        ra, dec = hdul[0].header.get("RA_OBJ"), hdul[0].header.get("DEC_OBJ")
    target = (float(ra), float(dec)) if ra is not None and dec is not None else None
    return wcs, target


def _read_tpf_obs_time(fname: str, ts: Table | None = None) -> Time | None:
    """Mid-time of the observation, from the ``TIME`` column, else from ``DATE-OBS``."""
    with fits.open(fname) as hdul:
        headers = [hdu.header for hdu in hdul[:2]]
    if ts is not None and "time" in ts.colnames:
        times = np.asarray(ts["time"], dtype=np.float64)
        times = times[np.isfinite(times)]
        reference = next((h for h in reversed(headers) if "BJDREFI" in h), None)
        if times.size > 0 and reference is not None and reference["BJDREFI"] is not None:
            zero = float(reference["BJDREFI"]) + float(reference.get("BJDREFF") or 0.0)
            middle = zero + float(np.median(times))
            if np.isfinite(middle):
                return Time(middle, format="jd", scale="tdb")
    for header in headers:
        date = header.get("DATE-OBS")
        if isinstance(date, str) and date.strip():
            try:
                return Time(date.strip(), scale="utc")
            except ValueError:
                continue
    return None


def _read_raw_tpf_times(fname: str) -> np.ndarray:
    """The whole ``TIME`` column, with the cadences that lightkurve would leave out."""
    with fits.open(fname) as hdul:
        if len(hdul) <= 1 or hdul[1].data is None or "TIME" not in (hdul[1].data.names or ()):
            raise ValueError(f"TPF {fname!r} lacks a HDU 1 TIME column.")
        return np.asarray(hdul[1].data["TIME"], dtype=np.float64)


def _read_tpf_header_mag(fname: str) -> float | None:
    """The magnitude of the target in the primary header, if there is one."""
    with fits.open(fname) as hdul:
        keys = ("TESSMAG", "TMAG", "KEPMAG", "GMAG", "VMAG")
        return next(header_numbers(hdul[0].header, *keys), None)


# ----------------------------------------------------------------------- cuts in time


def _k2_campaign_time_mask(t_vals: np.ndarray, campaign: int | None) -> np.ndarray:
    """The cadences to keep in *K2* Campaigns 7, 10, 12 and 13 (all of them in any other)."""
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


def _split_indices(
    times: np.ndarray,
    *,
    split_times: np.ndarray | None,
    split_cadences: list[int] | None,
    campaign: int | None,
) -> list[int]:
    """The cadence numbers at which to split, from ``--splits`` or ``--split-cadences``."""
    if split_times is not None and split_cadences is not None:
        raise ValueError(
            "Cannot specify both --splits (timestamps) and --split-cadences (indices)."
        )
    n_cad = len(times)
    if n_cad < 4:
        raise ValueError(f"Cannot split TPF with only {n_cad} cadences.")

    if split_times is not None:
        cuts = np.sort(np.asarray(split_times, dtype=np.float64).ravel())
        if cuts.size < 1 or not np.all(np.isfinite(cuts)):
            raise ValueError("--splits must provide at least one finite timestamp.")
        finite = times[np.isfinite(times)]
        if finite.size == 0:
            raise ValueError("TPF time column contains no finite timestamps.")
        first, last = float(np.min(finite)), float(np.max(finite))
        if cuts[0] <= first or cuts[-1] >= last:
            raise ValueError(
                f"--splits timestamps {cuts.tolist()} must lie strictly inside "
                f"the observation time span ({first}, {last})."
            )
        indices = [int(np.min(np.where(times > cut))) for cut in cuts]
    elif split_cadences is not None:
        if len(split_cadences) < 1:
            raise ValueError("--split-cadences must provide at least one cadence index.")
        indices = sorted(int(idx) for idx in split_cadences)
    elif campaign in _CAMPAIGN_SPLITS:
        indices = _CAMPAIGN_SPLITS[campaign]
    else:
        raise ValueError(
            "--do-split requires split points via --splits, --split-cadences, or -c 4."
        )

    if indices[0] <= 0 or indices[-1] >= n_cad:
        raise ValueError(f"Split cadence indices {indices} must lie strictly inside (0, {n_cad}).")
    if len(set(indices)) != len(indices):
        raise ValueError(f"Split points map to duplicate cadence indices {indices}.")
    return indices


def _split_times(
    args: Namespace, fname: str, times: np.ndarray, campaign: int | None
) -> np.ndarray | None:
    """The times at which to split the extraction, or ``None``.

    Cadence numbers count every row of the file, as in legacy mode, although ``times`` lacks the
    cadences that lightkurve rejected. They are turned into the time halfway between neighbours.
    """
    if not args.do_split and args.splits is None and args.split_cadences is None:
        return None
    if args.splits is not None and args.split_cadences is None:
        cuts = np.sort(args.splits)
    else:
        all_times = _read_raw_tpf_times(fname)
        if campaign in _CAMPAIGNS_WITH_BAD_DATA:
            all_times = all_times[_k2_campaign_time_mask(all_times, campaign)]
        cuts = []
        for index in _split_indices(
            all_times,
            split_times=args.splits,
            split_cadences=args.split_cadences,
            campaign=campaign,
        ):
            before = all_times[:index][np.isfinite(all_times[:index])]
            after = all_times[index:][np.isfinite(all_times[index:])]
            if before.size == 0 or after.size == 0:
                raise ValueError(f"Split cadence index {index} lacks finite flanking timestamps.")
            cuts.append(0.5 * (float(before[-1]) + float(after[0])))
        cuts = np.asarray(cuts, dtype=np.float64)
    _split_indices(times, split_times=cuts, split_cadences=None, campaign=campaign)  # check them
    return cuts


# --------------------------------------------------------------------------- the figure


def _attach_trend_and_whitened(ts: Table) -> None:
    """Add a smooth ``trend`` and the ``whitened`` light curve (flux without it) to ``ts``."""
    fin_idx = np.flatnonzero(np.isfinite(ts["time"]) & np.isfinite(ts["corr_flux"]))
    if fin_idx.size == 0:
        raise ValueError("No finite timestamps and fluxes survived in detrended light curve.")
    t_fin = np.asarray(ts["time"][fin_idx], dtype=np.float64)
    f_fin = np.asarray(ts["corr_flux"][fin_idx], dtype=np.float64)

    diffs = np.diff(t_fin)
    pos_diffs = diffs[diffs > 0.0]
    dt_nom = float(np.median(pos_diffs)) if pos_diffs.size > 0 else (1.0 / 48.0)

    # Smooth the stretches between gaps one by one, so that the filter never rings across a gap.
    gap_breaks = np.flatnonzero(diffs > 10.0 * dt_nom) + 1
    seg_bounds = [0, *gap_breaks.tolist(), fin_idx.size]
    scf = np.empty_like(f_fin)
    for lo, hi in zip(seg_bounds[:-1], seg_bounds[1:], strict=True):
        f_seg = f_fin[lo:hi]
        n_seg = f_seg.size
        if n_seg < 3:
            scf[lo:hi] = float(np.median(f_seg))
            continue
        window = cadence_scaled_savgol_window(dt_nom, window_days=3.0)
        window = min(window, n_seg if n_seg % 2 == 1 else n_seg - 1)
        window, order = (window, 3) if window >= 5 else (3, 1)
        scf[lo:hi] = savgol_filter(f_seg, window_length=window, polyorder=order, mode="interp")

    smooth = f_fin - scf + float(np.nanmedian(scf))
    med_smooth = float(np.nanmedian(smooth))
    if np.isfinite(med_smooth) and abs(med_smooth) > 1e-30:
        smooth = smooth / med_smooth

    for name, values in (("trend", scf), ("whitened", smooth)):
        ts[name] = np.full(len(ts), np.nan, dtype=np.float64)
        ts[name][fin_idx] = values


def _save_plot(
    args: Namespace,
    ts: Table,
    image: np.ndarray,
    weightmap: np.ma.MaskedArray,
    *,
    sector: int | None,
    quarter: int | None,
    campaign: int,
) -> None:
    """Save the one-page figure; its title ends in the sector, quarter or campaign."""
    import matplotlib.pyplot as plt

    if sector is not None:
        label = f"S{int(sector):02d}"
    elif quarter is not None:
        label = f"Q{int(quarter):02d}"
    else:
        label = f"C{int(campaign):02d}"
    name = translate_greek(args.name).replace("_", " ")
    out_png = join(args.save_dir, f"{args.name}_all_{args.objective}.png")
    fig = plot_all(ts, image, weightmap, formal_name=f"{name} - {label}", save_file=out_png)
    plt.close(fig)
    if not args.quiet:
        print(f"Everything saved to {out_png}")


# ------------------------------------------------------------------------- the two modes


def _first_given(*values: Any) -> Any:
    """The first value that is not ``None``."""
    return next((value for value in values if value is not None), None)


def _output_name(args: Namespace) -> str:
    return join(args.save_dir, f"{args.name}_halo_lc_{args.objective}.fits")


def _run_hlsp(args: Namespace, fname: str) -> None:
    """``--hlsp-fits``: extract with :func:`~halophot.extract_halo_lightcurve` and save."""
    if args.random_init:
        warn_user("--random-init is ignored in --hlsp-fits mode.")
    tpf = lk.read(fname, quality_bitmask=args.bitmask)
    if not isinstance(tpf, TargetPixelFile):
        raise TypeError(
            f"Expected a 3D lightkurve.TargetPixelFile from {fname!r}, got {type(tpf).__name__}."
        )
    sector, quarter, file_campaign = (
        getattr(tpf, name, None) for name in ("sector", "quarter", "campaign")
    )
    mission = str(getattr(tpf, "mission", "") or "").strip().upper()
    is_k2 = mission == "K2" or (mission == "KEPLER" and quarter is None and sector is None)
    campaign = _first_given(args.campaign, file_campaign) if is_k2 else None
    if campaign in _CAMPAIGNS_WITH_BAD_DATA:
        tpf = tpf[_k2_campaign_time_mask(tpf.time.value, campaign)]

    lc = extract_halo_lightcurve(
        tpf,
        mask_config=_mask_config(args),
        optim_config=_optim_config(args),
        split_times=_split_times(
            args, fname, np.asarray(tpf.time.value, dtype=np.float64), campaign
        ),
        legacy_tv=args.legacy_tv or None,
    )
    out_fits = _output_name(args)
    lc.to_fits(out_fits, overwrite=True)
    if not args.quiet:
        print(f"Saved HALOCVER=1 halo light curve to {out_fits}")

    if args.do_plot:
        flux = np.asarray(bare_array(lc.flux), dtype=np.float64)
        ts = Table({"time": np.asarray(lc.time.value, dtype=np.float64), "corr_flux": flux})
        _attach_trend_and_whitened(ts)
        weightmap = np.asarray(lc.meta["WEIGHTMAP"], dtype=np.float64)
        if weightmap.ndim == 3:
            weightmap = np.mean(weightmap, axis=0)
        hidden = ~np.isfinite(weightmap) | (weightmap <= 0.0)
        _save_plot(
            args,
            ts,
            np.nansum(np.asarray(bare_array(tpf.flux), dtype=np.float64), axis=0),
            np.ma.array(weightmap.T, mask=hidden.T),  # plot_all wants (column, row)
            sector=sector,
            quarter=quarter,
            campaign=_first_given(campaign, file_campaign, args.campaign, 4),
        )


def _remove_background_stars(
    args: Namespace, fname: str, tpf: np.ndarray, ts: Table, *, mission: str, target_mag: float
) -> np.ndarray:
    """Legacy ``--deathstar``: blank the pixels of catalogue stars."""
    wcs, target = _read_tpf_wcs_and_target(fname)
    return remove_stars(
        tpf,
        wcs=wcs,
        target_coord=target,
        target_mag=target_mag,
        obs_time=_read_tpf_obs_time(fname, ts),
        mission=mission,
        catalog_table=args.catalog_table,
        offline=args.offline,
        cache_dir=args.cache_dir,
        strict_hpc=args.strict_hpc,
    )


def _run_legacy(args: Namespace, fname: str) -> None:
    """Without ``--hlsp-fits``: the version 1 extraction and its file format."""
    if args.superpixels != "none":
        raise ValueError("--superpixels='contained' requires --hlsp-fits.")
    if args.uncertainty:
        warn_user("--uncertainty requires --hlsp-fits and is ignored in legacy mode.")
    if args.legacy_tv:
        warn_user("--legacy-tv is only used in --hlsp-fits mode and is ignored in legacy mode.")

    def say(*message: Any) -> None:
        if not args.quiet:
            print(*message)

    mission, sector, quarter, file_campaign = _read_tpf_header_context(fname)
    is_k2 = mission != "TESS" and sector is None and quarter is None
    campaign = _first_given(args.campaign, file_campaign, 4)
    mission = mission or ("K2" if is_k2 else "TESS")

    tpf, ts = read_tpf(fname)
    if is_k2 and campaign in _CAMPAIGNS_WITH_BAD_DATA:
        keep = _k2_campaign_time_mask(ts["time"], campaign)
        tpf, ts = tpf[keep, :, :], ts[keep]
    say(f"Loaded {args.fname}!")
    start = clock()

    if args.deathstar:  # before the annulus blanks the core of the star
        target_mag = _read_tpf_header_mag(fname)
        if target_mag is None:
            target_mag = estimate_target_mag(flux=tpf, mission=mission)
    if args.rr is not None:
        rmin, rmax = args.rr
        say("Getting annulus from", rmin, "to", rmax)
        tpf = get_annulus(tpf, rmin, rmax)
        say("Using", np.sum(np.isfinite(tpf[0, :, :])), "pixels")
    if args.deathstar:
        say("Removing background stars")
        tpf = _remove_background_stars(args, fname, tpf, ts, mission=mission, target_mag=target_mag)

    fit = functools.partial(
        do_lc,
        sub=args.sub,
        maxiter=args.maxiter,
        random_init=args.random_init,
        thresh=0.8 if args.thresh is None else args.thresh,
        minflux=100.0 if args.minflux is None else args.minflux,
        analytic=args.analytic,
        sigclip=args.sigclip,
        verbose=not args.quiet,
        objective=args.objective,
        lag=args.lag,
        mission="tess" if mission == "TESS" else "kepler",
        bitmask=args.bitmask,
    )
    if args.do_split:
        indices = _split_indices(
            np.asarray(ts["time"], dtype=np.float64),
            split_times=args.splits,
            split_cadences=args.split_cadences,
            campaign=campaign,
        )
        say("First doing one run to establish weights")
        whole = fit(tpf, ts, (None, None))[3]["weightmap"]
        say("Splitting at cadence indices", indices)
        bounds = [None, *indices, None]
        parts = [
            fit(tpf, ts, segment, w_init=None if args.random_init else whole)
            for segment in zip(bounds[:-1], bounds[1:], strict=True)
        ]
        ts = stitch([part[1] for part in parts])
        weightmap = np.mean([part[3]["weightmap"] for part in parts], axis=0)
    else:
        say("Not splitting")
        _, ts, _, wmap, _ = fit(tpf, ts, (None, None))
        weightmap = wmap["weightmap"]
    if not args.quiet:
        print_time(clock() - start)

    flux = ts["corr_flux"][:]
    finite = flux[np.isfinite(flux)]
    variation = diff_1(finite / np.nanmedian(flux)) / float(np.size(finite))
    say(f"Total variation per point (first order): {variation:f} ")
    _attach_trend_and_whitened(ts)

    columns = [fits.Column(name=key, format="D", array=ts[key]) for key in ts.keys()]
    hdul = fits.HDUList([fits.PrimaryHDU(weightmap.T), fits.BinTableHDU.from_columns(columns)])
    hdul.writeto(_output_name(args), overwrite=True)
    say(f"Saved halo-corrected light curve to {_output_name(args)}")

    if args.do_plot:
        _save_plot(
            args,
            ts,
            np.nansum(tpf, axis=0),
            np.ma.array(weightmap, mask=np.isnan(weightmap)),
            sector=sector,
            quarter=quarter,
            campaign=campaign,
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ``halo`` command."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.solver == "lp":
        if not args.hlsp_fits:
            ap.error("--solver lp requires --hlsp-fits (legacy CLI mode is unsupported).")
        problem = lp_option_error(_optim_config(args), superpixels=args.superpixels, cli=True)
        if problem is not None:
            ap.error(problem)
    if not exists(args.save_dir):
        raise FileNotFoundError(f"Save directory {args.save_dir!r} does not exist.")
    if args.deathstar and args.catalog_table is None and not args.offline:
        args.cache_dir = resolve_cache_dir(args.cache_dir, strict_hpc=args.strict_hpc, create=True)

    fname = join(args.data_dir, args.fname) if args.data_dir else args.fname
    if args.hlsp_fits:
        _run_hlsp(args, fname)
    else:
        _run_legacy(args, fname)


if __name__ == "__main__":
    main()
