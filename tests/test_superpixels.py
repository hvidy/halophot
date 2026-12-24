"""Tests for contained-column superpixels (T-S1 through T-S5, unit arithmetic, null calibration)."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import warnings
from pathlib import Path
from typing import Any

import lightkurve as lk
import numpy as np
import pytest
from astropy.io import fits
from astropy.timeseries import LombScargle
from lightkurve.targetpixelfile import TessTargetPixelFile
from scipy import optimize

from halophot import cli
from halophot._contract import BkgCovariance, write_tessbkgd_provenance
from halophot.lightcurve import (
    HaloQuality,
    extract_halo_lightcurve,
    write_lightcurve_fits,
)
from halophot.masking import MaskConfig
from halophot.objectives import compute_step_mask
from halophot.observation import Cube
from halophot.optimise import OptimConfig, _compute_charbonnier_eps_eff, optimise_halo
from halophot.segments import join_segments
from halophot.superpixels import (
    DEFAULT_TESS_FULL_WELL_RATE_E_PER_S,
    ENVELOPE_PERCENTILE,
    GAIN_ERROR_PER_SHARE,
    SAT_WELL_FRACTION,
    TRAIL_LOW_WELL_FRACTION,
    SuperpixelReport,
    _Column,
    _consecutive,
    _Envelope,
    _envelope,
    _from_star_row,
    _half_responses,
    _Levels,
    _response,
    _star_row,
    _step_scatter,
    build_superpixel_units,
    solve_in_contribution_space,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
K2_TPF_FIXTURE_PATH = REPO_ROOT / "data" / "ktwo200128910-c111_lpd-targ.fits.gz"


# ---------------------------------------------------------------------------
# Helpers: synthetic TESS bleed-column detector simulator and LP test oracle
# ---------------------------------------------------------------------------


def _bleed_columns(arr_pad: np.ndarray, cap: float, *, sloping_share: bool = False) -> np.ndarray:
    """Vectorized 1D column bleed along the last axis of ``arr_pad`` ``(..., ny_pad)``.

    Excess above ``cap`` at each saturated pixel splits into a share that moves to lower rows and
    a rest that moves to higher rows, and fills the nearest unsaturated headroom up to ``cap``,
    conserving total pre-crop column charge to machine precision whenever the bleed stays inside
    the padded grid.

    The share is one half. With ``sloping_share`` it falls slowly as the surplus of the column
    grows, ``min(0.5, 0.5 * (surplus_rows / 20) ** -0.07)`` with the surplus in full wells: the
    lower half of a long trail then responds by about 0.93 to a change in brightness, and the
    upper half by more than 1.
    """
    arr = np.asarray(arr_pad, dtype=np.float64)
    ny_pad = arr.shape[-1]
    excess = np.maximum(arr - cap, 0.0)
    out = np.minimum(arr, cap)
    share: float | np.ndarray = 0.5
    if sloping_share:
        surplus_rows = np.sum(excess, axis=-1, keepdims=True) / cap
        share = 0.5 * (np.maximum(surplus_rows, 20.0) / 20.0) ** -0.07
    excess_down = share * excess
    excess_up = excess - excess_down

    carry_up = np.zeros(arr.shape[:-1], dtype=np.float64)
    for r in range(ny_pad):
        headroom = cap - out[..., r]
        deposit = np.minimum(carry_up, headroom)
        out[..., r] += deposit
        carry_up = (carry_up - deposit) + excess_up[..., r]

    carry_dn = np.zeros(arr.shape[:-1], dtype=np.float64)
    for r in range(ny_pad - 1, -1, -1):
        headroom = cap - out[..., r]
        deposit = np.minimum(carry_dn, headroom)
        out[..., r] += deposit
        carry_dn = (carry_dn - deposit) + excess_down[..., r]

    return out


def _make_tess_tpf(
    flux: np.ndarray,
    times_btjd: np.ndarray,
    *,
    flux_err: np.ndarray | None = None,
    flux_bkg: np.ndarray | None = None,
    pos_corr1: np.ndarray | None = None,
    pos_corr2: np.ndarray | None = None,
    quality: np.ndarray | None = None,
    smear_err: np.ndarray | None = None,
    bkg_cov: BkgCovariance | None = None,
    bkg_used_mask: np.ndarray | None = None,
    bkgsub: bool = True,
    dt_days: float = 120.0 / 86400.0,
    ccd_row0: int | None = None,
    full_well_header: float | None = None,
) -> TessTargetPixelFile:
    """Construct an in-memory ``TessTargetPixelFile`` with HALOCVER=1 metadata."""
    n_cad, ny, nx = flux.shape
    dim_str = f"({nx},{ny})"
    cols = [
        fits.Column(
            "TIME",
            "D",
            unit="BJD - 2457000, days",
            array=np.asarray(times_btjd, dtype=np.float64),
        ),
        fits.Column("CADENCENO", "J", array=np.arange(1, n_cad + 1, dtype=np.int32)),
        fits.Column(
            "FLUX",
            f"{ny * nx}E",
            unit="e-/s",
            dim=dim_str,
            array=np.asarray(flux, dtype=np.float32),
        ),
        fits.Column(
            "FLUX_ERR",
            f"{ny * nx}E",
            unit="e-/s",
            dim=dim_str,
            array=np.asarray(
                flux_err if flux_err is not None else np.ones_like(flux, dtype=np.float32),
                dtype=np.float32,
            ),
        ),
        fits.Column(
            "FLUX_BKG",
            f"{ny * nx}E",
            unit="e-/s",
            dim=dim_str,
            array=np.asarray(
                flux_bkg if flux_bkg is not None else np.zeros_like(flux, dtype=np.float32),
                dtype=np.float32,
            ),
        ),
        fits.Column(
            "QUALITY",
            "J",
            array=np.asarray(
                quality if quality is not None else np.zeros(n_cad, dtype=np.int32),
                dtype=np.int32,
            ),
        ),
        fits.Column(
            "POS_CORR1",
            "E",
            unit="pixel",
            array=np.asarray(
                pos_corr1 if pos_corr1 is not None else np.zeros(n_cad, dtype=np.float32),
                dtype=np.float32,
            ),
        ),
        fits.Column(
            "POS_CORR2",
            "E",
            unit="pixel",
            array=np.asarray(
                pos_corr2 if pos_corr2 is not None else np.zeros(n_cad, dtype=np.float32),
                dtype=np.float32,
            ),
        ),
    ]
    if smear_err is not None:
        cols.append(
            fits.Column(
                "SMEAR_ERR",
                f"{nx}E",
                unit="e-/s",
                dim=f"({nx})",
                array=np.asarray(smear_err, dtype=np.float32),
            )
        )

    prim = fits.PrimaryHDU()
    prim.header["MISSION"] = "TESS"
    prim.header["TELESCOP"] = "TESS"
    prim.header["INSTRUME"] = "TESS Photometer"
    prim.header["OBJECT"] = "SYNTHETIC_BLEED"
    prim.header["TICID"] = 999999999
    prim.header["SECTOR"] = 20
    prim.header["HALOCVER"] = 1
    prim.header["BKGSUB"] = bool(bkgsub)
    if full_well_header is not None:
        prim.header["FULLWELL"] = float(full_well_header)

    tbl = fits.BinTableHDU.from_columns(cols, name="PIXELS")
    tbl.header["BJDREFI"] = 2457000
    tbl.header["BJDREFF"] = 0.0
    tbl.header["TIMEDEL"] = float(dt_days)
    tbl.header["HALOCVER"] = 1
    tbl.header["BKGSUB"] = bool(bkgsub)
    if ccd_row0 is not None:
        tbl.header["2CRV4P"] = int(ccd_row0)

    ap = fits.ImageHDU(data=np.ones((ny, nx), dtype=np.int32), name="APERTURE")
    hdul = fits.HDUList([prim, tbl, ap])
    if bkg_cov is not None:
        bg_mask = (
            np.asarray(bkg_used_mask, dtype=bool)
            if bkg_used_mask is not None
            else np.zeros((ny, nx), dtype=bool)
        )
        write_tessbkgd_provenance(hdul, bkg_cov.basis, bkg_cov.chol, bg_mask)
    return TessTargetPixelFile(hdul)


def _simulate_tess_bleed_tpf(
    *,
    seed: int = 20261220,
    n_cad: int = 360,
    ny: int = 80,
    nx: int = 15,
    a_inj: float = 5.0e-3,
    nu_hz: float = 800.0e-6,
    f_star: float = 1.45e7,
    row_c: float = 29.0,
    col_c: float = 7.0,
    sky: float = 250.0,
    full_well_rate: float = 1.0e5,
    pad_lo: int = 40,
    pad_hi: int = 40,
    sloping_share: bool = False,
    psf_sigma: float = 0.85,
) -> dict[str, Any]:
    """Simulate a bright *TESS* TPF with Moffat+Gaussian PSF, sub-cadence jitter, and bleed.

    The bleed is symmetric unless ``sloping_share`` is set (:func:`_bleed_columns`). ``psf_sigma``
    is the width of the core of the image, in pixels.

    The star centre ``(row_c, col_c)`` is placed asymmetrically in ``ny`` so the
    central column genuinely bleeds past stamp row 0 (``EDGE`` with marginal gain
    ``gamma ~ 0.54``), while the four flanking saturated columns stay contained
    inside the stamp and the unsaturated halo covers ``M ~ 50 << N_cad`` pixels.
    """
    rng = np.random.default_rng(seed)
    dt_sec = 120.0
    dt_days = dt_sec / 86400.0
    times_btjd = 1800.0 + np.arange(n_cad, dtype=np.float64) * dt_days
    t_days = times_btjd - times_btjd[0]
    t_sec = t_days * 86400.0

    signal = 1.0 + a_inj * np.sin(2.0 * np.pi * nu_hz * t_sec)
    dx = 0.04 * np.sin(2.0 * np.pi * t_days / 0.19) + 0.01 * rng.standard_normal(n_cad)
    dy = 0.04 * np.cos(2.0 * np.pi * t_days / 0.23 + 0.4) + 0.01 * rng.standard_normal(n_cad)

    ny_pad = ny + pad_lo + pad_hi
    rr_pad = np.arange(ny_pad, dtype=np.float64)
    cc_pad = np.arange(nx, dtype=np.float64)
    row_c_pad = row_c + float(pad_lo)
    cap = full_well_rate - sky

    def _psf_grid(rc: float, cc: float) -> np.ndarray:
        r2 = np.square(rr_pad[:, None] - rc) + np.square(cc_pad[None, :] - cc)
        prof = np.exp(-r2 / (2.0 * psf_sigma**2)) + 4.0e-4 * np.power(1.0 + r2 / (2.2**2), -1.75)
        return prof / float(np.sum(prof))

    def _bleed_static(scale_factor: float) -> np.ndarray:
        raw_pad = (f_star * scale_factor) * _psf_grid(row_c_pad, col_c)
        bled = _bleed_columns(raw_pad.T, cap, sloping_share=sloping_share).T
        return bled[pad_lo : pad_lo + ny, :]

    # Vectorized sub-cadence PSF integration over 4 micro-steps per cadence.
    sub_steps = np.array([-0.375, -0.125, 0.125, 0.375], dtype=np.float64)
    sub_dx = 0.02 * np.sin(2.0 * np.pi * sub_steps)
    sub_dy = 0.02 * np.cos(2.0 * np.pi * sub_steps)

    acc_pad = np.zeros((n_cad, ny_pad, nx), dtype=np.float64)
    for dxs, dys in zip(sub_dx, sub_dy, strict=True):
        dr2 = np.square(rr_pad[None, :, None] - (row_c_pad + dy[:, None, None] + dys))
        dc2 = np.square(cc_pad[None, None, :] - (col_c + dx[:, None, None] + dxs))
        r2 = dr2 + dc2
        prof = np.exp(-r2 / (2.0 * psf_sigma**2)) + 4.0e-4 * np.power(1.0 + r2 / (2.2**2), -1.75)
        prof /= np.sum(prof, axis=(1, 2), keepdims=True)
        acc_pad += prof
    acc_pad *= (f_star / float(sub_steps.size)) * signal[:, None, None]

    # Bleed operates along the last axis (rows): transpose (N_cad, ny_pad, nx) -> (N_cad, nx, ny_pad).
    bled_all = _bleed_columns(np.swapaxes(acc_pad, 1, 2), cap, sloping_share=sloping_share)
    sub_clean = np.swapaxes(bled_all, 1, 2)[:, pad_lo : pad_lo + ny, :]

    # Fixed-pointing noiseless cube for intrinsic unit gain & EDGE marginal-fraction checks.
    static_psf = _psf_grid(row_c_pad, col_c)
    raw_nojit = (f_star * signal)[:, None, None] * static_psf[None, :, :]
    bled_nojit = _bleed_columns(np.swapaxes(raw_nojit, 1, 2), cap, sloping_share=sloping_share)
    sub_nojit = np.swapaxes(bled_nojit, 1, 2)[:, pad_lo : pad_lo + ny, :]

    cal_true = sub_clean + sky
    sigma_pix = np.sqrt(np.maximum(cal_true * dt_sec, 0.0) + 8.5**2) / dt_sec
    cal_noisy = cal_true + rng.normal(0.0, sigma_pix)
    sub_noisy = cal_noisy - sky
    bkg_cube = np.full_like(sub_noisy, sky)

    tpf = _make_tess_tpf(
        sub_noisy,
        times_btjd,
        flux_err=sigma_pix,
        flux_bkg=bkg_cube,
        pos_corr1=dx,
        pos_corr2=dy,
        bkgsub=True,
        dt_days=dt_days,
    )
    return {
        "tpf": tpf,
        "times_btjd": times_btjd,
        "t_sec": t_sec,
        "sub_clean": sub_clean,
        "sub_nojit": sub_nojit,
        "sub_noisy": sub_noisy,
        "sigma_pix": sigma_pix,
        "bkg_cube": bkg_cube,
        "dx": dx,
        "dy": dy,
        "bleed_static": _bleed_static,
        "a_inj": a_inj,
        "nu_hz": nu_hz,
        "dt_days": dt_days,
        "sky": sky,
        "full_well_rate": full_well_rate,
    }


def _fit_sinusoid_amplitude(t_sec: np.ndarray, y_norm: np.ndarray, nu_hz: float) -> float:
    """Fit ``a0 + a_cos cos(2 pi nu t) + a_sin sin(2 pi nu t)`` and return amplitude."""
    phase = 2.0 * np.pi * nu_hz * t_sec
    design = np.column_stack([np.ones_like(t_sec), np.cos(phase), np.sin(phase)])
    coef, *_ = np.linalg.lstsq(design, y_norm, rcond=None)
    return float(math.hypot(coef[1], coef[2]))


def _solve_exact_tv_lp_charnes_cooper(
    design: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact global TV linear programme test oracle (Charnes-Cooper via HiGHS)."""
    p_mat = np.asarray(design, dtype=np.float64)
    step_mask = compute_step_mask(times, lag=1, gap_tol=0.25)
    dp = (p_mat[:, 1:] - p_mat[:, :-1])[:, step_mask]
    n_feat, n_steps = dp.shape
    p_mean = np.mean(p_mat, axis=1)

    c = np.concatenate([np.zeros(n_feat, dtype=np.float64), np.full(n_steps, 1.0 / n_steps)])
    eye_s = np.eye(n_steps, dtype=np.float64)
    a_ub = np.block(
        [
            [dp.T, -eye_s],
            [-dp.T, -eye_s],
        ]
    )
    b_ub = np.zeros(2 * n_steps, dtype=np.float64)
    a_eq = np.concatenate([p_mean, np.zeros(n_steps, dtype=np.float64)])[None, :]
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, None)] * (n_feat + n_steps)

    res = optimize.linprog(
        c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs"
    )
    assert res.success, f"HiGHS LP oracle failed: {res.message}"
    y = res.x[:n_feat]
    w_lp = y / float(np.sum(y))
    raw_lp = w_lp @ p_mat
    lc_lp = raw_lp / float(np.mean(raw_lp))
    tv_lp = float(np.mean(np.abs(np.diff(lc_lp)[step_mask])))
    return w_lp, lc_lp, tv_lp


# ---------------------------------------------------------------------------
# T-S1: Synthetic bleed-stamp gain recovery and 5% validity rule
# ---------------------------------------------------------------------------


def test_ts1_low_jitter_smoke_gain_recovery_and_five_percent_validity_rule() -> None:
    """T-S1 low-jitter smoke test (NOT a realistic-jitter test).

    The synthetic stamp uses far smaller pointing jitter than a real TESS sector, so the
    unit gain of 1 checked here is only a smoke test of the arithmetic, not evidence about
    real data. Checks: contained gain=1, EDGE marginal gain, <5% amplitude recovery, and
    the 5% validity rule.
    """
    sim = _simulate_tess_bleed_tpf()
    tpf = sim["tpf"]
    sub_nojit = sim["sub_nojit"]
    t_sec = sim["t_sec"]
    a_inj = sim["a_inj"]
    nu_hz = sim["nu_hz"]

    lc = extract_halo_lightcurve(tpf, superpixels="contained")
    report: SuperpixelReport = lc.meta["SUPERPIXEL_REPORT"]
    by_col = {u.col: u for u in report.units}

    # 1. Classification: central col 7 is EDGE; flanking columns 5, 6, 8, 9 are CONTAINED & offered.
    assert 7 in by_col
    assert by_col[7].classification == "EDGE"
    assert by_col[7].offered is False
    assert by_col[7].drop_reason == "edge"
    for col in (5, 6, 8, 9):
        assert col in by_col, f"Expected saturated column {col} in report, got {sorted(by_col)}"
        assert by_col[col].classification == "CONTAINED"
        assert by_col[col].offered is True
        assert by_col[col].drop_reason == ""
    assert report.contained_weight_contribution > 0.5

    # 2. Contained unit gain = 1 on noiseless column sums (<= 1e-3 residual).
    for u in report.units:
        if u.offered:
            unit_clean = np.sum(sub_nojit[:, u.row_lo : u.row_hi + 1, u.col], axis=1)
            unit_norm = unit_clean / float(np.mean(unit_clean))
            a_unit = _fit_sinusoid_amplitude(t_sec, unit_norm, nu_hz)
            assert abs(a_unit / a_inj - 1.0) <= 1.0e-3

    # 3. EDGE unit gain equals simulated marginal fraction (< 0.85, within 0.02).
    u_edge = by_col[7]
    edge_slice = slice(u_edge.row_lo, u_edge.row_hi + 1)
    edge_clean = np.sum(sub_nojit[:, edge_slice, 7], axis=1)
    a_edge = _fit_sinusoid_amplitude(t_sec, edge_clean / float(np.mean(edge_clean)), nu_hz)
    gamma_meas = a_edge / a_inj

    f_hi = float(np.sum(sim["bleed_static"](1.005)[edge_slice, 7]))
    f_lo = float(np.sum(sim["bleed_static"](0.995)[edge_slice, 7]))
    f_0 = float(np.sum(sim["bleed_static"](1.000)[edge_slice, 7]))
    gamma_sim = (f_hi - f_lo) / (0.01 * f_0)
    assert gamma_meas < 0.85
    assert abs(gamma_meas - gamma_sim) <= 0.02

    # 4. Contained-mode amplitude recovery within 5% (science requirement).
    inl = np.asarray(lc["inlier_mask"], dtype=bool)
    f_lc = np.asarray(getattr(lc.flux, "value", lc.flux), dtype=np.float64)
    ok = inl & np.isfinite(f_lc)
    a_rec = _fit_sinusoid_amplitude(t_sec[ok], f_lc[ok] / float(np.mean(f_lc[ok])), nu_hz)
    assert abs(a_rec - a_inj) / a_inj <= 0.05

    # 5. 5% validity rule: inject burst into the upper outer 3 rows (strictly away from edge zone).
    u6 = by_col[6]
    outer_rows = slice(u6.row_hi - 2, u6.row_hi + 1)

    # Case <= 5% (10 of 360 cadences = 2.8%): unit stays offered, 10 cadences dropped with bit 256.
    sub_3pct = sim["sub_noisy"].copy()
    sub_3pct[40:50, outer_rows, 6] += 3.0e4
    tpf_3pct = _make_tess_tpf(
        sub_3pct,
        sim["times_btjd"],
        flux_err=sim["sigma_pix"],
        flux_bkg=sim["bkg_cube"],
        pos_corr1=sim["dx"],
        pos_corr2=sim["dy"],
        bkgsub=True,
        dt_days=sim["dt_days"],
    )
    lc_3pct = extract_halo_lightcurve(tpf_3pct, superpixels="contained")
    rep_3pct = {u.col: u for u in lc_3pct.meta["SUPERPIXEL_REPORT"].units}
    assert rep_3pct[6].offered is True
    f_3pct = np.asarray(getattr(lc_3pct.flux, "value", lc_3pct.flux), dtype=np.float64)
    q_3pct = np.asarray(lc_3pct["halo_quality"], dtype=np.int64)
    assert np.isnan(f_3pct[40:50]).all()
    assert np.all((q_3pct[40:50] & int(HaloQuality.SUPERPIXEL_INVALID)) != 0)
    assert lc_3pct.meta["SPNINV"] == 10

    # Case > 5% (30 of 360 cadences = 8.3%): col 6 dropped, cols 5/8/9 remain offered, cadences kept.
    sub_8pct = sim["sub_noisy"].copy()
    sub_8pct[40:70, outer_rows, 6] += 3.0e4
    tpf_8pct = _make_tess_tpf(
        sub_8pct,
        sim["times_btjd"],
        flux_err=sim["sigma_pix"],
        flux_bkg=sim["bkg_cube"],
        pos_corr1=sim["dx"],
        pos_corr2=sim["dy"],
        bkgsub=True,
        dt_days=sim["dt_days"],
    )
    lc_8pct = extract_halo_lightcurve(tpf_8pct, superpixels="contained")
    rep_8pct = {u.col: u for u in lc_8pct.meta["SUPERPIXEL_REPORT"].units}
    assert rep_8pct[6].offered is False
    assert rep_8pct[6].drop_reason == "invalid_cadence_fraction"
    for col in (5, 8, 9):
        assert rep_8pct[col].offered is True
    f_8pct = np.asarray(getattr(lc_8pct.flux, "value", lc_8pct.flux), dtype=np.float64)
    assert np.all(np.isfinite(f_8pct[40:70]))


# ---------------------------------------------------------------------------
# T-S3: Switch-off and zero-eligible-units bit identity
# ---------------------------------------------------------------------------


def test_ts3_switch_off_and_zero_eligible_units_are_bit_identical(tmp_path: Path) -> None:
    """T-S3: Default off and zero-offered fallback are bit-for-bit identical (0 ULP)."""
    mini_k2 = tmp_path / "mini_k2_ts3.fits"
    with fits.open(K2_TPF_FIXTURE_PATH) as hdul:
        hdul[1].data = hdul[1].data[:100].copy()
        hdul.writeto(mini_k2, overwrite=True)

    k2_tpf = lk.read(str(mini_k2))
    lc_default = extract_halo_lightcurve(k2_tpf, halo_fraction=None)
    lc_none = extract_halo_lightcurve(k2_tpf, halo_fraction=None, superpixels="none")

    assert np.array_equal(np.asarray(lc_default.flux), np.asarray(lc_none.flux), equal_nan=True)
    assert np.array_equal(
        np.asarray(lc_default.flux_err), np.asarray(lc_none.flux_err), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(lc_default.meta["WEIGHTMAP"]),
        np.asarray(lc_none.meta["WEIGHTMAP"]),
        equal_nan=True,
    )
    assert np.array_equal(
        np.asarray(lc_default["halo_quality"]),
        np.asarray(lc_none["halo_quality"]),
    )
    assert "SUPERPIXEL_REPORT" not in lc_none.meta
    assert "SPMODE" not in lc_none.meta
    assert "flux_err_empirical" not in lc_none.colnames

    f1 = tmp_path / "k2_default.fits"
    f2 = tmp_path / "k2_none.fits"
    lc_default.to_fits(f1, overwrite=True)
    lc_none.to_fits(f2, overwrite=True)
    with fits.open(f1) as h1, fits.open(f2) as h2:
        assert [h.name for h in h1] == [h.name for h in h2]
        assert "SUPERPIXELS" not in h2
        assert "SPMODE" not in h2[0].header
        assert [c.name for c in h1[1].columns] == [c.name for c in h2[1].columns]
        assert "FLUX_ERR_EMP" not in {c.name.upper() for c in h2[1].columns}
        assert np.array_equal(h1[1].data["FLUX"], h2[1].data["FLUX"], equal_nan=True)

    # Synthetic TESS stamp where only col 7 saturates and bleeds across all rows 0..79 (EDGE).
    rng = np.random.default_rng(703)
    n_cad, ny, nx = 120, 80, 15
    dt_days = 120.0 / 86400.0
    times = 1900.0 + np.arange(n_cad, dtype=np.float64) * dt_days
    rr, cc = np.indices((ny, nx), dtype=np.float64)
    r2 = np.square(rr - 40.0) + np.square(cc - 7.0)
    halo = 2.0e4 * np.power(r2 + 2.0, -1.1)
    sky = 30.0
    cube = (
        halo[None, :, :]
        * (1.0 + 1e-3 * np.sin(2.0 * np.pi * (times - times[0]) / 0.15))[:, None, None]
    )
    cube[:, :, 7] = 1.05e5 - sky  # bleeds through rows 0..79 -> EDGE
    cube = cube + rng.normal(0.0, 4.0, size=cube.shape)
    tpf_all_edge = _make_tess_tpf(
        cube,
        times,
        flux_err=np.full_like(cube, 4.0),
        flux_bkg=np.full_like(cube, sky),
        bkgsub=True,
        dt_days=dt_days,
    )

    lc_none_tess = extract_halo_lightcurve(tpf_all_edge, superpixels="none")
    lc_zero_offered = extract_halo_lightcurve(tpf_all_edge, superpixels="contained")

    assert lc_zero_offered.meta["SPNCONT"] == 0
    assert lc_zero_offered.meta["SPNEDGE"] == 1
    assert np.array_equal(
        np.asarray(lc_zero_offered.flux), np.asarray(lc_none_tess.flux), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(lc_zero_offered.flux_err), np.asarray(lc_none_tess.flux_err), equal_nan=True
    )
    assert np.array_equal(
        np.asarray(lc_zero_offered.meta["WEIGHTMAP"]),
        np.asarray(lc_none_tess.meta["WEIGHTMAP"]),
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# T-S4: 20-s vs 2-min cosmic-ray trimming comparison
# ---------------------------------------------------------------------------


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

    step_ok = _consecutive(t_matched)
    sigma_hf = np.array(
        [_step_scatter(slow_matched[k] / denom[k], step_ok) for k in range(k_units)],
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


def test_ts4_binned_fast_vs_2min_with_trim_jitter() -> None:
    """T-S4: Synthetic verification of the 20-s vs 2-min comparison helper."""
    rng = np.random.default_rng(404)
    n_slow = 100
    n_sub = 6
    n_fast = n_slow * n_sub
    levels = np.array([5.0e6, 1.2e7, 2.5e7], dtype=np.float64)
    t0 = 2500.0
    t_slow = t0 + (np.arange(n_slow, dtype=np.float64) + 0.5) * (120.0 / 86400.0)
    offsets_sec = np.array([-50.0, -30.0, -10.0, 10.0, 30.0, 50.0], dtype=np.float64)
    t_fast = (t_slow[:, None] + offsets_sec[None, :] / 86400.0).ravel()

    base_fast = levels[:, None] * (1.0 + 3e-4 * np.sin(2.0 * np.pi * (t_fast - t0) / 0.12))[None, :]
    f_fast = base_fast + rng.normal(0.0, np.sqrt(levels / 20.0)[:, None], size=(3, n_fast))
    binned_exact = np.mean(f_fast.reshape(3, n_slow, n_sub), axis=2)
    trim_jitter_rel = 15.0e-6
    trim_noise = rng.normal(0.0, trim_jitter_rel, size=(3, n_slow))
    trim_noise -= np.mean(trim_noise, axis=1, keepdims=True)
    f_slow = binned_exact * (1.0 + trim_noise)

    res = compare_binned_fast_vs_2min_units(t_fast, f_fast, t_slow, f_slow)
    assert int(res["n_matched"]) == 100
    assert float(np.max(np.abs(res["mean_diff_over_mean"]))) < 1.0e-4
    expected_phot = 1.0 / np.sqrt(levels * 120.0)
    expected_ratio = np.std(trim_noise, axis=1) / expected_phot
    assert np.allclose(res["rms_diff_over_photon_noise"], expected_ratio, rtol=0.10)


# ---------------------------------------------------------------------------
# T-S5: Package solver matches exact HiGHS LP on column units and halo pixels
# ---------------------------------------------------------------------------


def _simulate_units_and_halo_design(
    *,
    n_units: int = 8,
    n_halo: int = 6,
    n_cad: int = 150,
    seed: int = 505,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(design, times_btjd, sigma_e)`` for the solver check, all rates in e-/s.

    The first ``n_units`` rows of ``design`` stand for contained column sums and the other
    ``n_halo`` rows for halo pixels. All rows see the same star and the same pointing
    motion, each with its own brightness, sensitivity to motion and noise.
    """
    rng = np.random.default_rng(seed)
    dt_sec = 120.0
    times_btjd = 1800.0 + np.arange(n_cad) * dt_sec / 86400.0
    t_sec = np.arange(n_cad) * dt_sec

    # A smooth stellar signal shared by every row: two sinusoids, of order 100 ppm.
    star = 1.0 + 3e-4 * np.sin(2 * np.pi * t_sec / 5400.0)
    star += 1e-4 * np.sin(2 * np.pi * t_sec / 2300.0)

    # Pointing motion in pixels: a periodic wobble, a slow drift and random jitter.
    wobble = 2 * np.pi * t_sec / 4000.0
    motion = np.array([np.sin(wobble), np.cos(wobble) + t_sec / t_sec[-1]])
    motion = 0.02 * motion + 0.005 * rng.standard_normal((2, n_cad))

    # Column sums are bright and barely react to motion; halo pixels are faint and react a lot.
    mean_rate = 10.0 ** np.concatenate(
        [rng.uniform(5.3, 6.2, n_units), rng.uniform(2.7, 3.9, n_halo)]
    )
    per_pixel_moved = np.concatenate(  # fractional flux change per pixel of motion
        [rng.uniform(-0.02, 0.02, (n_units, 2)), rng.uniform(-0.2, 0.2, (n_halo, 2))]
    )

    # Photon noise of one cadence, raised by a different factor in each row.
    sigma_e = rng.uniform(1.0, 2.0, n_units + n_halo) * np.sqrt(mean_rate / dt_sec)

    design = mean_rate[:, None] * star * (1.0 + per_pixel_moved @ motion)
    design += sigma_e[:, None] * rng.standard_normal(design.shape)
    return design, times_btjd, sigma_e


def test_ts5_package_solver_matches_exact_lp_on_column_units_and_halo_pixels() -> None:
    """T-S5: Contribution-space L-BFGS matches exact HiGHS LP within 1% TV and 1-cadence noise."""
    n_units = 8
    p_mat, times, sigma_e = _simulate_units_and_halo_design(n_units=n_units)
    cfg = OptimConfig(objective="tv", lag=1, sigclip=False)
    step_mask = compute_step_mask(times, lag=1, gap_tol=0.25)

    _, lc_lp, tv_lp = _solve_exact_tv_lp_charnes_cooper(p_mat, times)

    fit, contrib = solve_in_contribution_space(p_mat, times, config=cfg)
    lc_fit = fit.raw_flux / float(np.mean(fit.raw_flux))
    tv_fit = float(np.mean(np.abs(np.diff(lc_fit)[step_mask])))
    sigma_phot_rel = float(
        np.sqrt(np.sum(np.square(fit.weights * sigma_e))) / float(np.mean(fit.raw_flux))
    )

    # 1. TV within 1% of exact global LP minimum.
    assert (tv_fit - tv_lp) / tv_lp <= 0.01
    assert tv_fit >= tv_lp * (1.0 - 1e-6)

    # 2. Light curve agreement below 1-cadence propagated photon noise.
    assert float(np.std(lc_fit - lc_lp)) <= 1.0 * sigma_phot_rel
    assert math.isclose(float(np.sum(contrib)), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    # 3. Halo-only equivalence against direct optimise_halo.
    p_halo = p_mat[n_units:]
    _, _, tv_lp_halo = _solve_exact_tv_lp_charnes_cooper(p_halo, times)
    fit_cs_h, _ = solve_in_contribution_space(p_halo, times, config=cfg)
    fit_raw_h = optimise_halo(p_halo, times, config=cfg)
    lc_cs_h = fit_cs_h.raw_flux / float(np.mean(fit_cs_h.raw_flux))
    lc_raw_h = fit_raw_h.raw_flux / float(np.mean(fit_raw_h.raw_flux))
    tv_cs_h = float(np.mean(np.abs(np.diff(lc_cs_h)[step_mask])))
    tv_raw_h = float(np.mean(np.abs(np.diff(lc_raw_h)[step_mask])))
    assert abs(tv_cs_h - tv_raw_h) / tv_lp_halo <= 0.005


# ---------------------------------------------------------------------------
# Unit arithmetic, preconditions, error budget, multi-run, CCD edge, FITS I/O
# ---------------------------------------------------------------------------


def test_unit_arithmetic_preconditions_error_budget_and_gap_tv(tmp_path: Path) -> None:
    """Verify exact E1 arithmetic, single bkg subtraction, coherent error scaling, and preconditions."""
    # 1. Exact E1 arithmetic on a (20, 60, 5) synthetic stamp with known full_well_rate=1e5.
    n_cad, ny, nx = 20, 60, 5
    cube_e1 = np.full((n_cad, ny, nx), 200.0, dtype=np.float64)
    cube_e1[:, 25:28, 2] = 9.0e4  # core [25, 27] >= 0.8 * 1e5
    cube_e1[:, 23:25, 2] = 2.0e4  # trail >= 0.1 * 1e5
    cube_e1[:, 28:30, 2] = 2.0e4  # trail >= 0.1 * 1e5
    # Rows 22, 21, 20 and 30, 31, 32 are < 1e4 -> 3 consecutive low rows end at 20 and 32
    # + 10-row margin -> row_lo == 10, row_hi == 42, n_rows == 33.
    rep_e1, mask_e1, inv_e1, gl_e1 = build_superpixel_units(
        cube_e1,
        good_cadence_mask=np.ones(n_cad, dtype=bool),
        halo_pixel_mask=np.ones((ny, nx), dtype=bool),
        bkgsub=True,
        full_well_rate=1.0e5,
    )
    assert len(rep_e1.units) == 1
    u_e1 = rep_e1.units[0]
    assert u_e1.col == 2
    assert u_e1.core_lo == 25 and u_e1.core_hi == 27
    assert u_e1.row_lo == 10 and u_e1.row_hi == 42
    assert u_e1.n_rows == 33
    assert u_e1.classification == "CONTAINED"
    assert u_e1.offered is True
    assert not np.any(mask_e1[:, 2])
    assert not np.any(inv_e1) and not np.any(gl_e1)

    # 2. Single background subtraction check: bkgsub=True vs bkgsub=False with identical sub & bkg.
    # Quantize sub2 to 0.25 e-/s increments so float32((sub + 120) - 120) == float32(sub) exactly.
    rng = np.random.default_rng(602)
    n_c2, ny2, nx2 = 80, 70, 9
    dt_2m = 120.0 / 86400.0
    t2 = 2100.0 + np.arange(n_c2, dtype=np.float64) * dt_2m
    rr2, cc2 = np.indices((ny2, nx2), dtype=np.float64)
    halo2 = 1.5e4 * np.power(np.square(rr2 - 35.0) + np.square(cc2 - 4.0) + 1.5, -1.1)
    jitter2 = 0.01 * np.sin(2.0 * np.pi * (t2 - t2[0]) / 0.07)
    sub2 = halo2[None, :, :] * (1.0 + jitter2[:, None, None])
    sub2[:, 32:38, 4] = 9.2e4  # contained saturated column
    sub2 = np.round((sub2 + rng.normal(0.0, 2.0, size=sub2.shape)) * 4.0) / 4.0
    bkg2 = np.full_like(sub2, 120.0)
    err2 = np.full_like(sub2, 5.0)

    tpf_sub_true = _make_tess_tpf(
        sub2, t2, flux_err=err2, flux_bkg=bkg2, bkgsub=True, dt_days=dt_2m
    )
    tpf_sub_false = _make_tess_tpf(
        sub2 + bkg2, t2, flux_err=err2, flux_bkg=bkg2, bkgsub=False, dt_days=dt_2m
    )
    # Contained mode needs background-subtracted FLUX: unsubtracted input is refused.
    with pytest.raises(ValueError, match="BKGSUB=True"):
        extract_halo_lightcurve(
            tpf_sub_false,
            superpixels="contained",
            sub=16,
            exclude_zero_mean_sky=False,
            sigclip=False,
        )
    lc1 = extract_halo_lightcurve(
        tpf_sub_true,
        superpixels="contained",
        sub=16,
        exclude_zero_mean_sky=False,
        sigclip=False,
    )
    assert np.all(np.isfinite(np.asarray(lc1.flux, dtype=np.float64)[lc1["inlier_mask"]]))

    # 3. Error budget scaling: two contained units with exact 2:1 length ratio (27 vs 54 rows),
    # equal mean flux, uniform SMEAR_ERR = 4.0 e-/s, and rank-1 spatially uniform BKG_CHOL = 2.0.
    rng3 = np.random.default_rng(603)
    n_c3, ny3, nx3 = 60, 100, 9
    t3 = 2200.0 + np.arange(n_c3, dtype=np.float64) * dt_2m
    # Choose power-of-2-aligned integers so float32 FITS serialization preserves exact equal means.
    col6_core_flux = 122880.0  # 15 * 8192; 28 core rows -> E1 [23, 76] = 54 rows
    col2_core_flux = 28.0 * col6_core_flux  # 1 saturated row -> E1 [37, 63] = 27 rows
    k_step = np.clip(np.round(64.0 * rng3.standard_normal(n_c3)).astype(np.int64), -100, 100)
    k_step -= int(np.round(np.mean(k_step)))
    rem = int(np.sum(k_step))
    if rem != 0:
        k_step[: abs(rem)] -= int(np.sign(rem))
    common_rel = k_step.astype(np.float64) / 1024.0
    # Apply the same common-mode fluctuation (~6% RMS) across the stamp so no convex weight
    # vector can cancel it, guaranteeing SPSCATF > 1 while keeping u1 and u2 equal in mean flux.
    sub3 = 256.0 * (1.0 + common_rel[:, None, None]) + rng3.normal(0.0, 2.0, size=(n_c3, ny3, nx3))
    sub3[:, :, 2] = 256.0 * (1.0 + common_rel[:, None])
    sub3[:, :, 6] = 256.0 * (1.0 + common_rel[:, None])
    sub3[:, 50, 2] = col2_core_flux * (1.0 + common_rel)
    sub3[:, 36:64, 6] = col6_core_flux * (1.0 + common_rel[:, None])
    # Bridge saturated row joining cols 2 and 6 so both belong to the one target blob.
    sub3[:, 50, 3:6] = col6_core_flux * (1.0 + common_rel[:, None])

    smear3 = np.full((n_c3, nx3), 4.0, dtype=np.float64)
    basis3 = np.ones((1, ny3, nx3), dtype=np.float64)
    chol3 = np.full((n_c3, 1, 1), 2.0, dtype=np.float64)
    bkg_cov3 = BkgCovariance(chol=chol3, basis=basis3)
    bg_used3 = np.zeros((ny3, nx3), dtype=bool)
    bg_used3[:5, :] = True
    fe3 = np.full((n_c3, ny3, nx3), 1.5, dtype=np.float64)
    tpf3 = _make_tess_tpf(
        sub3,
        t3,
        flux_err=fe3,
        flux_bkg=np.full_like(sub3, 40.0),
        smear_err=smear3,
        bkg_cov=bkg_cov3,
        bkg_used_mask=bg_used3,
        bkgsub=True,
        dt_days=dt_2m,
        full_well_header=1.0e5,
    )
    lc3 = extract_halo_lightcurve(
        tpf3,
        superpixels="contained",
        sub=32,
        halo_fraction=None,
        exclude_zero_mean_sky=False,
        sigclip=False,
    )
    rep3: SuperpixelReport = lc3.meta["SUPERPIXEL_REPORT"]
    by_col3 = {u.col: u for u in rep3.units}
    u1, u2 = by_col3[2], by_col3[6]
    assert u2.n_rows == 2 * u1.n_rows
    assert abs(u2.mean_flux_e_per_s - u1.mean_flux_e_per_s) / u1.mean_flux_e_per_s < 1e-6
    assert abs(u2.smear_err_rel / u1.smear_err_rel - 2.0) < 1e-10
    assert abs(u2.bkg_err_rel / u1.bkg_err_rel - 2.0) < 1e-10
    assert lc3.meta["SPSCATF"] > 1.0
    assert "flux_err_empirical" in lc3.colnames

    # FITS round-trip via both lc.to_fits and write_lightcurve_fits.
    tmp_fits = tmp_path / "sp_roundtrip.fits"
    lc3.to_fits(tmp_fits, overwrite=True)
    with fits.open(tmp_fits) as hdul:
        assert hdul[0].header["SPMODE"] == "contained"
        assert hdul[0].header["SPFWSRC"] == "header"
        assert hdul[0].header["SPNCONT"] == 5
        assert "FLUX_ERR_EMP" in {c.name.upper() for c in hdul[1].columns}
        assert "SUPERPIXELS" in hdul
        assert len(hdul["SUPERPIXELS"].data) == 5

    tmp_fits2 = tmp_path / "sp_write_fits.fits"
    write_lightcurve_fits(lc3, tmp_fits2, overwrite=True)
    with fits.open(tmp_fits2) as hdul2:
        assert hdul2[0].header["SPMODE"] == "contained"
        assert "FLUX_ERR_EMP" in {c.name.upper() for c in hdul2[1].columns}
        assert "SUPERPIXELS" in hdul2
        written = [card for card in hdul2[0].header.cards if card.keyword.startswith("SP")]

    # A light curve that carries only the report still gets its header cards.
    for card in written:
        del lc3.meta[card.keyword]
    write_lightcurve_fits(lc3, tmp_fits2, overwrite=True)
    with fits.open(tmp_fits2) as hdul2:
        again = [card for card in hdul2[0].header.cards if card.keyword.startswith("SP")]
    assert len(written) > 20
    assert [str(card) for card in again] == [str(card) for card in written]

    # Split-times compatibility (unnormalized scale anchoring + SP* header aggregation).
    lc3_split = extract_halo_lightcurve(
        tpf3,
        superpixels="contained",
        split_times=[float(t3[30])],
        normalize=False,
        sub=32,
        halo_fraction=None,
        exclude_zero_mean_sky=False,
        sigclip=False,
    )
    assert lc3_split.meta["SPMODE"] == "contained"
    assert "flux_err_empirical" in lc3_split.colnames
    assert len(lc3_split["flux_err_empirical"]) == n_c3

    # 4. Multi-run rejection & CCD-edge rejection.
    cube_multi = np.full((24, 60, 5), 200.0, dtype=np.float64)
    cube_multi[:, 18:21, 2] = 9.0e4
    cube_multi[:, 38:41, 2] = 9.0e4
    with pytest.warns(UserWarning, match="multiple saturated runs"):
        rep_multi, _, _, _ = build_superpixel_units(
            cube_multi,
            good_cadence_mask=np.ones(24, dtype=bool),
            halo_pixel_mask=np.ones((60, 5), dtype=bool),
            bkgsub=True,
            full_well_rate=1.0e5,
        )
    u_m = rep_multi.units[0]
    assert u_m.n_runs == 2
    assert u_m.offered is False
    assert u_m.drop_reason == "multiple_runs"

    cube_ccd = np.full((24, 60, 5), 200.0, dtype=np.float64)
    cube_ccd[:, 0:15, 2] = 9.0e4  # low-side hot bleed touching row 0
    tpf_ccd = _make_tess_tpf(
        cube_ccd,
        2300.0 + np.arange(24, dtype=np.float64) * dt_2m,
        flux_bkg=np.full_like(cube_ccd, 20.0),
        bkgsub=True,
        dt_days=dt_2m,
        ccd_row0=1,
    )
    rep_ccd, _, _, _ = build_superpixel_units(
        cube_ccd,
        good_cadence_mask=np.ones(24, dtype=bool),
        halo_pixel_mask=np.ones((60, 5), dtype=bool),
        tpf_obj=tpf_ccd,
        bkgsub=True,
        full_well_rate=1.0e5,
    )
    u_ccd = rep_ccd.units[0]
    assert u_ccd.reaches_ccd_edge is True
    assert u_ccd.classification == "EDGE"
    assert u_ccd.offered is False
    assert u_ccd.drop_reason == "ccd_edge"
    assert rep_ccd.n_ccd_edge_cols == 1

    # 5. Mission / cadence preconditions (K2 30-min and TESS 30-min FFI must raise ValueError).
    mini_k2 = tmp_path / "mini_k2_precond.fits"
    with fits.open(K2_TPF_FIXTURE_PATH) as hdul:
        hdul[1].data = hdul[1].data[:20].copy()
        hdul.writeto(mini_k2, overwrite=True)
    with pytest.raises(ValueError, match="TESS"):
        extract_halo_lightcurve(mini_k2, halo_fraction=None, superpixels="contained")

    t_ffi = 2400.0 + np.arange(20, dtype=np.float64) * (1800.0 / 86400.0)
    cube_ffi = np.full((20, 40, 5), 500.0, dtype=np.float64)
    with pytest.raises(ValueError, match="20-s and 2-min"):
        extract_halo_lightcurve(cube_ffi, times=t_ffi, halo_fraction=None, superpixels="contained")

    # Unsubtracted TPF without FLUX_BKG must raise ValueError in contained mode.
    tpf_nobkg = _make_tess_tpf(
        cube_e1,
        2500.0 + np.arange(n_cad, dtype=np.float64) * dt_2m,
        flux_bkg=np.zeros_like(cube_e1),
        bkgsub=False,
        dt_days=dt_2m,
    )
    with pytest.raises(ValueError, match="BKGSUB"):
        extract_halo_lightcurve(tpf_nobkg, halo_fraction=None, superpixels="contained")


# ---------------------------------------------------------------------------
# Null calibration through the full chain (units + TV + Lomb-Scargle)
# ---------------------------------------------------------------------------


def test_null_calibration_full_chain_no_false_alarm() -> None:
    """10 signal-free bleed-stamp realizations through the full chain stay null-calibrated."""
    day_to_uhz = 1e6 / 86400.0
    n_false_alarms = 0
    band_medians: list[float] = []

    for seed in range(100, 110):
        sim = _simulate_tess_bleed_tpf(
            seed=seed,
            n_cad=300,
            ny=72,
            nx=13,
            a_inj=0.0,
            row_c=29.0,
            col_c=6.0,
        )
        lc = extract_halo_lightcurve(sim["tpf"], superpixels="contained")
        inl = np.asarray(lc["inlier_mask"], dtype=bool)
        f_lc = np.asarray(getattr(lc.flux, "value", lc.flux), dtype=np.float64)
        t_lc = np.asarray(lc.time.value, dtype=np.float64)
        ok = inl & np.isfinite(f_lc) & np.isfinite(t_lc)
        t_g = t_lc[ok]
        y_g = f_lc[ok] / float(np.median(f_lc[ok])) - 1.0

        t_span_days = float(t_g[-1] - t_g[0])
        t_span_sec = t_span_days * 86400.0
        df_day = 1.0 / (4.0 * t_span_days)
        freqs_day = np.arange(500.0 / day_to_uhz, 1500.0 / day_to_uhz + 0.5 * df_day, df_day)
        freqs_uhz = freqs_day * day_to_uhz

        power = LombScargle(t_g, y_g, normalization="psd").power(freqs_day)
        band = (freqs_uhz >= 700.0) & (freqs_uhz <= 1100.0)
        flank = ((freqs_uhz >= 500.0) & (freqs_uhz < 700.0)) | (
            (freqs_uhz > 1100.0) & (freqs_uhz <= 1500.0)
        )
        med_flank = float(np.median(power[flank]))
        mean_noise = med_flank / math.log(2.0)
        norm_band = power[band] / mean_noise
        band_medians.append(float(np.median(norm_band)))

        n_indep = max(1, int(400.0e-6 * t_span_sec))
        thresh_1pct = -math.log(1.0 - 0.99 ** (1.0 / n_indep))
        if float(np.max(norm_band)) > thresh_1pct:
            n_false_alarms += 1

    assert n_false_alarms <= 1
    assert 0.5 <= float(np.median(band_medians)) <= 1.8


# ---------------------------------------------------------------------------
# Guardrail tests: private helper contract (Amendment 4) and CLI / config checks
# ---------------------------------------------------------------------------


def test_private_charbonnier_helper_import_and_signature() -> None:
    """Fail clearly if ``_compute_charbonnier_eps_eff`` is imported in >1 place or changes signature."""
    src_root = REPO_ROOT / "src" / "halophot"
    import_sites: list[tuple[str, int]] = []
    for py_path in sorted(src_root.glob("*.py")):
        if py_path.name == "optimise.py":
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "_compute_charbonnier_eps_eff":
                        import_sites.append((py_path.name, node.lineno))

    assert len(import_sites) == 1, (
        f"_compute_charbonnier_eps_eff must be imported in exactly one place outside optimise.py, "
        f"found {import_sites}."
    )
    assert import_sites[0][0] == "superpixels.py"

    sig = inspect.signature(_compute_charbonnier_eps_eff)
    expected_params = [
        ("pix_np", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("t_np", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("dt_nom", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("obj_name", inspect.Parameter.KEYWORD_ONLY),
        ("lag", inspect.Parameter.KEYWORD_ONLY),
        ("epsilon", inspect.Parameter.KEYWORD_ONLY),
        ("gap_tol", inspect.Parameter.KEYWORD_ONLY),
    ]
    actual_params = [(p.name, p.kind) for p in sig.parameters.values()]
    assert actual_params == expected_params, (
        "halophot.optimise._compute_charbonnier_eps_eff signature changed! "
        f"Expected {expected_params}, got {actual_params}. "
        "Update solve_in_contribution_space in src/halophot/superpixels.py accordingly."
    )


def test_cli_and_mask_config_validation(tmp_path: Path) -> None:
    """Validate MaskConfig and CLI --superpixels parsing and legacy guard."""
    assert MaskConfig().superpixels == "none"
    assert MaskConfig(superpixels="CONTAINED", full_well_rate=1.2e5).superpixels == "contained"
    assert MaskConfig(superpixels=" All ").superpixels == "all"
    with pytest.raises(ValueError, match="MaskConfig.superpixels"):
        MaskConfig(superpixels="everything")
    with pytest.raises(ValueError, match="full_well_rate"):
        MaskConfig(full_well_rate=-10.0)

    parser = cli.build_parser()
    ns = parser.parse_args(["dummy.fits", "--hlsp-fits", "--superpixels", "contained"])
    assert ns.superpixels == "contained"

    with pytest.raises(ValueError, match="--hlsp-fits"):
        cli.main(["dummy.fits", "--save-dir", str(tmp_path), "--superpixels", "contained"])
    assert DEFAULT_TESS_FULL_WELL_RATE_E_PER_S == pytest.approx(1.0e5)


def test_contained_mode_rejects_exact_lp_solver() -> None:
    """The exact LP backend does not support contained mode yet: fail loudly, never fall back."""
    from halophot.superpixels import validate_superpixel_mode

    with pytest.raises(ValueError, match="does not support superpixels='contained'"):
        validate_superpixel_mode("contained", mission="TESS", dt_days=120.0 / 86400.0, solver="lp")
    assert (
        validate_superpixel_mode(
            "contained", mission="TESS", dt_days=120.0 / 86400.0, solver="lbfgs"
        )
        == "contained"
    )
    assert (
        validate_superpixel_mode("none", mission="TESS", dt_days=120.0 / 86400.0, solver="lp")
        == "none"
    )

    with pytest.raises(SystemExit):
        cli.main(["dummy.fits", "--hlsp-fits", "--superpixels", "contained", "--solver", "lp"])


# ---------------------------------------------------------------------------
# superpixels="all": also sum the columns that lose charge at the edge
# ---------------------------------------------------------------------------


def _build_units(
    cube: np.ndarray, *, use_edge_columns: bool, **kwargs: Any
) -> tuple[SuperpixelReport, np.ndarray, np.ndarray, np.ndarray]:
    """:func:`build_superpixel_units` on a bare cube that is already background subtracted."""
    n_cad, ny, nx = cube.shape
    return build_superpixel_units(
        cube,
        good_cadence_mask=np.ones(n_cad, dtype=bool),
        halo_pixel_mask=np.ones((ny, nx), dtype=bool),
        full_well_rate=1.0e5,
        use_edge_columns=use_edge_columns,
        **kwargs,
    )


@pytest.mark.parametrize(
    "ccd_row0, edge_cols, reason_if_contained",
    [(None, {7}, "edge"), (1, {6, 7, 8}, "ccd_edge")],
    ids=["stamp", "ccd"],
)
def test_all_uses_the_column_that_loses_charge(
    ccd_row0: int | None, edge_cols: set[int], reason_if_contained: str
) -> None:
    """Column 7 bleeds past the lowest row of the stamp.

    If that row is the first of the CCD (``ccd_row0`` is 1), columns 6 and 8, whose sums start
    there, count as reaching the edge for "contained". Their trails end above it, so "all"
    sums them whole.
    """
    sim = _simulate_tess_bleed_tpf(n_cad=120)
    cube = sim["sub_noisy"]
    tpf = _make_tess_tpf(cube, sim["times_btjd"], ccd_row0=ccd_row0)
    given = {"tpf_obj": tpf, "sky_level": sim["sky"]}

    contained, halo_c, _, _ = _build_units(cube, use_edge_columns=False, **given)
    everything, halo_a, invalid, _ = _build_units(cube, use_edge_columns=True, **given)

    left_out = {u.col: u for u in contained.units}
    used = {u.col: u for u in everything.units}
    assert sorted(used) == sorted(left_out) == [5, 6, 7, 8, 9]
    for col, unit in used.items():
        before = left_out[col]
        assert unit.classification == before.classification
        assert unit.from_star_row == (col == 7)
        if col == 7:  # summed from the star's row (29) up, not from the end of the stamp
            assert unit.row_hi == before.row_hi and abs(unit.row_lo - 29) <= 2
        else:
            assert (unit.row_lo, unit.row_hi) == (before.row_lo, before.row_hi)
        assert unit.classification == ("EDGE" if col in edge_cols else "CONTAINED")
        assert (unit.offered, unit.drop_reason) == (True, "")
        assert before.offered is (col not in edge_cols)
    # Why 6, 7 and 8 differ: the trail of 7 has not ended when the stamp does.
    high = np.percentile(cube, ENVELOPE_PERCENTILE, axis=0)
    levels = _Levels(SAT_WELL_FRACTION * 1.0e5, TRAIL_LOW_WELL_FRACTION * 1.0e5)
    assert [_envelope(high[:, col], levels).lost_below for col in (6, 7, 8)] == [False, True, False]
    assert left_out[7].drop_reason == reason_if_contained
    assert used[7].reaches_ccd_edge == (ccd_row0 == 1)
    # Its lowest rows summed are full of bled charge, and no cadence is dropped for that.
    assert used[7].valid_cadence_fraction == 1.0
    assert not np.any(invalid)
    # Its pixels leave the halo, as those of every summed column do.
    assert np.any(halo_c[:, 7]) and not np.any(halo_a[:, 7])

    assert (contained.mode, everything.mode) == ("contained", "all")
    # "all" counts the EDGE columns whether or not it uses them, so the counts still add up.
    assert contained.n_edge_cols == everything.n_edge_cols == len(edge_cols)
    for report in (contained, everything):
        counted = report.n_contained_offered + report.n_contained_dropped + report.n_edge_cols
        assert counted == report.n_saturated_cols
    assert (contained.assumed_gain, contained.gain_method) == (1.0, "assumed_contained_1")
    assert (everything.assumed_gain, everything.gain_method) == (1.0, "assumed_star_row")
    assert contained.n_contained_offered == everything.n_contained_offered == 5 - len(edge_cols)
    assert contained.n_contained_dropped == everything.n_contained_dropped == 0


@pytest.mark.parametrize(
    "top, noise, reason",
    [(80, 400.0, "both_ends"), (31, 0.0, "pinned"), (31, 400.0, "no_star_row")],
    ids=["full_from_top_to_bottom", "constant", "no_contained_column"],
)
def test_all_leaves_out_a_column_it_cannot_sum(top: int, noise: float, reason: str) -> None:
    """Off both ends, no signal, or nothing to tell which row the star is on."""
    rng = np.random.default_rng(704)
    n_cad, ny, nx = 60, 80, 15
    cube = rng.normal(100.0, 4.0, size=(n_cad, ny, nx))
    cube[:, :top, 7] = 1.05e5 + rng.normal(0.0, noise, size=(n_cad, top))

    report, halo, _, _ = _build_units(cube, use_edge_columns=True)

    (unit,) = report.units
    assert (unit.classification, unit.offered, unit.drop_reason) == ("EDGE", False, reason)
    assert (unit.sigma_hf_over_photon < 1.0) == (noise == 0.0)
    assert np.all(halo[:, 7])  # as for any column that is left out
    assert report.n_edge_cols == 1 and report.n_contained_dropped == 0


def _trail(centre: float, half: float, signal: np.ndarray, ny: int = 80) -> np.ndarray:
    """A bled trail about ``centre`` whose length follows ``signal``, ``(time, row)``."""
    rows = np.arange(ny)
    lo, hi = centre - half * signal[:, None], centre + half * signal[:, None]
    filled = np.minimum(rows + 0.5, hi) - np.maximum(rows - 0.5, lo)
    return 1.0e5 * np.clip(filled, 0.0, 1.0)


@pytest.mark.parametrize(
    "centre, half, ccd_rows, cut",
    [
        (52.0, 22.0, None, False),  # ends 5 rows inside the top of the stamp
        (39.5, 34.5, None, False),  # ends 5 rows inside the top and the bottom
        (55.0, 30.0, None, True),  # runs off the top of the stamp
        (55.0, 30.0, 70, True),  # reaches the last row of the CCD; the stamp goes on
    ],
    ids=["near_top", "near_both", "off_the_stamp", "off_the_ccd"],
)
def test_all_cuts_only_a_trail_that_has_not_ended(
    centre: float, half: float, ccd_rows: int | None, cut: bool
) -> None:
    """Column 7 holds the trail; short contained columns 6 and 8 mark the star's row."""
    days = 1800.0 + np.arange(100) * 120.0 / 86400.0
    phase = 2.0 * np.pi * np.arange(100) / 20.0
    signal = 1.0 + 5.0e-3 * np.sin(phase)
    cube = np.random.default_rng(704).normal(100.0, 4.0, size=(100, 80, 15))
    for col, reach in ((6, 7.0), (7, half), (8, 7.0)):
        cube[:, :, col] += _trail(centre, reach, signal)
    ccd_row0 = None
    if ccd_rows is not None:  # the rows of the stamp past CCD row 2048 hold only sky
        cube[:, ccd_rows:] = 100.0
        ccd_row0 = 2048 - ccd_rows + 1
    given = {"tpf_obj": _make_tess_tpf(cube, days, ccd_row0=ccd_row0)}

    report = _build_units(cube, use_edge_columns=True, **given)[0]
    unit = {u.col: u for u in report.units}[7]
    left_out = {u.col: u for u in _build_units(cube, use_edge_columns=False, **given)[0].units}[7]

    # "contained" leaves all four out; "all" sums each of them.
    assert not left_out.offered
    assert (unit.classification, unit.offered, unit.drop_reason) == ("EDGE", True, "")
    assert unit.from_star_row is cut
    assert report.gain_method == ("assumed_star_row" if cut else "assumed_contained_1")
    if cut:  # the sum stops near the star's row
        assert unit.row_lo <= centre - half and abs(unit.row_hi - centre) <= 2
    else:  # the whole trail, so the sum changes just as the star does
        assert unit.row_lo <= centre - half and unit.row_hi >= centre + half
        total = np.sum(cube[:, unit.row_lo : unit.row_hi + 1, 7], axis=1)
        amplitude = _fit_sinusoid_amplitude(phase, total / np.mean(total), 1.0 / (2.0 * np.pi))
        assert amplitude / 5.0e-3 == pytest.approx(1.0, abs=2e-3)


def test_all_is_the_same_as_contained_when_every_column_is_contained() -> None:
    """A fainter star, whose charge all stays on the stamp."""
    tpf = _simulate_tess_bleed_tpf(n_cad=120, f_star=6.0e6, row_c=40.0)["tpf"]
    contained = extract_halo_lightcurve(tpf, superpixels="contained")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        everything = extract_halo_lightcurve(tpf, superpixels="all")

    assert not any("run off the edge" in str(w.message) for w in caught)
    assert contained.meta["SPNCONT"] > 0 and contained.meta["SPNEDGE"] == 0
    assert "SPGAINER" not in everything.meta
    for name in ("flux", "flux_err", "flux_err_empirical", "halo_quality"):
        np.testing.assert_array_equal(
            np.asarray(getattr(everything[name], "value", everything[name])),
            np.asarray(getattr(contained[name], "value", contained[name])),
        )
    np.testing.assert_array_equal(everything.meta["WEIGHTMAP"], contained.meta["WEIGHTMAP"])
    report = everything.meta["SUPERPIXEL_REPORT"]
    assert report.mode == "all"
    np.testing.assert_equal(
        dataclasses.asdict(dataclasses.replace(report, mode="contained")),
        dataclasses.asdict(contained.meta["SUPERPIXEL_REPORT"]),
    )


def test_all_recovers_an_oscillation_and_writes_it(tmp_path: Path) -> None:
    """The amplitude stays close to that of "contained" although a column runs off the stamp."""
    sim = _simulate_tess_bleed_tpf()
    contained = extract_halo_lightcurve(sim["tpf"], superpixels="contained")
    with pytest.warns(UserWarning, match="run off the edge .* extra error of about"):
        lc = extract_halo_lightcurve(sim["tpf"], superpixels="all")

    flux = np.asarray(lc.flux.value, dtype=np.float64)
    ok = np.isfinite(flux)
    amplitude = _fit_sinusoid_amplitude(sim["t_sec"][ok], flux[ok], sim["nu_hz"])
    reference = _fit_sinusoid_amplitude(
        sim["t_sec"][ok], np.asarray(contained.flux.value, dtype=np.float64)[ok], sim["nu_hz"]
    )
    # Within the extra error that the header quotes. The whole stored column would give only
    # 0.54 of the true amplitude.
    assert abs(amplitude / reference - 1.0) <= lc.meta["SPGAINER"]

    path = tmp_path / "all.fits"
    lc.to_fits(path, overwrite=True)
    with fits.open(path) as hdul:
        assert hdul[0].header["SPMODE"] == "all"
        assert hdul[0].header.comments["SPMODE"] == "Superpixel mode (none, contained or all)"
        assert (hdul[0].header["SPNCONT"], hdul[0].header["SPNEDGE"]) == (4, 1)
        assert hdul[0].header["SPGAIN"] == 1.0
        assert hdul[0].header["SPGAINM"] == "assumed_star_row"
        assert hdul[0].header["SPGAINER"] == pytest.approx(lc.meta["SPGAINER"])
        assert "edge columns" in hdul[0].header.comments["SPGAINER"]
        assert "contained or all" in hdul[0].header.comments["SPMODE"]
        assert "used or not" in hdul[0].header.comments["SPNEDGE"]
        table = hdul["SUPERPIXELS"].data
        at_edge = table[table["CLASS"] == "EDGE"]
        assert list(at_edge["COL"]) == [7] and bool(at_edge["OFFERED"][0])
        assert "FLUX_ERR_EMP" in hdul[1].columns.names
        np.testing.assert_allclose(hdul[1].data["FLUX"], flux, rtol=1e-6)


def test_all_on_the_command_line_and_with_split_times(tmp_path: Path) -> None:
    """``--superpixels all`` writes a file, and each part of a split observation is summed."""
    sim = _simulate_tess_bleed_tpf(n_cad=120)
    source = tmp_path / "bright_tp.fits"
    # lightkurve only reads a file back as a TESS target pixel file if it says who made it.
    sim["tpf"].hdu[0].header["ORIGIN"] = "NASA/Ames"
    sim["tpf"].hdu[0].header["CREATOR"] = "TargetPixelExporterPipelineModule"
    sim["tpf"].hdu.writeto(source)
    middle = float(sim["times_btjd"][60])

    with pytest.warns(UserWarning, match="run off the edge"):
        cli.main(
            [str(source), "--hlsp-fits", "--superpixels", "all", "--offline", "--quiet"]
            + ["--splits", str(middle), "--name", "bright"]
            + ["--save-dir", str(tmp_path)]
        )

    (written,) = tmp_path.glob("bright_halo_lc_*.fits")
    with fits.open(written) as hdul:
        assert hdul[0].header["SPMODE"] == "all"
        assert hdul[0].header["SPGAIN"] == 1.0
        assert hdul[0].header["SPGAINM"] == "assumed_star_row"
        assert 0.0 < hdul[0].header["SPGAINER"] <= GAIN_ERROR_PER_SHARE
        assert "contained or all" in hdul[0].header.comments["SPMODE"]
        assert np.all(np.isfinite(hdul[1].data["FLUX"]))
        table = hdul["SUPERPIXELS"].data
        at_edge = table[table["CLASS"] == "EDGE"]
        assert list(at_edge["SEGMENT"]) == [1, 2] and np.all(at_edge["OFFERED"])

    with pytest.raises(ValueError, match="--superpixels='all' requires --hlsp-fits"):
        cli.main([str(source), "--save-dir", str(tmp_path), "--superpixels", "all"])
    with pytest.raises(SystemExit):
        cli.main([str(source), "--hlsp-fits", "--superpixels", "all", "--solver", "lp"])


def test_a_split_light_curve_carries_the_gain_error_of_its_worst_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later part with edge columns is not hidden by an earlier part without them."""

    def part(sim: dict[str, Any]) -> Any:
        return extract_halo_lightcurve(sim["tpf"], superpixels="all")

    all_contained = _simulate_tess_bleed_tpf(n_cad=120, ny=180, f_star=6.0e6, row_c=40.0)
    one_cut = _simulate_cut_column(True, n_cad=120)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts = [part(all_contained), part(one_cut)]
        monkeypatch.setattr("halophot.superpixels.GAIN_ERROR_PER_SHARE", 0.2)
        parts.append(part(one_cut))  # the worst part, made larger here
    methods = [p.meta["SPGAINM"] for p in parts]
    assert methods == ["assumed_contained_1", "assumed_star_row", "assumed_star_row"]
    assert "SPGAINER" not in parts[0].meta
    assert parts[1].meta["SPGAINER"] < parts[2].meta["SPGAINER"]

    joined = join_segments(parts, np.array([2000.0, 3000.0]), None)

    assert joined.meta["SPGAIN"] == 1.0 and joined.meta["SPGAINM"] == "assumed_star_row"
    assert joined.meta["SPGAINER"] == parts[2].meta["SPGAINER"]


def test_the_gain_error_grows_with_the_share_of_the_edge_columns() -> None:
    tpf = _simulate_cut_column(True, n_cad=120)["tpf"]
    with pytest.warns(UserWarning, match=r"extra error of about .*% \(one sigma\)"):
        lc = extract_halo_lightcurve(tpf, superpixels="all")

    report = lc.meta["SUPERPIXEL_REPORT"]
    share = sum(abs(u.flux_contribution) for u in report.units if u.offered and u.from_star_row)
    assert share > 0.0 and lc.meta["SPGAINER"] == pytest.approx(GAIN_ERROR_PER_SHARE * share)


# ---------------------------------------------------------------------------
# A column that runs off one end: the star's row, the rows summed, the amplitude
# ---------------------------------------------------------------------------


def _simulate_cut_column(cut_below: bool, **kwargs: Any) -> dict[str, Any]:
    """A star whose central column runs off one end of a 180-row stamp; columns 6 and 8 do not.

    The image is narrower than usual, which makes the central trail (about 165 rows) more than
    three times as long as those of columns 6 and 8 (about 50). Columns 5 and 9 saturate in one
    row, which marks the star's row, as the outer columns of a bright star do. The two halves of
    a trail respond unequally, because the share that goes down falls as the surplus grows.
    """
    row_c = 64.0 if cut_below else 92.0
    bright = {"ny": 180, "row_c": row_c, "f_star": 2.7e7, "psf_sigma": 0.65}
    return _simulate_tess_bleed_tpf(sloping_share=True, **bright, **kwargs)


def _sum_amplitude(sim: dict[str, Any], col: int, row_lo: int, row_hi: int) -> float:
    """Measured over injected amplitude of one column sum, without noise or pointing jitter."""
    total = np.sum(sim["sub_nojit"][:, row_lo : row_hi + 1, col], axis=1)
    amplitude = _fit_sinusoid_amplitude(sim["t_sec"], total / np.mean(total), sim["nu_hz"])
    return amplitude / sim["a_inj"]


def _units_by_column(sim: dict[str, Any]) -> dict[int, Any]:
    pointing = (sim["dx"], sim["dy"])
    report = _build_units(sim["sub_noisy"], use_edge_columns=True, pos_corr=pointing)[0]
    return {unit.col: unit for unit in report.units}


@pytest.mark.parametrize("cut_below", [True, False], ids=["cut_below", "cut_above"])
def test_all_sums_a_cut_column_so_that_it_follows_the_star(cut_below: bool) -> None:
    sim = _simulate_cut_column(cut_below, n_cad=120)
    cut = _units_by_column(sim)[7]

    assert cut.offered and cut.from_star_row
    # Without jitter, even the part of the cut column that is on the stamp is three times as long
    # as the contained columns beside it.
    saturated_rows = np.sum(sim["sub_nojit"][0] >= 8.0e4, axis=0)
    assert saturated_rows[7] >= 3 * max(saturated_rows[6], saturated_rows[8])
    # Right to within the error that the header quotes for an edge column.
    assert abs(_sum_amplitude(sim, 7, cut.row_lo, cut.row_hi) - 1.0) <= GAIN_ERROR_PER_SHARE
    # The whole stored column, very nearly full in its middle, is much too quiet.
    assert _sum_amplitude(sim, 7, 0, 179) < 0.7


@pytest.mark.parametrize("cut_below", [True, False], ids=["cut_below", "cut_above"])
def test_all_corrects_for_halves_that_respond_unequally(cut_below: bool) -> None:
    """The lower half of a trail responds less than the upper half, measured on column 6."""
    sim = _simulate_cut_column(cut_below)
    units, star_row = _units_by_column(sim), 64 if cut_below else 92
    cube, full = sim["sub_noisy"], units[6]

    ends = (full.row_lo, full.row_hi, full.core_lo, full.core_hi)
    envelope = _Envelope(*ends, 1, False, False, False, False)
    whole = np.sum(cube[:, full.row_lo : full.row_hi + 1, 6], axis=1)
    cadences = np.arange(cube.shape[0])
    lower, upper = _half_responses(Cube(cube), cadences, 6, envelope, star_row, whole, sim["dy"])
    # The truth: the same two ratios of amplitudes, without noise or pointing jitter.
    total = _sum_amplitude(sim, 6, full.row_lo, full.row_hi)
    assert lower == pytest.approx(_sum_amplitude(sim, 6, full.row_lo, star_row) / total, abs=2e-3)
    assert upper == pytest.approx(_sum_amplitude(sim, 6, star_row, full.row_hi) / total, abs=2e-3)
    assert lower < 0.95 < 1.0 < upper

    cut = units[7]
    # At either end the start moves to lower rows: a low response below, a high one above.
    assert (cut.row_lo if cut_below else cut.row_hi) < star_row
    uncorrected = (star_row, cut.row_hi) if cut_below else (cut.row_lo, star_row)
    moved = abs(_sum_amplitude(sim, 7, cut.row_lo, cut.row_hi) - 1.0)
    assert moved < abs(_sum_amplitude(sim, 7, *uncorrected) - 1.0)  # the move helps


@pytest.mark.parametrize("cut_below", [True, False], ids=["cut_below", "cut_above"])
def test_all_gives_the_amplitude_of_contained(cut_below: bool) -> None:
    """End to end, with the cut column in the light curve."""
    sim = _simulate_cut_column(cut_below, n_cad=720)
    ratio = {}
    for mode in ("contained", "all"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lc = extract_halo_lightcurve(sim["tpf"], superpixels=mode)
        flux = np.asarray(lc.flux.value, dtype=np.float64)
        ok = np.isfinite(flux)
        flux = flux[ok] / np.mean(flux[ok])
        ratio[mode] = _fit_sinusoid_amplitude(sim["t_sec"][ok], flux, sim["nu_hz"]) / sim["a_inj"]

    cut = {u.col: u for u in lc.meta["SUPERPIXEL_REPORT"].units}[7]
    assert cut.from_star_row and cut.flux_contribution > 0.3  # or the test would say nothing
    assert abs(ratio["all"] - 1.0) <= GAIN_ERROR_PER_SHARE
    assert abs(ratio["all"] - ratio["contained"]) <= GAIN_ERROR_PER_SHARE


def test_the_star_row_is_the_middle_of_the_shortest_contained_columns() -> None:
    def column(core_lo: int, core_hi: int, *, lost: bool = False) -> _Column:
        envelope = _Envelope(core_lo, core_hi, core_lo, core_hi, 1, lost, False, lost, False)
        return _Column(envelope, (envelope, envelope), lost, False, False, lost, lost, False)

    edge = column(0, 8, lost=True)  # its middle tells nothing
    long = [column(10, 200), column(40, 180)]  # middles 105 and 110: they have drifted
    short = [column(85, 95), column(86, 96), column(88, 92)]  # middles 90, 91 and 90
    assert _star_row([edge, *long, *short]) == 90
    assert _star_row([edge]) is None


@pytest.mark.parametrize(
    "open_below, response, start",
    [
        (True, 0.95, 55),
        (True, 1.05, 45),
        (False, 0.95, 115),
        (False, 1.05, 125),
        (True, 0.5, 65),  # limited to 0.85
        (False, 2.0, 135),  # limited to 1.15
    ],
    ids=["below_low", "below_high", "above_low", "above_high", "too_low", "too_high"],
)
def test_the_start_of_the_sum_applies_the_response_as_a_factor(
    open_below: bool, response: float, start: int
) -> None:
    """The half that is summed is 100 rows long, from the star on row 50 (or 120)."""
    if open_below:  # the upper half is summed, from row 50 to row 150
        envelope, star_row = _Envelope(0, 160, 0, 150, 1, True, False, True, False), 50
        pair = (9.0, response)  # (lower, upper): only the upper one matters
    else:  # the lower half is summed, from row 20 to row 120
        envelope, star_row = _Envelope(10, 199, 20, 199, 1, False, True, False, True), 120
        pair = (response, 9.0)

    summed = _from_star_row(envelope, open_below, star_row, [pair])
    unmeasured = _from_star_row(envelope, open_below, star_row, [])

    ends = (summed.lo, summed.hi) if open_below else (summed.hi, summed.lo)
    assert ends == (start, envelope.hi if open_below else envelope.lo)
    # With nothing measured: no correction for the upper half, 0.95 for the lower.
    assert (unmeasured.lo if open_below else unmeasured.hi) == (50 if open_below else 115)


def test_the_response_of_a_half_is_its_slope_against_the_whole_column() -> None:
    rng = np.random.default_rng(5)
    change = 5.0e-3 * np.sin(np.arange(200) / 7.0)  # of the star's light
    offset = rng.normal(0.0, 0.05, 200)  # pixels of motion along the column
    whole = 1.0e6 * (1.0 + change)
    half = 4.0e5 * (1.0 + 0.95 * change + 2.0e-3 * offset)
    whole[10] *= 1.5  # a cosmic ray, which is left out of the fit

    assert _response(whole, half, offset) == pytest.approx(0.95, abs=1e-4)
    assert np.isnan(_response(whole[:3], half[:3], None))
