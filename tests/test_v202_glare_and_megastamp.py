"""Regression tests for v2.0.2 glare masking, WLS overlap covariance, mega-stamp L-BFGS, and UX."""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import lightkurve as lk
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import minimize

from _no_halo_floor import build_halo_masks, extract_halo_lightcurve
from halophot._contract import (
    HALOCVER,
    BkgCovariance,
    PixelQuality,
    pack_bkg_chol,
    write_lightcurve_fits,
)
from halophot.halo_tools import halo_tpf_tess, jax_func, tv_tpf
from halophot.lbfgs import (
    _LBFGSState,
    _lift_suppressed_logits,
    _run_simplex_lbfgs_loop,
    _simplex_logit_grad_and_kkt,
    _strong_wolfe_line_search,
)
from halophot.lightcurve import compute_coherent_flux_err
from halophot.masking import (
    LEGACY_EXCLUDE_QUALITY,
    MaskConfig,
)
from halophot.noise import _compute_bg_irls_weights
from halophot.objectives import compute_step_mask, normalized_flux, resolve_objective
from halophot.optimise import (
    OptimConfig,
    _compute_charbonnier_eps_eff,
    _compute_diag_scale,
    optimise_halo,
)
from halophot.simplex import initial_logits, logits_to_weights
from halophot.stamp import read_stamp
from halophot.tpf import tpf_wcs

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_perigee_earthshine_subthreshold_graded_and_flare_preservation() -> None:
    """Verify uniform, 34k sub-threshold (B1), and graded glare filtering without clipping flares."""
    rng = np.random.default_rng(54096)

    # 1. Blocker B1: 200 x 30 x 11 TESS stamp, bkgsub=True, 42,000 e-/s clean unsaturated wings,
    #    and 6 / 200 (3%) perigee cadences with FLUX_BKG = 34,000 e-/s (42k + 34k = 76k > 75k p99!).
    n_b1, ny_b1, nx_b1 = 200, 30, 11
    flux_b1 = np.full((n_b1, ny_b1, nx_b1), 4.2e4, dtype=np.float64) + rng.normal(
        0.0, 18.0, size=(n_b1, ny_b1, nx_b1)
    )
    bkg_b1 = np.full((n_b1, ny_b1, nx_b1), 210.0, dtype=np.float64)
    glare_b1 = np.array([30, 31, 32, 140, 141, 142])
    bkg_b1[glare_b1, :, :] = 3.4e4

    masks_b1 = build_halo_masks(
        flux_b1,
        flux_bkg=bkg_b1,
        bkgsub=True,
        mission="TESS",
        minflux=-100.0,
    )
    assert not np.any(masks_b1.cadence_mask[glare_b1])
    assert int(np.sum(masks_b1.cadence_mask)) == n_b1 - glare_b1.size
    assert int(np.sum(masks_b1.pixel_mask)) == ny_b1 * nx_b1

    # 2. Spatially graded strip glare + single-frame -250 glitch + persistent negative dead pixel:
    #    bottom 30% of rows stay dark (400 e-/s) while upper 70% of strip hits 62,000 e-/s glare!
    n_cad, ny, nx = 250, 30, 11
    r_grid, c_grid = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    rad2 = ((r_grid - 18.0) / 1.8) ** 2 + ((c_grid - 5.0) / 1.8) ** 2
    star_img = 1.6e5 / (1.0 + rad2) ** 1.6

    flux = star_img[None, :, :] + rng.normal(0.0, 12.0, size=(n_cad, ny, nx))
    flux_bkg = np.full((n_cad, ny, nx), 220.0, dtype=np.float64)
    glare_idx = np.arange(110, 120)
    ramp_y = np.clip((np.arange(ny) - 8.0) / 12.0, 0.0, 1.0)[:, None]
    flux_bkg[glare_idx, :, :] = 400.0 + 6.2e4 * ramp_y[None, :, :]

    # Single-frame -250 e-/s glitch on 1 cadence -> cadence 42 dropped, wing pixels preserved!
    flux[42, 6:25, :] = -250.0
    # Persistent dead/negative pixel (> 1% of cadences below -100 e-/s) -> pixel (9, 2) masked!
    flux[10:20, 9, 2] = -250.0

    pq = np.zeros((ny, nx), dtype=np.uint16)
    pq[:3, :] |= np.uint16(PixelQuality.BKG_USED)
    pq[27:, :] |= np.uint16(PixelQuality.BKG_USED)

    masks = build_halo_masks(
        flux,
        flux_bkg=flux_bkg,
        bkgsub=True,
        pixel_quality=pq,
        mission="TESS",
        minflux=-100.0,
    )
    assert not np.any(masks.cadence_mask[glare_idx])
    assert bool(masks.cadence_mask[42]) is False
    assert bool(masks.saturated_mask[18, 5]) is True
    assert bool(masks.pixel_mask[9, 2]) is False
    assert bool(masks.pixel_mask[9, 3]) is True
    assert int(np.sum(masks.pixel_mask)) > 120

    # 3. High-amplitude stellar flare/pulsator (+28,000 e-/s flare in bright 40k wing stamp with
    #    quiet 200 e-/s sky) must NOT have its astrophysical peaks deleted as glare!
    flux_flare = np.full((120, 8, 8), 3.8e4, dtype=np.float64)
    flux_flare[50:56, :, :] = 6.8e4
    bkg_quiet = np.full((120, 8, 8), 200.0, dtype=np.float64)
    masks_flare = build_halo_masks(flux_flare, flux_bkg=bkg_quiet, bkgsub=True, mission="TESS")
    assert np.all(masks_flare.cadence_mask)
    assert np.all(masks_flare.pixel_mask)
    masks_flare_nobkg = build_halo_masks(flux_flare, flux_bkg=None, bkgsub=False, mission="TESS")
    assert np.all(masks_flare_nobkg.cadence_mask)


def test_bkg_used_fallback_bkgsub_true_and_wls_overlap_crosscov_monte_carlo(tmp_path: Path) -> None:
    """Verify BKG_USED relaxation under bkgsub=True and exact Gauss-Markov WLS overlap flux_err."""
    rng = np.random.default_rng(96027)
    n_mc = 30000
    ny, nx = 9, 11
    bkg_order = 2

    # Construct QR-equilibrated 2D Chebyshev basis on strapped stamp where BKG_USED covers
    # all non-strap unsaturated pixels (Omega_halo subseteq Omega_bg).
    bg_mask = np.zeros((ny, nx), dtype=bool)
    bg_mask[:, 2:9] = True
    halo_mask = np.zeros((ny, nx), dtype=bool)
    halo_mask[1:8, 2:9] = True
    halo_mask[3:6, 4:7] = False  # saturated core holdout
    assert np.all(bg_mask[halo_mask])

    xi = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
    eta = np.linspace(-1.0, 1.0, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xi, eta)
    terms = [
        np.polynomial.chebyshev.chebval(xx, [0.0] * p + [1.0])
        * np.polynomial.chebyshev.chebval(yy, [0.0] * q + [1.0])
        for p in range(bkg_order + 1)
        for q in range(bkg_order + 1 - p)
    ]
    phi_raw = np.stack(terms, axis=0)
    _, r_bg = np.linalg.qr(phi_raw[:, bg_mask].T, mode="reduced")
    phi_full = np.einsum("ij,jrc->irc", np.linalg.inv(r_bg), phi_raw)
    phi_bg_mat = phi_full[:, bg_mask]

    sigma_pix = rng.uniform(2.0, 9.0, size=(ny, nx))
    sigma_smear = rng.uniform(1.5, 11.0, size=nx)
    w_2d = np.zeros((ny, nx), dtype=np.float64)
    raw_w = rng.uniform(0.1, 3.0, size=int(np.sum(halo_mask)))
    w_2d[halo_mask] = raw_w / np.sum(raw_w)
    norm_factor = 820.0

    bg_rows, bg_cols = np.where(bg_mask)
    w_wls = 1.0 / (sigma_pix[bg_rows, bg_cols] ** 2 + sigma_smear[bg_cols] ** 2)
    gram = (phi_bg_mat * w_wls[None, :]) @ phi_bg_mat.T
    a_wls = np.linalg.solve(gram, phi_bg_mat * w_wls[None, :])
    cov_beta_indep = (a_wls * (sigma_pix[bg_rows, bg_cols] ** 2)[None, :]) @ a_wls.T
    chol_beta = np.linalg.cholesky(cov_beta_indep)

    eps_pix = rng.normal(0.0, 1.0, size=(n_mc, ny, nx)) * sigma_pix[None, :, :]
    eps_smear = rng.normal(0.0, 1.0, size=(n_mc, nx)) * sigma_smear[None, :]
    u_mc = 1000.0 + eps_pix + eps_smear[:, None, :]
    beta_mc = u_mc[:, bg_rows, bg_cols] @ a_wls.T
    p_sub_mc = u_mc - np.einsum("tp,prc->trc", beta_mc, phi_full)
    emp_std = float(np.std(np.einsum("trc,rc->t", p_sub_mc, w_2d) / norm_factor, ddof=1))

    be_sq = np.sum(np.square(np.einsum("qp,qrc->prc", chol_beta, phi_full)), axis=0)
    fe_sub = np.sqrt(sigma_pix**2 + sigma_smear[None, :] ** 2 + be_sq)[None, :, :]

    got_exact = compute_coherent_flux_err(
        w_2d,
        flux_err=fe_sub,
        smear_err=sigma_smear[None, :],
        bkg_cov=BkgCovariance(chol=chol_beta[None, :, :], basis=phi_full),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=bkg_order,
        norm_factor=norm_factor,
    )[0]
    assert got_exact == pytest.approx(emp_std, rel=0.018)

    # Also verify no-smear case where Gauss-Markov flips +||L^T phi_w||^2 to -||L^T phi_w||^2
    w_wls0 = 1.0 / (sigma_pix[bg_rows, bg_cols] ** 2)
    a_wls0 = np.linalg.solve((phi_bg_mat * w_wls0[None, :]) @ phi_bg_mat.T, phi_bg_mat * w_wls0[None, :])
    chol0 = np.linalg.cholesky((a_wls0 * (sigma_pix[bg_rows, bg_cols] ** 2)[None, :]) @ a_wls0.T)
    p_sub0 = (1000.0 + eps_pix) - np.einsum("tp,prc->trc", (1000.0 + eps_pix)[:, bg_rows, bg_cols] @ a_wls0.T, phi_full)
    emp_std0 = float(np.std(np.einsum("trc,rc->t", p_sub0, w_2d) / norm_factor, ddof=1))
    be0_sq = np.sum(np.square(np.einsum("qp,qrc->prc", chol0, phi_full)), axis=0)
    fe_sub0 = np.sqrt(sigma_pix**2 + be0_sq)[None, :, :]
    got_exact0 = compute_coherent_flux_err(
        w_2d,
        flux_err=fe_sub0,
        smear_err=None,
        bkg_cov=BkgCovariance(chol=chol0[None, :, :], basis=phi_full),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=bkg_order,
        norm_factor=norm_factor,
    )[0]
    got_disjoint0 = compute_coherent_flux_err(
        w_2d,
        flux_err=fe_sub0,
        smear_err=None,
        bkg_cov=BkgCovariance(chol=chol0[None, :, :], basis=phi_full),
        bg_mask=None,
        bkgsub=True,
        bkg_order=bkg_order,
        norm_factor=norm_factor,
    )[0]
    assert got_exact0 == pytest.approx(emp_std0, rel=0.018)
    assert got_disjoint0 > 1.20 * emp_std0

    # End-to-end extract_halo_lightcurve on strapped bkgsub=True HALOCVER=1 TPF with BKG_USED
    # covering all remaining unsaturated pixels: build self-consistent background-subtracted
    # pixel draws + BKG_CHOL from 15,000 generative WLS Monte Carlo realizations and verify
    # lc.flux_err directly against the independent empirical Monte Carlo standard deviation!
    n_tpf = 160
    t_btjd = 2200.0 + np.arange(n_tpf, dtype=np.float64) * (2.0 / 1440.0)
    pq_tpf = np.zeros((ny, nx), dtype=np.uint16)
    pq_tpf[:, [0, 1, 9, 10]] |= np.uint16(PixelQuality.STRAP_COL)
    pq_tpf[3:6, 4:7] |= np.uint16(PixelQuality.SAT_BLEED)  # saturated core excluded from BKG_USED
    bg_tpf_mask = np.zeros((ny, nx), dtype=bool)
    bg_tpf_mask[:, 2:9] = True
    bg_tpf_mask[3:6, 4:7] = False
    pq_tpf[bg_tpf_mask] |= np.uint16(PixelQuality.BKG_USED)

    bg_r_tpf, bg_c_tpf = np.where(bg_tpf_mask)
    phi_bg_tpf = phi_full[:, bg_r_tpf, bg_c_tpf]
    r_g, c_g = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    rad2 = ((r_g - 4.0) / 1.8) ** 2 + ((c_g - 5.0) / 1.8) ** 2
    # Generate 15,000 self-consistent background-subtracted draws p_sub_mc2:
    # sky + compact wing + independent pixel & column-smear noise, fitted via WLS degree-2
    # Chebyshev sky on bg_tpf_mask so residuals sit inside the linear Gauss-Markov regime.
    sigma_pix_tpf = 2.0 * sigma_pix
    sigma_smear_tpf = 1.5 * sigma_smear
    w_tpf2 = 1.0 / (sigma_pix_tpf[bg_r_tpf, bg_c_tpf] ** 2 + sigma_smear_tpf[bg_c_tpf] ** 2)
    a_tpf2 = np.linalg.solve((phi_bg_tpf * w_tpf2[None, :]) @ phi_bg_tpf.T, phi_bg_tpf * w_tpf2[None, :])
    chol_tpf2 = np.linalg.cholesky((a_tpf2 * (sigma_pix_tpf[bg_r_tpf, bg_c_tpf] ** 2)[None, :]) @ a_tpf2.T)
    wing_prof = 75.0 * np.exp(-0.9 * rad2)
    u_mc2 = (
        2500.0
        + wing_prof[None, :, :]
        + 2.0 * eps_pix[:15_000]
        + 1.5 * eps_smear[:15_000, None, :]
    )
    beta_mc2 = u_mc2[:, bg_r_tpf, bg_c_tpf] @ a_tpf2.T
    p_sub_mc2 = u_mc2 - np.einsum("tp,prc->trc", beta_mc2, phi_full)
    p_sub_mc2[:, 3:6, 4:7] = 1.3e5

    be_tpf2_sq = np.sum(np.square(np.einsum("qp,qrc->prc", chol_tpf2, phi_full)), axis=0)
    fe_tpf2_1 = np.sqrt(sigma_pix_tpf**2 + sigma_smear_tpf[None, :] ** 2 + be_tpf2_sq)
    flux_tpf = p_sub_mc2[:n_tpf].astype(np.float32)
    fe_tpf = np.repeat(fe_tpf2_1[None, :, :].astype(np.float32), n_tpf, axis=0)
    se_tpf = np.repeat(sigma_smear_tpf[None, :].astype(np.float32), n_tpf, axis=0)
    chol_tpf = pack_bkg_chol(np.repeat(chol_tpf2[None, :, :], n_tpf, axis=0))

    prim = fits.PrimaryHDU()
    prim.header["MISSION"] = "TESS"
    prim.header["TELESCOP"] = "TESS"
    prim.header["INSTRUME"] = "TESS Photometer"
    prim.header["ORIGIN"] = "NASA/Ames"
    prim.header["CREATOR"] = "1234 TargetPixelExporterPipelineModule"
    prim.header["HALOCVER"] = HALOCVER
    prim.header["BKGSUB"] = True
    dim_s = f"({nx},{ny})"
    h1 = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", unit="BJD - 2457000, days", array=t_btjd),
            fits.Column(name="CADENCENO", format="J", array=np.arange(1, n_tpf + 1, dtype=np.int32)),
            fits.Column(name="FLUX", format=f"{ny * nx}E", dim=dim_s, unit="e-/s", array=flux_tpf),
            fits.Column(name="FLUX_ERR", format=f"{ny * nx}E", dim=dim_s, unit="e-/s", array=fe_tpf),
            fits.Column(name="FLUX_BKG", format=f"{ny * nx}E", dim=dim_s, unit="e-/s", array=np.full_like(fe_tpf, 2500.0)),
            fits.Column(name="QUALITY", format="J", array=np.zeros(n_tpf, dtype=np.int32)),
            fits.Column(name="SMEAR_ERR", format=f"{nx}E", unit="e-/s", array=se_tpf),
            fits.Column(name="BKG_CHOL", format=f"{chol_tpf.shape[1]}E", array=chol_tpf),
        ],
        name="PIXELS",
    )
    h1.header["HALOCVER"] = HALOCVER
    h1.header["BKGSUB"] = True
    ap = fits.ImageHDU(data=np.full((ny, nx), 3, dtype=np.int32), name="APERTURE")
    pq_hdu = fits.ImageHDU(data=pq_tpf, name="PIXEL_QUALITY")
    b_hdu = fits.ImageHDU(data=phi_full.astype(np.float32), name="BKG_BASIS")
    b_hdu.header["BKG_ORD"] = bkg_order
    f_path = tmp_path / "strapped_bkg_overlap.fits"
    fits.HDUList([prim, h1, ap, pq_hdu, b_hdu]).writeto(f_path, overwrite=True)

    with warnings.catch_warnings(record=True) as rec_f:
        warnings.simplefilter("always")
        lc = extract_halo_lightcurve(
            f_path,
            normalize=False,
            maxiter=400,
            exclude_quality=LEGACY_EXCLUDE_QUALITY,  # the narrow stamp is strapped on both sides
        )
    assert any(
        issubclass(w.category, UserWarning)
        and "bkgsub=True background subtraction was fitted" in str(w.message)
        for w in rec_f
    )
    assert not any(issubclass(w.category, RuntimeWarning) for w in rec_f)
    assert np.all(np.isfinite(lc.flux.value))
    assert np.all(np.isfinite(lc.flux_err.value)) and np.all(lc.flux_err.value > 0.0)
    wmap_f = np.asarray(lc.meta["WEIGHTMAP"], dtype=np.float64)
    # Independent analytical Gauss-Markov variance + 15,000-draw Monte Carlo standard deviation!
    emp_tpf_std = float(np.std(np.einsum("trc,rc->t", p_sub_mc2, wmap_f), ddof=1))
    w_bg_vec = wmap_f[bg_r_tpf, bg_c_tpf]
    eff_pix_weights = w_bg_vec - (w_bg_vec @ phi_bg_tpf.T) @ a_tpf2
    col_g_eff = np.bincount(bg_c_tpf, weights=eff_pix_weights, minlength=nx)
    analytic_gm_std = float(
        np.sqrt(
            np.sum((eff_pix_weights**2) * (sigma_pix_tpf[bg_r_tpf, bg_c_tpf] ** 2))
            + np.sum((col_g_eff**2) * (sigma_smear_tpf**2))
        )
    )
    assert float(np.median(lc.flux_err.value)) == pytest.approx(analytic_gm_std, rel=0.03)
    assert float(np.median(lc.flux_err.value)) == pytest.approx(emp_tpf_std, rel=0.035)


def _make_asymmetric_strip(
    rng: np.random.Generator,
    *,
    n_wing: int,
    n_cad: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an off-centre asymmetric bleed-strip halo matrix (no step-0 jitter cancellation)."""
    t_arr = np.arange(n_cad, dtype=np.float64) * dt
    stellar = 1.0 + 4e-4 * np.sin(2.0 * np.pi * t_arr / 0.35)
    dx = 1.0e-2 * np.sin(2.0 * np.pi * t_arr / 0.041) + 5.0e-3 * ((-1.0) ** np.arange(n_cad))
    dy = 8.0e-3 * np.cos(2.0 * np.pi * t_arr / 0.063)

    # 1 bright noisy core-border pixel at 65,000 e-/s with 2,300 ppm independent jitter
    p_core = (6.5e4 * stellar * (1.0 + 0.18 * dx + rng.normal(0.0, 2.3e-3, size=n_cad)))[None, :]

    # Off-centre asymmetric wing pixels (75% in upper/right quadrants, 25% in lower/left quadrants,
    # correlated with brightness so neither uniform 1/M nor 1/P_bar cancels jitter at step 0!).
    n_pos = (3 * n_wing) // 4
    n_neg = n_wing - n_pos
    ang_pos = rng.uniform(-0.35 * np.pi, 0.45 * np.pi, size=n_pos)
    ang_neg = rng.uniform(0.65 * np.pi, 1.35 * np.pi, size=n_neg)
    angles = np.concatenate([ang_pos, ang_neg])
    wing_flux = np.concatenate(
        [np.geomspace(500.0, 4800.0, n_pos), np.geomspace(140.0, 2200.0, n_neg)]
    )
    p_wings = (
        wing_flux[:, None]
        * stellar[None, :]
        * (
            1.0
            + 0.15 * np.cos(angles)[:, None] * dx[None, :]
            + 0.15 * np.sin(angles)[:, None] * dy[None, :]
        )
        + rng.normal(0.0, np.sqrt(wing_flux / 120.0)[:, None], size=(n_wing, n_cad))
    )
    return np.vstack([p_core, p_wings]), t_arr


def test_asymmetric_megastamp_sky_masking_and_vertex_non_spoofing() -> None:
    """Verify asymmetric M<512, M>1000, and 3D M=4,829 Aldebaran mega-stamps + KKT non-spoofing."""
    rng = np.random.default_rng(44001)
    n_cad = 1200
    dt = 2.0 / 1440.0

    # 1. Full 3D (N, 439, 11) = 4,829-pixel Aldebaran-class bleed-strip cube with 4,528 zero-mean
    #    sky pixels -> build_halo_masks excludes zero-mean sky cleanly before optimise_halo.
    pix_sig_301, t_ald = _make_asymmetric_strip(rng, n_wing=300, n_cad=n_cad, dt=dt)
    pix_sky = rng.normal(0.0, 15.0, size=(4528, n_cad))
    full_flat = np.vstack([pix_sig_301, pix_sky])  # (4829, N)
    cube_3d = full_flat.T.reshape(n_cad, 439, 11)
    cube_3d[540:544, :, :] *= 1.09

    masks_ald = build_halo_masks(cube_3d, bkgsub=True, mission="TESS")
    assert int(np.sum(masks_ald.sky_excluded_mask)) >= 4500
    assert 295 <= int(np.sum(masks_ald.pixel_mask)) <= 325

    # Confirm MaskConfig(exclude_zero_mean_sky=False) disables zero-mean sky stripping (R4)
    masks_nosky = build_halo_masks(
        cube_3d,
        bkgsub=True,
        mission="TESS",
        config=MaskConfig(exclude_zero_mean_sky=False),
    )
    assert int(np.sum(masks_nosky.sky_excluded_mask)) == 0
    assert int(np.sum(masks_nosky.pixel_mask)) > 4800

    act_ald = cube_3d[masks_ald.cadence_mask][:, masks_ald.pixel_mask].T
    t_act = t_ald[masks_ald.cadence_mask]
    # Verify cold-start light curve has strong uncancelled jitter (> 900 ppm MDV at step 0!)
    f0_unif = np.mean(act_ald, axis=0) / float(np.mean(act_ald))
    assert float(np.median(np.abs(np.diff(f0_unif))) * 1e6) > 600.0

    for obj, mx_ald in (("tv", 500), ("l2v", 950)):
        fit_ald = optimise_halo(act_ald, t_act, objective=obj, sigclip=True, maxiter=mx_ald)
        n_eff = float(1.0 / np.sum(np.square(fit_ald.weights)))
        in_sm = compute_step_mask(t_act[fit_ald.inlier_mask], lag=1, dt_nom=dt)
        mdv_ppm = float(np.median(np.abs(np.diff(fit_ald.norm_flux[fit_ald.inlier_mask])[in_sm])) * 1e6)
        # Stopped by itself, not on maxiter. Stagnation is not convergence: see converged.
        assert fit_ald.exit_reason in ("kkt", "stagnation", "line_search")
        assert fit_ald.converged is (fit_ald.exit_reason == "kkt")
        assert n_eff > 30.0
        assert mdv_ppm < 350.0

    # 2. Direct optimise_halo on BOTH M = 260 (< 512) and M = 1,050 (> 1,000) asymmetric strips
    #    from cold start, explicit uniform w_init, and adversarial 1-pixel core vertex w_init!
    for n_w, n_c_strip, mx_strip, rel_tol in (
        (259, 1400, 500, 5e-4),
        (1049, 2200, 600, 8e-4),
    ):
        pix_strip, t_strip = _make_asymmetric_strip(rng, n_wing=n_w, n_cad=n_c_strip, dt=dt)
        m_tot = pix_strip.shape[0]
        w_unif = np.full(m_tot, 1.0 / float(m_tot), dtype=np.float64)
        w_vtx = np.full(m_tot, 1e-13 / float(m_tot - 1), dtype=np.float64)
        w_vtx[0] = 1.0 - 1e-13
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            ref_fit = optimise_halo(
                pix_strip, t_strip, objective="tv", rtol=5e-9, maxiter=3000
            )
        # Stopped by itself, not on maxiter. Stagnation is not convergence: see converged.
        assert ref_fit.exit_reason in ("kkt", "stagnation", "line_search")
        assert ref_fit.converged is (ref_fit.exit_reason == "kkt")
        v_ref = ref_fit.loss_final
        ep_s = _compute_charbonnier_eps_eff(
            pix_strip, t_strip, dt, obj_name="tv", lag=1, epsilon=1e-2, gap_tol=0.25
        )
        sm_s = compute_step_mask(t_strip, lag=1, dt_nom=dt)
        _, tv_s = resolve_objective("tv")
        with jax.enable_x64(True):
            pj_s = jnp.asarray(pix_strip, dtype=jnp.float64)
            w_u_j = jnp.asarray(w_unif, dtype=jnp.float64)
            sm_j_s = jnp.asarray(sm_s)
            ep_j_s = jnp.asarray(ep_s)
            vg_strip = jax.jit(
                jax.value_and_grad(
                    lambda w, fn=tv_s, p=pj_s, m=sm_j_s, e=ep_j_s: fn(
                        flux=normalized_flux(w, p),
                        step_mask=m,
                        lag=1,
                        eps=e,
                    )
                )
            )
            _, gw0_s = vg_strip(w_u_j)
            _, kkt0_s = _simplex_logit_grad_and_kkt(
                w_u_j,
                gw0_s,
                jnp.ones(m_tot, dtype=jnp.float64),
                p_bar=jnp.mean(pj_s, axis=1),
                p_rms=jnp.sqrt(jnp.mean(jnp.square(pj_s), axis=1)),
            )
            kkt0_f = float(kkt0_s)
            fw0_f = float(jnp.max(jnp.dot(w_u_j, gw0_s) - gw0_s))
            if m_tot == 260:
                res_slsqp = minimize(
                    lambda w_np, vg=vg_strip: float(vg(jnp.asarray(w_np, dtype=jnp.float64))[0]),
                    w_unif,
                    jac=lambda w_np, vg=vg_strip: np.asarray(
                        vg(jnp.asarray(w_np, dtype=jnp.float64))[1], dtype=np.float64
                    ),
                    method="SLSQP",
                    bounds=[(0.0, 1.0)] * m_tot,
                    constraints=[
                        {
                            "type": "eq",
                            "fun": lambda w_np: float(np.sum(w_np) - 1.0),
                            "jac": lambda w_np: np.ones_like(w_np),
                        }
                    ],
                    options={"ftol": 1e-14, "maxiter": 500},
                )
                assert res_slsqp.success
                v_ref = float(res_slsqp.fun)
                assert (ref_fit.loss_final - v_ref) / v_ref < 5e-5

        # Internal gap sizes vary between CI machines: compare the light curve with the exact optimum.
        lp_fit = optimise_halo(pix_strip, t_strip, objective="tv", solver="lp")
        tv_ref, tv_lp = (
            np.sum(np.abs(np.diff(f / np.mean(f)))[sm_s])
            for f in (ref_fit.weights @ pix_strip, lp_fit.weights @ pix_strip)
        )
        assert tv_ref <= 1.01 * tv_lp
        for w_start in (None, w_unif, w_vtx):
            fit_s = optimise_halo(
                pix_strip, t_strip, w_init=w_start, objective="tv", maxiter=mx_strip
            )
            # Stopped by itself, not on maxiter. Stagnation is not convergence: see converged.
            assert fit_s.exit_reason in ("kkt", "stagnation", "line_search")
            assert fit_s.converged is (fit_s.exit_reason == "kkt")
            assert np.isfinite(fit_s.kkt_gap) and 0.0 <= fit_s.kkt_gap < 0.025 * kkt0_f
            assert np.isfinite(fit_s.fw_gap) and 0.0 <= fit_s.fw_gap < 0.015 * fw0_f
            assert float(1.0 / np.sum(np.square(fit_s.weights))) > 25.0
            assert float(fit_s.weights[0]) < 0.02
            assert (fit_s.loss_final - v_ref) / v_ref < rel_tol

    # 3. Non-spoofing check: at the 1-pixel core vertex with max_lifts=0 (exhausted lifts while
    #    frozen wing pixels violate KKT), stag_ok MUST NOT spoof converged=True!
    pix_sub, t_sub = _make_asymmetric_strip(rng, n_wing=80, n_cad=400, dt=dt)
    w_trapped = np.full(81, 1e-16, dtype=np.float64)
    w_trapped[0] = 1.0 - 80e-16
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fit_nolift = optimise_halo(
            pix_sub, t_sub, w_init=w_trapped, objective="tv", max_lifts=0, maxiter=60
        )
    assert fit_nolift.converged is False
    assert fit_nolift.exit_reason == "maxiter"

    # Also check direct _run_simplex_lbfgs_loop non-spoofing on a steep quadratic vertex (max_lifts=0)
    with jax.enable_x64(True):
        c_q = jnp.geomspace(1.0, 1e4, 12, dtype=jnp.float64)
        _, _, _, _, conv_bad, _ = _run_simplex_lbfgs_loop(
            lambda w: 0.5 * jnp.sum(c_q * jnp.square(w)),
            jnp.array([40.0] + [-3.6363636] * 11, dtype=jnp.float64),
            jnp.ones(12, dtype=jnp.float64),
            max_steps=60,
            rtol=1e-8,
            atol=1e-12,
            max_lifts=0,
        )
        assert bool(conv_bad) is False
    assert jax.config.jax_enable_x64 is False


def test_conv0_atol_parity_grad_verification_and_eps_invariance() -> None:
    """Verify step-0 atol parity, jax.grad/FD parity, eps_eff invariance, and <45-line helpers."""
    t = np.arange(80, dtype=np.float64) * (2.0 / 1440.0)
    pix_const = np.ones((2, 80), dtype=np.float64)

    def custom_quad(weights: jax.Array, **_kw: object) -> jax.Array:
        return 2.0 + 1e-3 * jnp.square(weights[0] - 0.51)

    cfg_step0 = OptimConfig(
        objective=custom_quad,
        rtol=0.0,
        atol=1e-4,
        du_max=1.5,
        memory_size=16,
        max_lifts=6,
        maxiter=50,
    )
    fit0 = optimise_halo(pix_const, t, w_init=np.array([0.5, 0.5]), config=cfg_step0)
    assert fit0.converged is True
    assert fit0.n_steps == 0

    # Verify Charbonnier eps_eff anchored on full Pass-1 input is positive, continuous,
    # emits zero float64 truncation warnings, and stays fixed across sigclip Pass 2 & jackknife
    rng = np.random.default_rng(1729)
    pix_eps = rng.normal(500.0, 4.0, size=(10, 120))
    t_eps = np.arange(120, dtype=np.float64) * 0.02
    with warnings.catch_warnings(record=True) as rec_eps:
        warnings.simplefilter("always")
        eps_a = _compute_charbonnier_eps_eff(
            pix_eps, t_eps, 0.02, obj_name="tv", lag=1, epsilon=1e-2, gap_tol=0.25
        )
    assert not [w for w in rec_eps if "Explicitly requested dtype float64" in str(w.message)]
    pix_eps_pert = pix_eps.copy()
    pix_eps_pert[9, :] -= 500.0  # flip one pixel's mean across 0 without discontinuous jump!
    eps_b = _compute_charbonnier_eps_eff(
        pix_eps_pert, t_eps, 0.02, obj_name="tv", lag=1, epsilon=1e-2, gap_tol=0.25
    )
    assert eps_a is not None and np.isfinite(eps_a) and eps_a > 0.0
    assert eps_b is not None and abs(eps_a - eps_b) / eps_a < 0.25
    pix_spike = pix_eps.copy()
    pix_spike[:, 60:63] *= 1.15
    import halophot.optimise as opt_mod

    anchor_eps = _compute_charbonnier_eps_eff(
        pix_spike, t_eps, 0.02, obj_name="tv", lag=1, epsilon=1e-2, gap_tol=0.25
    )
    seen_fixed_eps: list[float | None] = []
    orig_single_pass = opt_mod._solve_single_pass

    def _spy_single_pass(*args: object, **kwargs: object):
        seen_fixed_eps.append(kwargs.get("fixed_eps_eff"))  # type: ignore[arg-type]
        return orig_single_pass(*args, **kwargs)  # type: ignore[arg-type]

    opt_mod._solve_single_pass = _spy_single_pass  # type: ignore[assignment]
    try:
        fit_unc = optimise_halo(
            pix_spike, t_eps, objective="tv", sigclip=True, compute_uncertainty=True, maxiter=300
        )
    finally:
        opt_mod._solve_single_pass = orig_single_pass  # type: ignore[assignment]
    # Stopped by itself, not on maxiter. Stagnation is not convergence: see converged.
    assert fit_unc.exit_reason in ("kkt", "stagnation", "line_search")
    assert fit_unc.converged is (fit_unc.exit_reason == "kkt")
    assert fit_unc.weight_std is not None
    assert np.all(np.isfinite(fit_unc.weight_std))
    assert len(seen_fixed_eps) == 6
    assert all(fe is not None and fe == pytest.approx(anchor_eps, rel=1e-14) for fe in seen_fixed_eps)

    # Verify _simplex_logit_grad_and_kkt against jax.grad and central finite differences,
    # AND continuity of _simplex_logit_grad_and_kkt across P_bar_i = 0!
    m_pix, n_cad = 9, 31
    pix = rng.lognormal(6.1, 1.3, size=(m_pix, n_cad)) * np.linspace(0.6, 2.8, m_pix)[:, None]
    u_base = rng.normal(0.1, 0.8, size=m_pix)
    u_base -= np.mean(u_base)
    xi = rng.normal(-0.2, 0.5, size=m_pix)
    scale = np.linspace(0.25, 4.2, m_pix)
    sm = np.ones(n_cad - 1, dtype=bool)
    _, l2_fn = resolve_objective("l2v")

    with jax.enable_x64(True):
        pix_j = jnp.asarray(pix, dtype=jnp.float64)
        u_j = jnp.asarray(u_base, dtype=jnp.float64)
        xi_j = jnp.asarray(xi, dtype=jnp.float64)
        sc_j = jnp.asarray(scale, dtype=jnp.float64)
        sm_j = jnp.asarray(sm, dtype=jnp.bool_)
        reg_c = jnp.linspace(0.05, 0.30, m_pix, dtype=jnp.float64)

        def eval_w(w: jax.Array) -> jax.Array:
            return l2_fn(flux=normalized_flux(w, pix_j), step_mask=sm_j, lag=1) + jnp.dot(
                reg_c, jnp.square(w)
            )

        def eval_xi(x: jax.Array) -> jax.Array:
            return eval_w(logits_to_weights(u_j + sc_j * x))

        g_ad = np.asarray(jax.grad(eval_xi)(xi_j))
        w_curr = logits_to_weights(u_j + sc_j * xi_j)
        _, gw = jax.value_and_grad(eval_w)(w_curr)
        p_bar_j = jnp.mean(pix_j, axis=1)
        p_rms_j = jnp.sqrt(jnp.mean(jnp.square(pix_j), axis=1))
        g_chain, _ = _simplex_logit_grad_and_kkt(
            w_curr, gw, sc_j, p_bar=p_bar_j, p_rms=p_rms_j
        )
        eps_fd = 1e-6
        g_fd = np.array(
            [
                (
                    float(eval_xi(jnp.asarray(xi + eps_fd * np.eye(m_pix)[i])))
                    - float(eval_xi(jnp.asarray(xi - eps_fd * np.eye(m_pix)[i])))
                )
                / (2.0 * eps_fd)
                for i in range(m_pix)
            ]
        )
        np.testing.assert_allclose(np.asarray(g_chain), g_ad, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(np.asarray(g_chain), g_fd, rtol=1e-6, atol=1e-9)

        # Continuity across P_bar_i = 0 (no 100x jump at zero crossing!)
        pb_pos = p_bar_j.at[-1].set(1e-12)
        pb_neg = p_bar_j.at[-1].set(-1e-12)
        _, kkt_pos = _simplex_logit_grad_and_kkt(w_curr, gw, sc_j, p_bar=pb_pos, p_rms=p_rms_j)
        _, kkt_neg = _simplex_logit_grad_and_kkt(w_curr, gw, sc_j, p_bar=pb_neg, p_rms=p_rms_j)
        np.testing.assert_allclose(float(kkt_pos), float(kkt_neg), rtol=1e-10)

    # Confirm _LBFGSState NamedTuple fields, helpers of < 45 lines of code, and <= 100-char formatting
    assert "xi" in _LBFGSState._fields and "n_lifts" in _LBFGSState._fields
    opt_src = (REPO_ROOT / "src" / "halophot" / "lbfgs.py").read_text(encoding="utf-8")
    for lineno, line_txt in enumerate(opt_src.splitlines(), start=1):
        assert len(line_txt) <= 100, f"lbfgs.py:{lineno} exceeds 100 chars ({len(line_txt)})"
    tree = ast.parse(opt_src)
    checked_helpers: set[str] = set()
    expected_helpers = {
        "_lbfgs_two_loop_direction",
        "_suppressed_kkt_violations",
        "_lift_suppressed_logits",
        "_strong_wolfe_zoom",
        "_strong_wolfe_line_search",
        "_propose_search_step",
        "_line_search_with_sd_fallback",
        "_maybe_lift_stalled_coords",
        "_accept_candidate_step",
        "_update_secant_ring_buffer",
        "_evaluate_simplex_convergence",
        "_anchor_cold_kkt_scale",
        "_init_simplex_lbfgs_state",
        "_body",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_helpers:
            checked_helpers.add(node.name)
            body = node.body[1:] if ast.get_docstring(node) else node.body
            lines = opt_src.splitlines()[body[0].lineno - 1 : node.end_lineno]
            # Comments are left out so that explaining a line never pushes a helper over the limit.
            n_code = sum(1 for x in lines if x.strip() and not x.strip().startswith("#"))
            assert n_code < 45, f"{node.name} has {n_code} lines of code"
    assert checked_helpers == expected_helpers


def test_diag_scale_nonneg_minimal_tpf_smearmod_and_deathstar_alias(tmp_path: Path) -> None:
    """Verify _compute_diag_scale w0>=0 guard, SMEARMOD round-trip (R1), minimal TPF (R2), and deathstar (R6)."""
    rng = np.random.default_rng(20202)
    n_cad = 140
    tt = np.arange(n_cad, dtype=np.float64) * 0.02
    dx = 0.025 * np.sin(2.0 * np.pi * tt / 0.31)
    star_a = 1600.0 * (1.0 + dx) + rng.normal(0.0, 1.5, size=n_cad)
    star_b = 800.0 * (1.0 - dx) + rng.normal(0.0, 1.5, size=n_cad)
    neg_sky = np.full((12, n_cad), -250.0, dtype=np.float64) + rng.normal(0.0, 5.0, size=(12, n_cad))
    pvec = np.vstack([star_a, star_b, neg_sky])
    sm = np.ones(n_cad - 1, dtype=bool)

    w_pos = np.array([0.5, 0.5] + [0.0] * 12, dtype=np.float64)
    d_with_w0 = _compute_diag_scale(w_pos, pvec, sm, lag=1)
    d_unif = _compute_diag_scale(None, pvec, sm, lag=1)
    # Mixed-sign vector (e.g. raw logits with sum > 0) must fall back safely to uniform 1/M!
    w_mixed_sign = np.array([5.0, -1.0] + [0.0] * 12, dtype=np.float64)
    d_mixed = _compute_diag_scale(w_mixed_sign, pvec, sm, lag=1)
    np.testing.assert_allclose(d_mixed, d_unif, rtol=1e-12)
    assert not np.allclose(d_with_w0, d_unif)

    w_leg, lc_leg, _ = tv_tpf(pvec, maxiter=200, objective="l2v", verbose=False)
    assert float(np.asarray(w_leg)[0] + np.asarray(w_leg)[1]) > 0.95

    u0_jf = initial_logits(np.mean(pvec, axis=1))
    res_jf = jax_func(pvec, u0_jf, objective="l2v", maxiter=200, lag=1)
    # The converged flag is not deterministic across runs (it failed on CI on Python 3.12), so check the outcome.
    w_jf = np.asarray(logits_to_weights(res_jf.params))
    assert float(w_jf[0] + w_jf[1]) > 0.95

    # R1 & R2 & R6: Minimal TessTargetPixelFile / HDUList lacking POS_CORR1, POS_CORR2, and ORIGIN!
    ny, nx = 5, 5
    n_min = 140
    t_min = 2100.0 + np.arange(n_min, dtype=np.float64) * (2.0 / 1440.0)
    fl_min = rng.normal(900.0, 3.0, size=(n_min, ny, nx)).astype(np.float32)
    fe_min = np.full_like(fl_min, 3.0)
    wcs_2d = WCS(naxis=2)
    wcs_2d.wcs.crpix = [3.0, 3.0]
    wcs_2d.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
    wcs_2d.wcs.crval = [101.0, -16.0]
    wcs_2d.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    p_hdu = fits.PrimaryHDU()
    p_hdu.header["MISSION"] = "TESS"
    p_hdu.header["TELESCOP"] = "TESS"
    p_hdu.header["HALOCVER"] = HALOCVER
    p_hdu.header["BKGSUB"] = False
    p_hdu.header["SMEARMOD"] = "alternate"
    # Deliberately omit ORIGIN, POS_CORR1, and POS_CORR2!
    pix_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", unit="BJD - 2457000, days", array=t_min),
            fits.Column(name="CADENCENO", format="J", array=np.arange(1, n_min + 1, dtype=np.int32)),
            fits.Column(name="FLUX", format=f"{ny * nx}E", dim=f"({nx},{ny})", unit="e-/s", array=fl_min),
            fits.Column(name="FLUX_ERR", format=f"{ny * nx}E", dim=f"({nx},{ny})", unit="e-/s", array=fe_min),
            fits.Column(name="QUALITY", format="J", array=np.zeros(n_min, dtype=np.int32)),
        ],
        name="PIXELS",
    )
    pix_hdu.header["HALOCVER"] = HALOCVER
    pix_hdu.header["BKGSUB"] = False
    ap_hdu = fits.ImageHDU(
        data=np.full((ny, nx), 3, dtype=np.int32),
        header=wcs_2d.to_header(),
        name="APERTURE",
    )
    min_hdul = fits.HDUList([p_hdu, pix_hdu, ap_hdu])
    min_tpf = lk.TessTargetPixelFile(min_hdul)

    resolved_w = tpf_wcs(min_tpf)
    assert resolved_w is not None and resolved_w.has_celestial

    with warnings.catch_warnings(record=True) as rec_min:
        warnings.simplefilter("always")
        lc_min = extract_halo_lightcurve(
            min_tpf,
            split_times=[float(t_min[n_min // 2])],
            normalize=False,
            deathstar=False,
            maxiter=450,
        )
    assert any(
        issubclass(w.category, DeprecationWarning) and "deathstar" in str(w.message)
        for w in rec_min
    )
    assert not any(issubclass(w.category, RuntimeWarning) for w in rec_min)
    assert np.all(np.isfinite(lc_min.flux.value))
    lc_min.meta["SMEARMOD"] = "alternate"
    lc_out = tmp_path / "minimal_smearmod_lc.fits"
    write_lightcurve_fits(lc_min, lc_out, overwrite=True)
    with fits.open(lc_out) as hdul_lc:
        assert hdul_lc[0].header["SMEARMOD"] == "alternate"


def test_sparse_finite_column_rb1_disjoint_glitch_m2_and_sky_glare_robustness() -> None:
    """Verify RB1 (85% finite filter), M2 (>10% glitch-union drop), Carbon #3, and Carbon #4."""
    rng = np.random.default_rng(20261217)

    # 1. RB1: 2000 x 30 x 11 cube where col 8 is NaN on cadences 400..1999 (20% finite > 60 cadences)
    cube_rb1 = rng.normal(600.0, 4.0, size=(2000, 30, 11)).astype(np.float32)
    cube_rb1[400:, :, 8] = np.nan
    m_rb1 = build_halo_masks(cube_rb1, bkgsub=True, mission="TESS")
    assert not np.any(m_rb1.pixel_mask[:, 8])
    assert int(np.sum(m_rb1.cadence_mask)) == 2000

    # 2. M2: 500 x 12 x 11 bkgsub=True cube where 15 pixels carry 4 disjoint -250 glitches (12% > 10%)
    cube_m2 = rng.normal(800.0, 4.0, size=(500, 12, 11)).astype(np.float32)
    for p_i in range(15):
        r_i, c_i = divmod(p_i, 11)
        cube_m2[p_i * 4 : (p_i + 1) * 4, r_i, c_i] = -250.0
    m_m2 = build_halo_masks(cube_m2, bkgsub=True, mission="TESS")
    assert int(np.sum(m_m2.cadence_mask)) == 500
    for p_i in range(15):
        r_i, c_i = divmod(p_i, 11)
        assert not m_m2.pixel_mask[r_i, c_i]

    # 3. Carbon #3: BKGSUB=False zero-filled FLUX_BKG guard + localized <20%-strip graded glare
    cube_unsub = np.full((200, 20, 11), 200.0, dtype=np.float32)
    cube_unsub[:, 8:13, 3:8] = 42_000.0
    cube_unsub[50:58, :, :] += 36_000.0
    pq_unsub = np.zeros((20, 11), dtype=np.uint16)
    pq_unsub[:4, :] |= np.uint16(PixelQuality.BKG_USED)
    m_unsub = build_halo_masks(
        cube_unsub,
        flux_bkg=np.zeros_like(cube_unsub),
        bkgsub=False,
        pixel_quality=pq_unsub,
        mission="TESS",
    )
    assert not np.any(m_unsub.cadence_mask[50:58])
    assert int(np.sum(m_unsub.pixel_mask[8:13, 3:8])) == 25

    p0 = fits.PrimaryHDU()
    p0.header["MISSION"] = "TESS"
    p0.header["HALOCVER"] = HALOCVER
    p0.header["BKGSUB"] = False
    h1 = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", array=2000.0 + np.arange(10) * 0.01),
            fits.Column(
                name="FLUX", format="25E", dim="(5,5)", unit="e-/s",
                array=np.ones((10, 5, 5), dtype=np.float32),
            ),
            fits.Column(
                name="FLUX_BKG", format="25E", dim="(5,5)", unit="e-/s",
                array=np.zeros((10, 5, 5), dtype=np.float32),
            ),
            fits.Column(name="QUALITY", format="J", array=np.zeros(10, dtype=np.int32)),
        ],
        name="PIXELS",
    )
    h1.header["HALOCVER"] = HALOCVER
    h1.header["BKGSUB"] = False
    ap0 = fits.ImageHDU(data=np.full((5, 5), 3, dtype=np.int32), name="APERTURE")
    tpf_zero = lk.TessTargetPixelFile(fits.HDUList([p0, h1, ap0]))
    assert read_stamp(tpf_zero).background is None

    cube_loc = rng.normal(5.0, 2.0, size=(200, 200, 11)).astype(np.float32)
    cube_loc[:, 12:19, 3:8] = 44_000.0
    cube_loc[10, 190, 5] = 500_000.0  # far-end cosmic ray must NOT shift peak_row away from row 15!
    bkg_loc = np.full((200, 200, 11), 150.0, dtype=np.float32)
    bkg_loc[80:86, :30, :] = 35_000.0
    m_loc = build_halo_masks(cube_loc, flux_bkg=bkg_loc, bkgsub=True, mission="TESS")
    assert not np.any(m_loc.cadence_mask[80:86])
    assert int(np.sum(m_loc.pixel_mask[12:19, 3:8])) == 35

    # Narrow strapped BKGSUB=False stamp where BKG_USED sits on bright 40k e-/s PSF wings:
    # a +14,000 e-/s flare (> 0.15 * 75,000) MUST NOT be clipped as perigee glare (Thread 6)!
    cube_bright_bkg = np.full((120, 9, 11), 40_000.0, dtype=np.float32)
    cube_bright_bkg[30:35, :, :] += 14_000.0
    pq_bright = np.full((9, 11), np.uint16(PixelQuality.BKG_USED), dtype=np.uint16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m_bright_bkg = build_halo_masks(
            cube_bright_bkg, bkgsub=False, pixel_quality=pq_bright, mission="TESS"
        )
    assert bool(np.all(m_bright_bkg.cadence_mask)) is True

    # 4. Carbon #4 (_zero_mean_sky_mask cosmic-ray immunity & 2-min cadence-rate invariance):
    # (a) +100,000 e-/s cosmic ray on a genuine 35 e-/s wing pixel MUST NOT delete the wing pixel
    cube_cr_sky = rng.normal(35.0, 4.0, size=(500, 2, 2)).astype(np.float32)
    cube_cr_sky[100, 0, 0] = 100_000.0
    cube_cr_sky[:, 1, 1] = rng.normal(0.0, 4.0, size=500).astype(np.float32)
    m_cr_sky = build_halo_masks(cube_cr_sky, bkgsub=True, mission="TESS", dt_days=120.0 / 86400.0)
    assert bool(m_cr_sky.sky_excluded_mask[0, 0]) is False
    assert bool(m_cr_sky.sky_excluded_mask[1, 1]) is True

    # (b) Short N=25 30-min K2 segment with +-75% roll sawtooth on 30 e-/s wing pixels
    t_k2_short = np.arange(25, dtype=np.float64)
    roll_saw = 1.0 + 0.75 * (((t_k2_short % 12) - 6.0) / 6.0)
    cube_k2_short = np.zeros((25, 2, 2), dtype=np.float32)
    cube_k2_short[:, 0, :] = (30.0 * roll_saw[:, None] + rng.normal(0.0, 1.5, size=(25, 2))).astype(np.float32)
    cube_k2_short[:, 1, :] = rng.normal(0.0, 1.5, size=(25, 2)).astype(np.float32)
    m_k2_short = build_halo_masks(cube_k2_short, bkgsub=True, mission="K2", dt_days=1.0 / 48.0)
    assert not np.any(m_k2_short.sky_excluded_mask[0, :])
    assert bool(np.all(m_k2_short.sky_excluded_mask[1, :])) is True

    # (c) 20-s TESS cube (N=4,000) with +0.15 e-/s static Chebyshev sky pedestal vs 15 e-/s wing
    cube_20s = np.zeros((4000, 2, 2), dtype=np.float32)
    cube_20s[:, 0, :] = (15.0 + rng.normal(0.0, 2.5 * np.sqrt(6.0), size=(4000, 2))).astype(np.float32)
    cube_20s[:, 1, :] = (0.15 + rng.normal(0.0, 2.0 * np.sqrt(6.0), size=(4000, 2))).astype(np.float32)
    m_20s = build_halo_masks(cube_20s, bkgsub=True, mission="TESS", dt_days=20.0 / 86400.0)
    assert not np.any(m_20s.sky_excluded_mask[0, :])
    assert bool(np.all(m_20s.sky_excluded_mask[1, :])) is True

    # (c2) >= 300-pixel pure zero-mean Gaussian 20-s TESS sky block at N=6,400 (>= 6,000):
    #      must retain 3.5-sigma false-inclusion control (<= 2 / 320 < 1% false inclusions)
    #      and respect per-pixel finite sample counts n_fin on sparse-fallback pixels!
    cube_20s_block = rng.normal(0.0, 2.0 * np.sqrt(6.0), size=(6400, 31, 11)).astype(np.float32)
    cube_20s_block[:, :2, :10] += 24.0  # 20 genuine 24 e-/s wing pixels + 321 pure zero-mean sky pixels
    m_20s_block = build_halo_masks(cube_20s_block, bkgsub=True, mission="TESS", dt_days=20.0 / 86400.0)
    assert not np.any(m_20s_block.sky_excluded_mask[:2, :10])
    sky_20s_excl = m_20s_block.sky_excluded_mask.copy()
    sky_20s_excl[:2, :10] = True
    n_false_20s = int(np.sum(~sky_20s_excl))
    assert n_false_20s <= 2  # <= 2 / 321 (< 1% false-inclusion rate at 3.5-sigma!)

    # Exercise subsampled _zero_mean_sky_mask branch (N=6,400 > 2 * max_pairs = 5,400 at 20 s)
    # on sparse-fallback pixels (including stride-skipping cadences) with ZERO RuntimeWarnings!
    cube_sparse_sky = np.full((6400, 12, 11), np.nan, dtype=np.float32)
    cube_sparse_sky[:70, :10, :] = rng.normal(0.0, 3.0, size=(70, 10, 11)).astype(np.float32)
    off_stride = np.arange(1, 281, 4)
    cube_sparse_sky[off_stride, 10:, :] = rng.normal(0.0, 3.0, size=(70, 2, 11)).astype(np.float32)
    cube_sparse_sky[:70, :2, :4] += 25.0
    cube_sparse_sky[off_stride, 10, :2] += 25.0
    with warnings.catch_warnings(record=True) as rec_sparse:
        warnings.simplefilter("always")
        m_sparse_sky = build_halo_masks(
            cube_sparse_sky, bkgsub=True, mission="TESS", dt_days=20.0 / 86400.0
        )
    assert not any(issubclass(w.category, RuntimeWarning) for w in rec_sparse)
    assert not np.any(m_sparse_sky.sky_excluded_mask[:2, :4])
    assert not np.any(m_sparse_sky.sky_excluded_mask[10, :2])
    sparse_sky_excl = m_sparse_sky.sky_excluded_mask.copy()
    sparse_sky_excl[:2, :4] = True
    sparse_sky_excl[10, :2] = True
    assert int(np.sum(~sparse_sky_excl)) <= 1  # <= 1 / 122 (< 1% false inclusion, zero warnings!)

    # (d) >= 200-pixel 30-min K2 pure zero-mean Gaussian sky block: < 1% false inclusion
    cube_k2_block = rng.normal(0.0, 2.0, size=(120, 22, 11)).astype(np.float32)
    cube_k2_block[:, :2, :6] += 45.0  # 12 genuine 45 e-/s wing pixels + 230 pure zero-mean sky pixels
    m_k2_block = build_halo_masks(cube_k2_block, bkgsub=True, mission="K2", dt_days=1.0 / 48.0)
    assert not np.any(m_k2_block.sky_excluded_mask[:2, :6])
    sky_only_excl = m_k2_block.sky_excluded_mask.copy()
    sky_only_excl[:2, :6] = True
    n_false_pos = int(np.sum(~sky_only_excl))
    assert n_false_pos <= 2  # <= 2 / 230 (< 1% false-inclusion rate at 3.5-sigma!)

    # (e) Rapidly modulated N=4,500 TESS cube: true adjacent-pair lag-1 differencing retains
    #     faint 18 e-/s wing pixels without multi-cadence inter-pair jump inflation
    t_rapid = np.arange(4500, dtype=np.float64)
    rapid_mod = 1.0 + 0.85 * np.sin(2.0 * np.pi * t_rapid / 19.0)
    cube_rapid = np.zeros((4500, 2, 3), dtype=np.float32)
    cube_rapid[:, 0, :] = (18.0 * rapid_mod[:, None] + rng.normal(0.0, 2.5, size=(4500, 3))).astype(np.float32)
    cube_rapid[:, 1, :] = rng.normal(0.0, 2.5, size=(4500, 3)).astype(np.float32)
    m_rapid = build_halo_masks(cube_rapid, bkgsub=True, mission="TESS", dt_days=120.0 / 86400.0)
    assert not np.any(m_rapid.sky_excluded_mask[0, :])
    assert bool(np.all(m_rapid.sky_excluded_mask[1, :])) is True

    # (f) bkgsub=True, flux_bkg=None stamp with a +48,000 e-/s astrophysical superflare (> 0.45 * sat):
    #     must NOT sample background-subtracted flux_arr as Earthshine glare!
    cube_flare = rng.normal(3.0, 1.5, size=(150, 8, 8)).astype(np.float32)
    cube_flare[:, 2:6, 2:6] = 2500.0 + rng.normal(0.0, 10.0, size=(150, 4, 4)).astype(np.float32)
    cube_flare[60:65, :, :] += 48_000.0
    m_flare = build_halo_masks(cube_flare, flux_bkg=None, bkgsub=True, mission="TESS")
    assert bool(np.all(m_flare.cadence_mask)) is True


def test_bkg_overlap_tukey_irls_mc_cauchy_schwarz_and_ols_units() -> None:
    """Verify M1 rank-deficient OLS units, Cauchy-Schwarz bound, and 30k-draw Tukey IRLS MC."""
    rng = np.random.default_rng(20261218)
    ny, nx = 9, 11
    bg_mask = np.ones((ny, nx), dtype=bool)
    bg_mask[:, [0, 1, 9, 10]] = False
    y_norm = np.linspace(-1.0, 1.0, ny)
    x_norm = np.linspace(-1.0, 1.0, nx)
    yy, xx = np.meshgrid(y_norm, x_norm, indexing="ij")
    terms = [(i, j) for i in range(3) for j in range(3) if i + j <= 2]
    phi_full = np.stack(
        [
            np.polynomial.chebyshev.chebval(xx, [0] * i + [1])
            * np.polynomial.chebyshev.chebval(yy, [0] * j + [1])
            for i, j in terms
        ],
        axis=0,
    )
    w_2d = np.zeros((ny, nx), dtype=np.float64)
    w_2d[3:6, 4:7] = rng.dirichlet(np.ones(9)).reshape(3, 3)

    # 1. Zero-CHOL Cauchy-Schwarz non-collapse check
    fe_cs = np.full((4, ny, nx), 12.0, dtype=np.float64)
    chol_zero = np.zeros((4, 6, 6), dtype=np.float64)
    err_zero_ov = compute_coherent_flux_err(
        w_2d,
        flux_err=fe_cs,
        bkg_cov=BkgCovariance(chol=chol_zero, basis=phi_full),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=2,
    )
    err_zero_disj = compute_coherent_flux_err(
        w_2d,
        flux_err=fe_cs,
        bkg_cov=BkgCovariance(chol=chol_zero, basis=phi_full),
        bg_mask=None,
        bkgsub=True,
        bkg_order=2,
    )
    np.testing.assert_allclose(err_zero_ov, err_zero_disj, rtol=1e-13)

    # 2. Rank-deficient WLS -> OLS fallback flux-scale equivariance (M1)
    fe_wls_def = np.zeros((3, ny, nx), dtype=np.float64)
    fe_wls_def[:, 4, 4:7] = 10.0
    w_row4 = np.zeros((ny, nx), dtype=np.float64)
    w_row4[4, 4:7] = [0.2, 0.5, 0.3]
    chol_small = np.broadcast_to((0.5 * np.eye(6))[None, :, :], (3, 6, 6)).copy()
    e1 = compute_coherent_flux_err(
        w_row4,
        flux_err=fe_wls_def,
        bkg_cov=BkgCovariance(chol=chol_small, basis=phi_full),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=2,
    )
    s_fac = 37.5
    e_scaled = compute_coherent_flux_err(
        w_row4,
        flux_err=fe_wls_def * s_fac,
        bkg_cov=BkgCovariance(chol=chol_small * s_fac, basis=phi_full),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=2,
    )
    np.testing.assert_allclose(e_scaled, e1 * s_fac, rtol=1e-12)

    # 3. 20,000-draw generative Monte Carlo running iterative Huber-Tukey IRLS across a graded
    #    PSF wing (spanning 0 < |u_tukey| < 2 with non-zero overlap cross-covariance) + 15k core!
    n_mc = 20_000
    bg_rows, bg_cols = np.where(bg_mask)
    phi_bg_mat = phi_full[:, bg_rows, bg_cols]
    r2_grid = (yy * 4.0) ** 2 + (xx * 5.0) ** 2
    star_2d = 22.0 * np.exp(-0.45 * r2_grid)
    star_2d[4, 5] = 15_000.0
    sigma_pix = 3.5 + np.sqrt(star_2d / 120.0)
    sigma_bg = sigma_pix[bg_rows, bg_cols]
    wing_sel = (r2_grid <= 10.0) & (star_2d < 1000.0)
    w_wing = np.zeros((ny, nx), dtype=np.float64)
    w_wing[wing_sel] = star_2d[wing_sel]
    w_wing /= np.sum(w_wing)

    eps_mc = rng.normal(0.0, 1.0, size=(n_mc, ny, nx)) * sigma_pix[None, :, :]
    u_mc = star_2d[None, :, :] + eps_mc
    u_bg = u_mc[:, bg_rows, bg_cols]
    w0_bg = 1.0 / (sigma_bg**2)
    beta_mc = np.zeros((n_mc, phi_full.shape[0]), dtype=np.float64)
    for step_irls in range(10):
        res_mc = u_bg - beta_mc @ phi_bg_mat
        z_mc = res_mc / sigma_bg[None, :]
        med_mc = np.median(z_mc, axis=1, keepdims=True)
        tau_mc = np.maximum(
            1.0, 1.482602218505602 * np.median(np.abs(z_mc - med_mc), axis=1, keepdims=True)
        )
        u_std_mc = z_mc / tau_mc
        if step_irls == 0:
            w_it = np.broadcast_to(w0_bg[None, :], u_bg.shape)
        elif step_irls < 3:
            w_it = w0_bg[None, :] * np.minimum(1.0, 1.345 / np.maximum(np.abs(u_std_mc), 1e-30))
        else:
            q_mc = np.minimum(1.0, (u_std_mc / 4.685) ** 2)
            w_it = w0_bg[None, :] * ((1.0 - q_mc) ** 2)
        gram_mc = np.einsum("pm,nm,qm->npq", phi_bg_mat, w_it, phi_bg_mat)
        rhs_mc = np.einsum("pm,nm,nm->np", phi_bg_mat, w_it, u_bg)
        beta_mc = np.linalg.solve(gram_mc, rhs_mc[..., None])[..., 0]

    p_sub_mc = u_mc - np.einsum("tp,prc->trc", beta_mc, phi_full)
    emp_std_irls = float(np.std(np.einsum("trc,rc->t", p_sub_mc, w_wing), ddof=1))
    chol_irls = np.linalg.cholesky(np.cov(beta_mc, rowvar=False, ddof=1))

    be_irls_sq = np.sum(np.square(np.einsum("qp,qrc->prc", chol_irls, phi_full)), axis=0)
    fe_irls = np.broadcast_to(np.sqrt(sigma_pix**2 + be_irls_sq)[None, :, :], (32, ny, nx))
    chol_batch = np.broadcast_to(chol_irls[None], (32, phi_full.shape[0], phi_full.shape[0]))
    got_irls = float(
        np.median(
            compute_coherent_flux_err(
                w_wing,
                flux_err=fe_irls,
                flux=p_sub_mc[:32],
                bkg_cov=BkgCovariance(chol=chol_batch, basis=phi_full),
                bg_mask=bg_mask,
                bkgsub=True,
                bkg_order=2,
            )
        )
    )
    got_disj_irls = float(
        np.median(
            compute_coherent_flux_err(
                w_wing,
                flux_err=fe_irls,
                flux=p_sub_mc[:32],
                bkg_cov=BkgCovariance(chol=chol_batch, basis=phi_full),
                bg_mask=None,
                bkgsub=True,
                bkg_order=2,
            )
        )
    )
    assert got_irls == pytest.approx(emp_std_irls, rel=0.025)
    assert got_disj_irls > 1.15 * emp_std_irls


def test_legacy_halo_tpf_tess_pipeline_aperture_disjoint_bkg_used_coherent_err() -> None:
    """Verify halo_tpf_tess.halo(aperture_mask='pipeline') preserves WLS smear & BKG_USED IRLS."""
    rng = np.random.default_rng(20261219)
    n_cad, ny, nx = 48, 9, 11
    t_arr = 2000.0 + np.arange(n_cad, dtype=np.float64) * (2.0 / 1440.0)

    # Pipeline aperture (bit 1 -> value 3) covers central 3x5 wing block; BKG_USED sits strictly
    # outside the pipeline aperture with graded pixel errors + an unflagged star residual so
    # exact Tukey-IRLS WLS oblique smear projection differs measurably from unweighted OLS!
    ap_arr = np.ones((ny, nx), dtype=np.int32)
    ap_arr[3:6, 3:8] = 3
    pq_2d = np.zeros((ny, nx), dtype=np.uint16)
    bg_mask = np.zeros((ny, nx), dtype=bool)
    bg_mask[:2, :] = True
    bg_mask[7:, :] = True
    pq_2d[bg_mask] |= np.uint16(PixelQuality.BKG_USED)

    y_norm = np.linspace(-1.0, 1.0, ny)
    x_norm = np.linspace(-1.0, 1.0, nx)
    yy, xx = np.meshgrid(y_norm, x_norm, indexing="ij")
    terms = [(i, j) for i in range(3) for j in range(3) if i + j <= 2]
    phi_basis = np.stack(
        [
            np.polynomial.chebyshev.chebval(xx, [0] * i + [1])
            * np.polynomial.chebyshev.chebval(yy, [0] * j + [1])
            for i, j in terms
        ],
        axis=0,
    ).astype(np.float32)

    mod = 1.0 + 0.002 * np.sin(2.0 * np.pi * np.arange(n_cad) / 11.0)
    flux_cube = np.zeros((n_cad, ny, nx), dtype=np.float32)
    flux_cube[:, 3:6, 3:8] = (1800.0 * mod[:, None, None] + rng.normal(0.0, 3.5, (n_cad, 3, 5))).astype(
        np.float32
    )
    # Graded background residuals + bright outlier pixels inside disjoint BKG_USED rows
    flux_cube[:, :2, :] = rng.normal(0.0, 2.0, (n_cad, 2, nx)).astype(np.float32)
    flux_cube[:, 7:, :] = rng.normal(0.0, 14.0, (n_cad, 2, nx)).astype(np.float32)
    flux_cube[:, 0, 3:6] += 95.0  # Tukey-downweighted contaminant inside disjoint BKG_USED

    smear_1d = np.zeros((n_cad, nx), dtype=np.float32)
    smear_1d[:, 4:7] = np.array([18.0, 32.0, 14.0], dtype=np.float32)[None, :]
    chol_3d = np.broadcast_to((0.8 * np.eye(6, dtype=np.float64))[None, :, :], (n_cad, 6, 6)).copy()
    packed_chol = pack_bkg_chol(chol_3d)
    be_sq = np.sum(np.square(np.einsum("tqp,qrc->tprc", chol_3d, phi_basis)), axis=1)
    indep_sigma = np.full((ny, nx), 4.0, dtype=np.float64)
    indep_sigma[7:, :] = 18.0
    fe_cube = np.sqrt(indep_sigma[None, :, :] ** 2 + smear_1d[:, None, :] ** 2 + be_sq).astype(np.float32)

    p_hdr = fits.Header()
    p_hdr["TELESCOP"] = "TESS"
    p_hdr["INSTRUME"] = "TESS Photometer"
    p_hdr["OBJECT"] = "TIC 999999"
    p_hdr["TICID"] = 999999
    p_hdr["SECTOR"] = 54
    p_hdr["CAMERA"] = 1
    p_hdr["CCD"] = 2
    p_hdr["RA_OBJ"] = 120.0
    p_hdr["DEC_OBJ"] = -30.0
    p0 = fits.PrimaryHDU(header=p_hdr)

    cols = [
        fits.Column(name="TIME", format="D", unit="BJD - 2457000, days", array=t_arr),
        fits.Column(name="CADENCENO", format="J", array=np.arange(1, n_cad + 1, dtype=np.int32)),
        fits.Column(
            name="FLUX",
            format=f"{ny * nx}E",
            dim=f"({nx},{ny})",
            unit="e-/s",
            array=flux_cube.reshape(n_cad, -1),
        ),
        fits.Column(
            name="FLUX_ERR",
            format=f"{ny * nx}E",
            dim=f"({nx},{ny})",
            unit="e-/s",
            array=fe_cube.reshape(n_cad, -1),
        ),
        fits.Column(
            name="FLUX_BKG",
            format=f"{ny * nx}E",
            dim=f"({nx},{ny})",
            unit="e-/s",
            array=np.full((n_cad, ny * nx), 120.0, dtype=np.float32),
        ),
        fits.Column(name="SMEAR_ERR", format=f"{nx}E", unit="e-/s", array=smear_1d),
        fits.Column(name="BKG_CHOL", format=f"{packed_chol.shape[1]}E", unit="e-/s", array=packed_chol),
        fits.Column(name="QUALITY", format="J", array=np.zeros(n_cad, dtype=np.int32)),
        fits.Column(name="POS_CORR1", format="E", array=np.zeros(n_cad, dtype=np.float32)),
        fits.Column(name="POS_CORR2", format="E", array=np.zeros(n_cad, dtype=np.float32)),
    ]
    h1 = fits.BinTableHDU.from_columns(cols, name="PIXELS")
    h1.header["HALOCVER"] = HALOCVER
    h1.header["BKGSUB"] = True
    h1.header["BKGORDER"] = 2
    h1.header["TIMEDEL"] = 2.0 / 1440.0
    h1.header["TUNIT5"] = "e-/s"
    h2 = fits.ImageHDU(data=ap_arr, name="APERTURE")
    h3 = fits.ImageHDU(data=pq_2d, name="PIXEL_QUALITY")
    h4 = fits.ImageHDU(data=phi_basis, name="BKG_BASIS")

    def _make_hdul() -> fits.HDUList:
        return fits.HDUList([p0.copy(), h1.copy(), h2.copy(), h3.copy(), h4.copy()])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        tpf_leg = halo_tpf_tess(_make_hdul())
        _, lc_leg = tpf_leg.halo(
            aperture_mask="pipeline", objective="l2v", maxiter=250, verbose=False
        )

    tpf_mod = lk.TessTargetPixelFile(_make_hdul())
    lc_mod = extract_halo_lightcurve(
        tpf_mod,
        aperture_mask="pipeline",
        objective="l2v",
        exclude_zero_mean_sky=False,
        min_snr=0.0,
        maxiter=250,
    )
    leg_err = np.asarray(lc_leg.flux_err.value, dtype=np.float64)
    mod_err = np.asarray(lc_mod.flux_err.value, dtype=np.float64)
    np.testing.assert_allclose(leg_err, mod_err, rtol=2e-4)

    # Also verify directly against compute_coherent_flux_err at lc_leg's exact WEIGHTMAP
    # AND confirm that NaN-masking out-of-aperture BKG_USED pixels would visibly corrupt flux_err!
    w_leg = np.asarray(lc_leg.meta["WEIGHTMAP"], dtype=np.float64)
    rows_w, cols_w = np.where(w_leg > 0.0)
    med_raw = float(np.median(flux_cube[:, rows_w, cols_w].astype(np.float64) @ w_leg[rows_w, cols_w]))
    exact_err = compute_coherent_flux_err(
        w_leg,
        flux_err=fe_cube.astype(np.float64),
        flux=flux_cube.astype(np.float64),
        smear_err=smear_1d.astype(np.float64),
        bkg_cov=BkgCovariance(chol=chol_3d, basis=phi_basis.astype(np.float64)),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=2,
        norm_factor=med_raw,
    )
    np.testing.assert_allclose(leg_err, exact_err, rtol=1e-8)

    nan_masked_flux = flux_cube.astype(np.float64).copy()
    nan_masked_flux[:, ap_arr != 3] = np.nan
    corrupted_err = compute_coherent_flux_err(
        w_leg,
        flux_err=fe_cube.astype(np.float64),
        flux=nan_masked_flux,
        smear_err=smear_1d.astype(np.float64),
        bkg_cov=BkgCovariance(chol=chol_3d, basis=phi_basis.astype(np.float64)),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=2,
        norm_factor=med_raw,
    )
    assert np.max(np.abs(leg_err - corrupted_err) / exact_err) > 0.02


def test_asymmetric_kink_zoom_direct_logit_lift_f32_ulp_irls_and_wide_glitch() -> None:
    """Verify max_zoom=52 asymmetric kink, direct logit lift, f32-ULP IRLS floor, and wide-glitch guard."""
    with jax.enable_x64(True):
        # 1. Asymmetric sharp Charbonnier kink (eps=1e-12, 8:1 slope asymmetry) at alpha* = 1e-9
        alpha_star = 1e-9
        eps_kink = 1e-12

        def _kink_fn(xi: jax.Array) -> jax.Array:
            d = xi[0] - alpha_star
            return 3.5 * d + 4.5 * jnp.sqrt(d * d + eps_kink * eps_kink)

        vg_kink = jax.value_and_grad(_kink_fn)
        xi0_k = jnp.array([0.0], dtype=jnp.float64)
        v0_k, g0_k = vg_kink(xi0_k)
        p_k = jnp.array([1.0], dtype=jnp.float64)
        xi_k, v_k, ok_k, cap_k = _strong_wolfe_line_search(
            vg_kink,
            xi0_k,
            v0_k,
            p_k,
            jnp.dot(g0_k, p_k),
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(1.5, dtype=jnp.float64),
            c2=0.9,
        )
        assert bool(ok_k) is True and bool(cap_k) is False
        assert float(v_k) < float(v0_k)
        np.testing.assert_allclose(float(xi_k[0]), alpha_star, rtol=1e-2)

        # 2. Direct logit-space lift leaves underflowed non-violating logits (-2500.0) in exact gauge
        u_dead = jnp.array([2.0, 0.5, -50.0, -1500.0, -2500.0], dtype=jnp.float64)
        u_dead = u_dead - jnp.mean(u_dead)
        w_dead = logits_to_weights(u_dead)
        viol_mask = jnp.array([False, False, True, False, False])

        def quad_fn(w):
            return 0.5 * jnp.sum(jnp.array([10.0, 4.0, 0.1, 5.0, 8.0]) * jnp.square(w))

        v_d, gw_d = jax.value_and_grad(quad_fn)(w_dead)
        u_lifted, w_lifted, v_lifted, ok_lift = _lift_suppressed_logits(
            quad_fn, u_dead, w_dead, v_d, gw_d, viol_mask
        )
        assert bool(ok_lift) is True and float(v_lifted) < float(v_d)
        np.testing.assert_allclose(
            np.asarray(logits_to_weights(u_lifted)), np.asarray(w_lifted), atol=1e-14
        )
        du_nonviol = np.asarray((u_lifted - u_dead)[~viol_mask])
        assert float(np.max(du_nonviol) - np.min(du_nonviol)) < 1e-12

    # 3. float32-quantized FLUX_ERR / BKG_CHOL with SMEAR_ERR=None on low-noise (0.5 e-/s) BKG_USED pixels
    rng = np.random.default_rng(770202)
    n_cad, ny, nx = 40, 8, 9
    bg_mask = np.ones((ny, nx), dtype=bool)
    bg_mask[2:6, 2:7] = False
    y_norm = np.linspace(-1.0, 1.0, ny)
    x_norm = np.linspace(-1.0, 1.0, nx)
    yy, xx = np.meshgrid(y_norm, x_norm, indexing="ij")
    terms = [(i, j) for i in range(3) for j in range(3) if i + j <= 2]
    phi_full = np.stack(
        [np.polynomial.chebyshev.chebval(xx, [0.0] * i + [1.0])
         * np.polynomial.chebyshev.chebval(yy, [0.0] * j + [1.0])
         for (i, j) in terms],
        axis=0,
    ).astype(np.float64)
    phi_bg = phi_full[:, bg_mask].T  # (n_bg, 6)
    sigma_pix_true = np.full((n_cad, ny, nx), 2.5, dtype=np.float64)
    # 4 low-noise (0.1 e-/s) BKG_USED corner pixels where FITS float32 quantization of
    # FLUX_ERR and BKG_CHOL causes fe_f32^2 - bkg_var_from_f32_chol <= 0!
    sigma_pix_true[:, 0, :4] = 0.1
    gram_true = np.einsum("pi,tp,pj->tij", phi_bg, 1.0 / np.square(sigma_pix_true[:, bg_mask]), phi_bg)
    cov_c = np.linalg.inv(gram_true) * np.square(rng.uniform(2200.0, 2800.0, size=(n_cad, 1, 1)))
    chol_f64 = np.linalg.cholesky(cov_c)
    bkg_var_f64 = np.sum(np.square(np.einsum("tba,byx->tayx", chol_f64, phi_full)), axis=1)
    fe_f32 = np.sqrt(np.square(sigma_pix_true) + bkg_var_f64).astype(np.float32)
    chol_f32 = chol_f64.astype(np.float32)
    phi_f32 = phi_full.astype(np.float32)
    l_phi_read = np.einsum("tba,byx->tayx", chol_f32.astype(np.float64), phi_f32.astype(np.float64))
    bkg_var_true = np.sum(np.square(l_phi_read), axis=1)
    fe_bg_f64 = fe_f32[:, bg_mask].astype(np.float64)
    bkg_bg_sq = bkg_var_true[:, bg_mask]
    assert bool(np.any(np.square(fe_bg_f64) - bkg_bg_sq <= 0.0)) is True

    flux_bg = rng.normal(0.0, sigma_pix_true[:, bg_mask]).astype(np.float32).astype(np.float64)
    w_rho2, _, w_psi, _ = _compute_bg_irls_weights(
        fe_bg_f64,
        bkg_bg_sq,
        np.zeros_like(fe_bg_f64),
        np.zeros(n_cad, dtype=bool),
        flux_bg=flux_bg,
    )
    assert float(np.max(np.abs(w_rho2))) < 1e4  # ULP floor blocks 1e12 weight spike!
    assert float(np.max(w_psi)) < 1e4

    w_2d = np.zeros((ny, nx), dtype=np.float64)
    w_2d[1:7, 1:8] = 1.0
    w_2d /= np.sum(w_2d)  # overlaps BKG_USED ring with SMEAR_ERR=None
    flux_full = rng.normal(1000.0, sigma_pix_true)
    flux_full[:, bg_mask] = flux_bg
    err_f32 = compute_coherent_flux_err(
        w_2d,
        flux_err=fe_f32,
        flux=flux_full.astype(np.float32),
        smear_err=None,
        bkg_cov=BkgCovariance(chol=chol_f32, basis=phi_f32),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=2,
        norm_factor=1.0,
    )
    fe_f64_exact = np.sqrt(np.square(sigma_pix_true) + bkg_var_true)
    err_f64 = compute_coherent_flux_err(
        w_2d,
        flux_err=fe_f64_exact,
        flux=flux_full,
        smear_err=None,
        bkg_cov=BkgCovariance(chol=chol_f32.astype(np.float64), basis=phi_f32.astype(np.float64)),
        bg_mask=bg_mask,
        bkgsub=True,
        bkg_order=2,
        norm_factor=1.0,
    )
    np.testing.assert_allclose(err_f32, err_f64, rtol=2e-2)

    # 4. Combined stamp-wide negative glitch frame + > 10% disjoint noisy-pixel glitches
    cube_wide = rng.normal(0.0, 2.0, size=(500, 12, 11)).astype(np.float32)
    # Clean PSF-wing block in rows 2..8, cols 2..8 (49 wing pixels at 800 e-/s)
    cube_wide[:, 2:9, 2:9] += 800.0
    # 15 outer pixels (still > 0 mean so not sky-excluded: +60 e-/s) each carry 4 disjoint glitches (60/500 = 12% > 10%)
    noisy_coords = [(0, c) for c in range(11)] + [(11, c) for c in range(4)]
    for idx_p, (nr, nc) in enumerate(noisy_coords):
        cube_wide[:, nr, nc] += 60.0
        g_cads = [10 + 4 * idx_p + k for k in range(4)]
        cube_wide[g_cads, nr, nc] = -250.0
    # Single stamp-wide thruster/undershoot frame at cadence 350 dipping rows 0..10 below -100 e-/s (sparing row 11)
    cube_wide[350, :11, :] = -250.0

    m_wide = build_halo_masks(cube_wide, bkgsub=True, mission="TESS", dt_days=120.0 / 86400.0)
    # 100% of clean PSF-wing pixels in rows 2..8, cols 2..8 MUST survive!
    assert bool(np.all(m_wide.pixel_mask[2:9, 2:9])) is True
    # All 15 disjoint multi-glitch outer pixels MUST be spatially excluded!
    for nr, nc in noisy_coords:
        assert bool(m_wide.pixel_mask[nr, nc]) is False
    # Cadence 350 (stamp-wide glitch) is temporally masked, while all 499 clean cadences survive!
    assert bool(m_wide.cadence_mask[350]) is False
    assert int(np.sum(m_wide.cadence_mask)) == 499
