"""Regression tests for v2.0.2 perigee Earthshine glare masking and mega-stamp L-BFGS fixes."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from halophot._contract import PixelQuality
from halophot.halo_tools import jax_func, tv_tpf
from halophot.masking import TESS_SAT_RATE_E_PER_S, build_halo_masks
from halophot.objectives import compute_step_mask, normalized_flux, resolve_objective
from halophot.optimise import (
    OptimConfig,
    _compute_diag_scale,
    _LBFGSState,
    _simplex_logit_grad_and_kkt,
    optimise_halo,
)
from halophot.simplex import initial_logits, logits_to_weights

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_perigee_earthshine_glare_filtering_p80_sat_and_robust_minflux() -> None:
    """Verify 4% perigee Earthshine glare cadences and single-frame -250 glitches preserve wings."""
    rng = np.random.default_rng(54096)
    n_cad, ny, nx = 250, 25, 11
    r_grid, c_grid = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    rad2 = ((r_grid - 12.0) / 1.8) ** 2 + ((c_grid - 5.0) / 1.8) ** 2
    star_img = 1.6e5 / (1.0 + rad2) ** 1.6

    flux = star_img[None, :, :] + rng.normal(0.0, 12.0, size=(n_cad, ny, nx))
    flux_bkg = np.full((n_cad, ny, nx), 220.0, dtype=np.float64)

    # 4% of sector (10 / 250 cadences) has +85,000 e-/s scattered-light sky across every pixel
    glare_idx = np.arange(110, 120)
    flux_bkg[glare_idx, :, :] = 8.5e4

    # Single-frame -250 e-/s oversubtraction glitch across valid PSF-wing rows
    flux[42, 4:21, :] = -250.0
    # Persistent dead/negative pixel (> 1% of clean cadences below -100 e-/s) must still be masked
    flux[10:20, 6, 2] = -250.0

    pq = np.zeros((ny, nx), dtype=np.uint16)
    pq[:3, :] |= np.uint16(PixelQuality.BKG_USED)
    pq[22:, :] |= np.uint16(PixelQuality.BKG_USED)

    masks = build_halo_masks(
        flux,
        flux_bkg=flux_bkg,
        bkgsub=True,
        pixel_quality=pq,
        mission="TESS",
        minflux=-100.0,
    )
    assert not np.any(masks.cadence_mask[glare_idx])
    assert int(np.sum(masks.cadence_mask)) == n_cad - glare_idx.size
    assert int(np.sum(masks.pixel_mask)) > 100
    assert bool(masks.saturated_mask[12, 5]) is True
    assert bool(masks.pixel_mask[6, 2]) is False
    assert bool(masks.pixel_mask[6, 3]) is True

    # Short cubes (N < 100) preserve exact single-cadence min_img < minflux dead-pixel semantics
    flux_short = np.full((50, 6, 6), 400.0, dtype=np.float64)
    flux_short[7, 2, 3] = -150.0
    masks_short = build_halo_masks(flux_short, bkgsub=False, mission="TESS", minflux=-100.0)
    assert bool(masks_short.pixel_mask[2, 3]) is False
    assert int(np.sum(masks_short.pixel_mask)) == 35


def test_bkg_used_graceful_fallback_on_narrow_strapped_stamp() -> None:
    """Verify narrow strapped stamps relax BKG_USED with a UserWarning when no other pixels remain."""
    rng = np.random.default_rng(96027)
    n_cad, ny, nx = 120, 20, 11
    r_grid, c_grid = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    rad2 = ((r_grid - 10.0) / 1.7) ** 2 + ((c_grid - 5.0) / 1.7) ** 2
    flux = (1.4e5 / (1.0 + rad2) ** 1.7)[None, :, :] + rng.normal(0.0, 8.0, size=(n_cad, ny, nx))

    pq = np.zeros((ny, nx), dtype=np.uint16)
    pq[:, [0, 1, 9, 10]] |= np.uint16(PixelQuality.STRAP_COL)
    pq |= np.uint16(PixelQuality.BKG_USED)

    with pytest.warns(UserWarning, match="BKG_USED"):
        masks = build_halo_masks(flux, bkgsub=False, pixel_quality=pq, mission="TESS")

    assert int(np.sum(masks.pixel_mask)) > 40
    assert not np.any(masks.pixel_mask[:, [0, 1, 9, 10]])
    assert not np.any(masks.pixel_mask & masks.saturated_mask)
    assert float(TESS_SAT_RATE_E_PER_S) == 7.5e4

    # When all pixels are genuinely excluded by STRAP_COL | SAT_BLEED, ValueError still raises
    pq_all_bad = np.full((ny, nx), np.uint16(PixelQuality.STRAP_COL | PixelQuality.BKG_USED))
    with pytest.raises(ValueError, match="No valid halo pixels"):
        build_halo_masks(flux, bkgsub=False, pixel_quality=pq_all_bad, mission="TESS")


def test_aldebaran_m4821_megastamp_avoids_and_escapes_single_pixel_vertex() -> None:
    """Verify M = 4,821 Aldebaran-class mega-stamp converges to a multi-pixel wing halo (N_eff > 30)."""
    rng = np.random.default_rng(44001)
    n_cad = 2000
    dt = 2.0 / 1440.0
    t_ald = np.arange(n_cad, dtype=np.float64) * dt
    stellar = 1.0 + 4e-4 * np.sin(2.0 * np.pi * t_ald / 0.35)
    dx = 1.0e-2 * np.sin(2.0 * np.pi * t_ald / 0.041) + 5.0e-3 * ((-1.0) ** np.arange(n_cad))
    dy = 8.0e-3 * np.cos(2.0 * np.pi * t_ald / 0.063)

    # 1 bright noisy core-border pixel at 65,000 e-/s with 2,300 ppm jitter
    p_core = (
        6.5e4 * stellar * (1.0 + 0.18 * dx + rng.normal(0.0, 2.3e-3, size=n_cad))
    )[None, :]

    # 300 clean balanced PSF-wing pixels at 300..5,000 e-/s across all four quadrants
    n_wing = 300
    wing_flux = np.geomspace(300.0, 5000.0, n_wing)
    angles = np.linspace(0.0, 2.0 * np.pi, n_wing, endpoint=False)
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

    # 4,520 zero-mean sky-noise pixels with sigma = 15 e-/s
    p_sky = rng.normal(0.0, 15.0, size=(4520, n_cad))
    pix_ald = np.vstack([p_core, p_wings, p_sky])
    assert pix_ald.shape == (4821, 2000)
    pix_ald[:, 900:904] *= 1.09

    for obj in ("tv", "l2v"):
        fit = optimise_halo(pix_ald, t_ald, objective=obj, sigclip=True, maxiter=500)
        n_eff = float(1.0 / np.sum(np.square(fit.weights)))
        in_sm = compute_step_mask(t_ald[fit.inlier_mask], lag=1, dt_nom=dt)
        mdv_ppm = float(np.median(np.abs(np.diff(fit.norm_flux[fit.inlier_mask])[in_sm])) * 1e6)
        assert fit.converged is True
        assert n_eff > 30.0
        assert float(fit.weights[0]) < 0.01
        assert float(np.sum(fit.weights[1:301])) > 0.95
        assert int(np.sum(fit.weights[1:301] <= 1e-16)) == 0
        assert mdv_ppm < 350.0

    # Adversarial 1-pixel core vertex warm-start: KKT-guarded lifting escapes N_eff = 1.0
    w_vertex = np.full(4821, 1e-12 / 4820.0, dtype=np.float64)
    w_vertex[0] = 1.0 - 1e-12
    fit_escape = optimise_halo(
        pix_ald, t_ald, w_init=w_vertex, objective="tv", sigclip=True, maxiter=500
    )
    n_eff_escape = float(1.0 / np.sum(np.square(fit_escape.weights)))
    in_sm_esc = compute_step_mask(t_ald[fit_escape.inlier_mask], lag=1, dt_nom=dt)
    mdv_esc = float(
        np.median(np.abs(np.diff(fit_escape.norm_flux[fit_escape.inlier_mask])[in_sm_esc])) * 1e6
    )
    assert fit_escape.converged is True
    assert n_eff_escape > 30.0
    assert float(fit_escape.weights[0]) < 0.01
    assert mdv_esc < 350.0
    assert jax.config.jax_enable_x64 is False


def test_conv0_atol_parity_grad_verification_and_lbfgs_readability() -> None:
    """Verify step-0 atol parity, jax.grad/FD simplex parity, and < 45-line helper structure."""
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

    # Sub-ppm scale invariance preserved under default atol = 1e-12
    p0 = 1000.0 * (1.0 + 1e-6 * np.sin(2.0 * np.pi * t / 0.05))
    p1 = 1000.0 * (1.0 - 1e-6 * np.sin(2.0 * np.pi * t / 0.05))
    fit_sub = optimise_halo(np.vstack([p0, p1]), t, w_init=np.array([0.7, 0.3]), objective="l2v")
    assert fit_sub.converged is True
    assert fit_sub.n_steps > 0

    # Verify _simplex_logit_grad_and_kkt against jax.grad and central finite differences
    rng = np.random.default_rng(1729)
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
        g_chain, _ = _simplex_logit_grad_and_kkt(
            w_curr,
            gw,
            sc_j,
            p_bar=jnp.mean(pix_j, axis=1),
            p_rms=jnp.sqrt(jnp.mean(jnp.square(pix_j), axis=1)),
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
        assert not np.allclose(np.asarray(w_curr * (gw - jnp.dot(w_curr, gw))), g_ad, rtol=1e-2)
        assert not np.allclose(np.asarray(sc_j * w_curr * gw), g_ad, rtol=1e-2)

    # Confirm _LBFGSState NamedTuple fields and < 45-line helper body decomposition
    assert "xi" in _LBFGSState._fields and "n_lifts" in _LBFGSState._fields
    tree = ast.parse((REPO_ROOT / "src" / "halophot" / "optimise.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_suppressed_kkt_violations",
            "_lift_suppressed_logits",
            "_armijo_backtrack",
            "_propose_search_step",
            "_backtrack_with_sd_fallback",
            "_maybe_lift_stalled_coords",
            "_accept_candidate_step",
            "_update_secant_ring_buffer",
            "_evaluate_simplex_convergence",
            "_anchor_cold_kkt_scale",
            "_init_simplex_lbfgs_state",
            "_body",
        }:
            body_lines = (node.end_lineno or node.lineno) - node.body[0].lineno + 1
            assert body_lines < 45, f"{node.name} body has {body_lines} lines"


def test_diag_scale_uses_w0_and_legacy_halo_tools_preconditioning() -> None:
    """Verify _compute_diag_scale honours w0 and legacy halo_tools applies preconditioning."""
    rng = np.random.default_rng(20202)
    n_cad = 140
    tt = np.arange(n_cad, dtype=np.float64) * 0.02
    dx = 0.025 * np.sin(2.0 * np.pi * tt / 0.31)
    star_a = 1600.0 * (1.0 + dx) + rng.normal(0.0, 1.5, size=n_cad)
    star_b = 800.0 * (1.0 - dx) + rng.normal(0.0, 1.5, size=n_cad)
    # Negative oversubtracted sky rows make uniform mean(pvec) < 0.0!
    neg_sky = np.full((12, n_cad), -250.0, dtype=np.float64) + rng.normal(
        0.0, 5.0, size=(12, n_cad)
    )
    pvec = np.vstack([star_a, star_b, neg_sky])
    assert float(np.mean(pvec)) < 0.0
    sm = np.ones(n_cad - 1, dtype=bool)

    w_pos = np.array([0.5, 0.5] + [0.0] * 12, dtype=np.float64)
    d_with_w0 = _compute_diag_scale(w_pos, pvec, sm, lag=1)
    d_unif = _compute_diag_scale(None, pvec, sm, lag=1)
    assert np.all(np.isfinite(d_with_w0))
    assert np.all((d_with_w0 >= 0.1) & (d_with_w0 <= 10.0))
    assert not np.allclose(d_with_w0, d_unif)

    w_leg, lc_leg, _ = tv_tpf(pvec, maxiter=200, objective="l2v", verbose=False)
    w_leg_np = np.asarray(w_leg, dtype=np.float64)
    assert np.all(np.isfinite(w_leg_np))
    assert np.all(np.isfinite(lc_leg))
    assert float(w_leg_np[0] + w_leg_np[1]) > 0.95

    u0_jf = initial_logits(np.mean(pvec, axis=1))
    res_jf = jax_func(pvec, u0_jf, objective="l2v", maxiter=200, lag=1)
    assert res_jf.solution["converged"] is True
    assert res_jf.solution["loss_final"] < 0.4 * res_jf.solution["loss_init"]
    w_jf = np.asarray(logits_to_weights(res_jf.params), dtype=np.float64)
    np.testing.assert_allclose(w_jf[:2], [1.0 / 3.0, 2.0 / 3.0], atol=0.05)
