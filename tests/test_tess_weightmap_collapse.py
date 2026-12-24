"""Regression tests for TESS bright-star bleed-strip masking and trust-capped simplex L-BFGS."""

from __future__ import annotations

import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from _no_halo_floor import build_halo_masks, extract_halo_lightcurve
from halophot._contract import PixelQuality
from halophot.halo_tools import jax_func
from halophot.lbfgs import (
    _lbfgs_two_loop_direction,
    _run_simplex_lbfgs_loop,
    _simplex_logit_grad_and_kkt,
)
from halophot.lightcurve import plot_diagnostics
from halophot.masking import LEGACY_EXCLUDE_QUALITY, TESS_SAT_RATE_E_PER_S
from halophot.objectives import compute_step_mask, normalized_flux, resolve_objective
from halophot.optimise import _compute_diag_scale, _estimate_initial_scale, optimise_halo
from halophot.simplex import logits_to_weights, weights_to_logits

REPO_ROOT = Path(__file__).resolve().parents[1]


def _dense_lbfgs_direction(
    g: np.ndarray,
    pairs: list[tuple[np.ndarray, np.ndarray]],
    memory_size: int = 20,
) -> np.ndarray:
    """Reference dense BFGS inverse-Hessian product ``-H_k g`` over the most recent pairs."""
    recent = pairs[-memory_size:]
    if not recent:
        return -g.copy()
    n_dim = g.shape[0]
    s_last, y_last = recent[-1]
    gamma = float(np.dot(s_last, y_last) / max(float(np.dot(y_last, y_last)), 1e-30))
    h_mat = gamma * np.eye(n_dim, dtype=np.float64)
    eye = np.eye(n_dim, dtype=np.float64)
    for s_vec, y_vec in recent:
        rho = 1.0 / float(np.dot(s_vec, y_vec))
        proj = eye - rho * np.outer(s_vec, y_vec)
        h_mat = proj @ h_mat @ proj.T + rho * np.outer(s_vec, s_vec)
    return -(h_mat @ g)


def test_softmax_chain_rule_kkt_gap_two_loop_lbfgs_and_logit_floor() -> None:
    """Verify exact softmax chain rule, KKT gap, two-loop L-BFGS, trust cap, and 1e-300 floor."""
    assert jax.config.jax_enable_x64 is False

    # float32 safety check for weights_to_logits(floor=1e-300) when global x64 is disabled
    w_f32 = jnp.array([1.0, 0.0, 1e-30], dtype=jnp.float32)
    u_f32 = weights_to_logits(w_f32)
    assert u_f32.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(u_f32)))

    with jax.enable_x64(True):
        rng = np.random.default_rng(20261213)

        # 1. Exact softmax chain-rule gradient g_xi against jax.grad (rtol=1e-13) and central FD
        m_pix, n_cad = 13, 37
        u_start = jnp.asarray(rng.normal(0.35, 1.8, size=m_pix), dtype=jnp.float64)
        d_scale = jnp.asarray(rng.uniform(0.17, 6.4, size=m_pix), dtype=jnp.float64)
        xi_test = jnp.asarray(rng.normal(-0.42, 0.91, size=m_pix), dtype=jnp.float64)
        pixels = jnp.asarray(
            rng.lognormal(mean=7.0, sigma=1.4, size=(m_pix, n_cad))
            * (1.0 + 0.05 * rng.normal(size=(m_pix, n_cad))),
            dtype=jnp.float64,
        )
        t_arr = jnp.asarray(np.cumsum(rng.uniform(0.018, 0.022, size=n_cad)), dtype=jnp.float64)
        dt_nom = jnp.asarray(float(np.median(np.diff(np.asarray(t_arr)))), dtype=jnp.float64)
        step_mask = jnp.asarray(compute_step_mask(np.asarray(t_arr), lag=1, dt_nom=float(dt_nom)))

        def _nonhomog_custom(flux, *, weights, step_mask):
            return jnp.mean(jnp.where(step_mask, jnp.diff(flux) ** 2, 0.0)) + 0.13 * jnp.sum(
                weights**3
            )

        for obj_spec in ("tv", "tv_o2", "tv_exp", "l2v", "l3v", "owl", _nonhomog_custom):
            _, obj_fn = resolve_objective(obj_spec)

            def _eval_w(w: jax.Array, _fn=obj_fn) -> jax.Array:
                flux = normalized_flux(w, pixels)
                return _fn(
                    flux=flux,
                    step_mask=step_mask,
                    weights=w,
                    pixels=pixels,
                    times=t_arr,
                    dt_nom=dt_nom,
                    lag=1,
                    eps=jnp.asarray(1e-4, dtype=jnp.float64),
                    tau=2.5,
                    gap_tol=0.25,
                )

            w_val = logits_to_weights(u_start + d_scale * xi_test)
            _, gw_val = jax.value_and_grad(_eval_w)(w_val)
            g_chain, kkt_gap = _simplex_logit_grad_and_kkt(w_val, gw_val, d_scale)
            g_ad = jax.grad(lambda xi: _eval_w(logits_to_weights(u_start + d_scale * xi)))(xi_test)

            assert float(kkt_gap) >= 0.0
            np.testing.assert_allclose(
                np.asarray(g_chain), np.asarray(g_ad), rtol=1e-13, atol=1e-14
            )

            # Confirm dropping Jacobian factors d_scale, w, or -<w, g_w> makes the check fail
            assert not np.allclose(
                np.asarray(w_val * (gw_val - jnp.dot(w_val, gw_val))),
                np.asarray(g_ad),
                rtol=1e-2,
            )
            assert not np.allclose(
                np.asarray(d_scale * (gw_val - jnp.dot(w_val, gw_val))),
                np.asarray(g_ad),
                rtol=1e-2,
            )
            if not isinstance(obj_spec, str):
                assert not np.allclose(
                    np.asarray(d_scale * w_val * gw_val),
                    np.asarray(g_ad),
                    rtol=1e-2,
                )

        # Central finite-difference check on the non-homogeneous custom objective
        h = 1e-6
        g_fd = np.array(
            [
                float(
                    _eval_w(logits_to_weights(u_start + d_scale * xi_test.at[i].add(h)))
                    - _eval_w(logits_to_weights(u_start + d_scale * xi_test.at[i].add(-h)))
                )
                / (2.0 * h)
                for i in range(m_pix)
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(np.asarray(g_chain), g_fd, rtol=1e-7, atol=1e-8)

        # 2. Verify two-loop L-BFGS matches explicit dense BFGS across 0..27 pushes (wrap-around)
        m_mem, n_dim = 20, 11
        s_buf = np.zeros((m_mem, n_dim), dtype=np.float64)
        y_buf = np.zeros((m_mem, n_dim), dtype=np.float64)
        rho_buf = np.zeros(m_mem, dtype=np.float64)
        head = 0
        count = 0
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        a_mat = rng.normal(size=(n_dim, n_dim))
        b_pd = a_mat.T @ a_mat + 0.5 * np.eye(n_dim)

        jit_two_loop = jax.jit(_lbfgs_two_loop_direction)
        for step_idx in range(28):
            g_vec = rng.normal(0.2, 1.3, size=n_dim)
            p_two = np.asarray(
                jit_two_loop(
                    jnp.asarray(g_vec),
                    jnp.asarray(s_buf),
                    jnp.asarray(y_buf),
                    jnp.asarray(rho_buf),
                    jnp.int32(head),
                    jnp.int32(count),
                )
            )
            p_dense = _dense_lbfgs_direction(g_vec, pairs, memory_size=m_mem)
            np.testing.assert_allclose(p_two, p_dense, rtol=1e-13, atol=1e-13)

            s_vec = rng.normal(size=n_dim)
            y_vec = (b_pd + 0.1 * (step_idx + 1) * np.eye(n_dim)) @ s_vec
            pairs.append((s_vec, y_vec))
            s_buf[head] = s_vec
            y_buf[head] = y_vec
            rho_buf[head] = 1.0 / float(np.dot(s_vec, y_vec))
            head = (head + 1) % m_mem
            count = min(count + 1, m_mem)

        # 3. Suboptimal simplex vertex: logit gradient vanishes identically while gap_KKT > 0
        u_vertex = jnp.array([800.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
        w_vertex = logits_to_weights(u_vertex)
        c_cost = jnp.array([6.0, 1.0, 2.0, 3.0], dtype=jnp.float64)
        _, gw_vertex = jax.value_and_grad(lambda w: 0.5 * jnp.sum(c_cost * w**2))(w_vertex)
        g_xi_vertex, kkt_vertex = _simplex_logit_grad_and_kkt(
            w_vertex, gw_vertex, jnp.ones(4, dtype=jnp.float64)
        )
        assert float(jnp.max(jnp.abs(g_xi_vertex))) == 0.0
        assert float(kkt_vertex) == 6.0

        # Confirm dropping the trust cap (du_max=1e4) collapses to a single-pixel vertex when
        # a single bright pixel improves on uniform 1/M (satisfying Armijo at jump size 1e4)
        # even though the true global simplex minimum spreads weight across multiple pixels:
        c_steep = jnp.concatenate(
            [
                jnp.array([0.20, 0.25, 0.30, 0.35], dtype=jnp.float64),
                jnp.full(16, 10.0, dtype=jnp.float64),
            ]
        )

        def _steep_quad(w: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum(c_steep * jnp.square(w))

        def _run_steep(dm: float, ml: int):
            return _run_simplex_lbfgs_loop(
                _steep_quad,
                jnp.zeros(20, dtype=jnp.float64),
                jnp.ones(20, dtype=jnp.float64),
                max_steps=80,
                rtol=1e-9,
                atol=1e-12,
                du_max=dm,
                max_lifts=ml,
            )

        jit_steep_nolift = jax.jit(lambda dm: _run_steep(dm, 0))
        jit_steep = jax.jit(lambda dm: _run_steep(dm, 6))
        _, w_uncapped, _, v_uncapped, _, _ = jit_steep_nolift(1e4)
        n_eff_uncapped = float(1.0 / jnp.sum(jnp.square(w_uncapped)))
        _, gw_uncapped = jax.value_and_grad(_steep_quad)(w_uncapped)
        g_xi_uncapped, kkt_uncapped = _simplex_logit_grad_and_kkt(
            w_uncapped, gw_uncapped, jnp.ones(20, dtype=jnp.float64)
        )
        assert n_eff_uncapped < 1.01
        assert float(jnp.max(jnp.abs(g_xi_uncapped))) < 1e-20
        assert float(kkt_uncapped) > 0.15  # Exact KKT gap exposes suboptimal vertex!

        _, w_capped, _, v_capped, conv_capped, _ = jit_steep(1.5)
        w_exact = (1.0 / c_steep) / jnp.sum(1.0 / c_steep)
        _, gw_capped = jax.value_and_grad(_steep_quad)(w_capped)
        _, kkt_capped = _simplex_logit_grad_and_kkt(
            w_capped, gw_capped, jnp.ones(20, dtype=jnp.float64)
        )
        assert bool(conv_capped) is True
        assert float(v_capped) < 0.65 * float(v_uncapped)
        assert float(kkt_capped) < 1e-8 * float(kkt_uncapped)
        assert float(1.0 / jnp.sum(jnp.square(w_capped))) > 3.5
        np.testing.assert_allclose(np.asarray(w_capped), np.asarray(w_exact), rtol=1e-7, atol=1e-8)

        # 4. float64 weights_to_logits preserves weights down to 1e-250..1e-300 (no 1e-15 clamp)
        w_deep = jnp.array([1.0 - 1e-100, 1e-100, 1e-250], dtype=jnp.float64)
        u_deep = weights_to_logits(w_deep)
        w_rec = logits_to_weights(u_deep)
        np.testing.assert_allclose(float(w_rec[1]), 1e-100, rtol=1e-12)
        np.testing.assert_allclose(float(w_rec[2]), 1e-250, rtol=1e-12)

    assert jax.config.jax_enable_x64 is False


# This test fixes the pixel set the solver is exercised on: the pre-eligibility defaults.
OLD_ELIGIBILITY = dict(exclude_quality=LEGACY_EXCLUDE_QUALITY, minflux=-100.0)


def test_tess_bleed_strip_saturation_masking_and_sigclip_halo_no_collapse() -> None:
    """Verify narrow TESS bleed-strip saturation masking with SAT_BLEED and multi-row halo recovery."""
    rng = np.random.default_rng(96006)
    ny, nx, n_cad = 120, 11, 600
    dt_days = 2.0 / 1440.0
    t_sim = np.arange(n_cad, dtype=np.float64) * dt_days

    stellar = 1.0 + 0.0018 * np.sin(2.0 * np.pi * t_sim / 0.18)
    dx = 0.07 * np.sin(2.0 * np.pi * t_sim / 0.033) + 0.04 * ((-1.0) ** np.arange(n_cad))
    dy = 0.05 * np.cos(2.0 * np.pi * t_sim / 0.049)

    r_grid, c_grid = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    dr = r_grid - 56.3
    dc = c_grid - 2.7
    rad2 = (dr / 2.3) ** 2 + (dc / 1.6) ** 2

    # Bright TESS PSF wings + vertical bleed column:
    # - Central core + inner bleed spine exceed 115,000 e-/s (flagged by ADC-ceiling SAT_BLEED).
    # - Core-edge horizontal PSF-wing neighbours sit in 55,000..95,000 e-/s (leaked if physical
    #   75,000 e-/s full-well check is suppressed by SAT_BLEED!).
    base_img = (
        55.0
        + 1.55e5 / (1.0 + rad2) ** 1.45
        + 2.10e5 * np.exp(-0.5 * (dc / 0.55) ** 2) * np.exp(-np.abs(dr) / 14.0)
    )
    sens_x = np.tanh(dc / 1.8)
    sens_y = np.tanh(dr / 6.5)

    flux_cube = (
        base_img[None, :, :]
        * stellar[:, None, None]
        * (
            1.0
            + 0.24 * sens_x[None, :, :] * dx[:, None, None]
            + 0.18 * sens_y[None, :, :] * dy[:, None, None]
        )
        + rng.normal(
            0.0,
            np.sqrt(np.maximum(base_img, 10.0) / 120.0)[None, :, :],
            size=(n_cad, ny, nx),
        )
    )
    # Inject two noisy defective pixels (< 75k e-/s) with independent random jitter so they are suppressed
    flux_cube[:, 48, 2] = 1.2e4 * (1.0 + rng.normal(0.0, 0.35, size=n_cad))
    flux_cube[:, 71, 8] = 1.1e4 * (1.0 + rng.normal(0.0, 0.35, size=n_cad))
    # Inject a 5-cadence scattered-light burst so sigclip=True triggers Pass 2
    flux_cube[260:265, :, :] *= 1.08

    p99 = np.percentile(flux_cube, 99.0, axis=0)
    adc_sat = p99 >= 1.15e5
    phys_sat = p99 >= TESS_SAT_RATE_E_PER_S
    leaked_band = (p99 >= TESS_SAT_RATE_E_PER_S) & (p99 < 1.15e5)
    core_edge_band = (p99 >= 5.5e4) & (p99 < 9.5e4)
    assert int(np.sum(adc_sat)) > 10
    assert int(np.sum(leaked_band)) >= 4
    assert int(np.sum(core_edge_band)) >= 6

    # Build mundey-style PIXEL_QUALITY: SAT_BLEED only above 115k, outer strip rows BKG_USED
    pq = np.zeros((ny, nx), dtype=np.uint16)
    pq[adc_sat] |= np.uint16(PixelQuality.SAT_BLEED)
    pq[:44, :] |= np.uint16(PixelQuality.BKG_USED)
    pq[72:, :] |= np.uint16(PixelQuality.BKG_USED)
    pq[:, 9] |= np.uint16(PixelQuality.STRAP_COL)

    masks = build_halo_masks(
        flux_cube,
        flux_err=np.sqrt(np.maximum(flux_cube, 1.0) / 120.0),
        pixel_quality=pq,
        bkgsub=False,
        thresh=-1.0,
        mission="TESS",
        bleed_dilation=(3, 3),
        **OLD_ELIGIBILITY,
    )

    expected_sat_dilated = ndimage.binary_dilation(
        phys_sat, structure=np.ones((3, 3), dtype=bool)
    )
    np.testing.assert_array_equal(masks.saturated_mask, expected_sat_dilated)
    assert not np.any(masks.pixel_mask & expected_sat_dilated)

    # Confirm explicit auto_sat_level=0.0 still allows users to disable automatic full-well masking
    masks_disabled = build_halo_masks(
        flux_cube,
        flux_err=np.sqrt(np.maximum(flux_cube, 1.0) / 120.0),
        pixel_quality=pq,
        bkgsub=False,
        thresh=-1.0,
        auto_sat_level=0.0,
        mission="TESS",
        bleed_dilation=(3, 3),
        **OLD_ELIGIBILITY,
    )
    assert not np.any(masks_disabled.saturated_mask)
    assert np.any(masks_disabled.pixel_mask & leaked_band)

    # Run 2-pass sigclip halo optimization on active pixels
    active_rows, active_cols = np.where(masks.pixel_mask)
    pix_active = flux_cube[:, active_rows, active_cols].T  # (M, N)
    assert 150 <= pix_active.shape[0] < 300

    fit = optimise_halo(pix_active, t_sim, objective="tv", sigclip=True, maxiter=500)
    assert jax.config.jax_enable_x64 is False
    # Stopped by itself, not on maxiter. Stagnation is not convergence: see converged.
    assert fit.exit_reason in ("kkt", "stagnation", "line_search")
    assert fit.converged is (fit.exit_reason == "kkt")
    assert int(np.sum(~fit.inlier_mask[260:265])) == 5

    # Multi-row 2D PSF-wing halo (zero collapse to single-pixel vertex!)
    n_eff = float(1.0 / np.sum(np.square(fit.weights)))
    assert n_eff > 15.0
    row_weights = np.bincount(active_rows, weights=fit.weights, minlength=ny)
    assert int(np.sum(row_weights > 0.01)) >= 4

    # Pass-2 u_init warm-start preserves ultra-small weights with zero 1e-15 clamp plateau
    n_at_1e15 = int(np.sum((fit.weights > 0.5e-15) & (fit.weights < 2.0e-15)))
    assert n_at_1e15 == 0

    # Direct Pass-2 u_init warm-start regression check: KKT-satisfied ultra-small Pass-1
    # weights (1e-40) must NOT be clamped up to 1e-15 when sigclip triggers Pass 2
    p_clean0 = np.full(n_cad, 1000.0, dtype=np.float64)
    p_clean1 = np.full(n_cad, 1000.0, dtype=np.float64)
    p_bad0 = 1000.0 * (1.0 + 0.40 * ((-1.0) ** np.arange(n_cad)))
    p_bad1 = 1000.0 * (1.0 + 0.50 * ((-1.0) ** np.arange(n_cad)))
    pix_4 = np.vstack([p_clean0, p_clean1, p_bad0, p_bad1])
    pix_4[:2, 260] += 200.0
    pix_4[2:, 260] += 200.0
    fit_4 = optimise_halo(
        pix_4,
        t_sim,
        w_init=np.array([0.5, 0.5, 1e-40, 1e-40], dtype=np.float64),
        objective="l2v",
        sigclip=True,
        maxiter=50,
    )
    assert int(np.sum(~fit_4.inlier_mask)) >= 1
    assert not bool(fit_4.inlier_mask[260])
    assert float(np.max(fit_4.weights[2:])) < 1e-35

    # Verify exact physical simplex KKT gap dropped by orders of magnitude on the inlier objective
    fit_pix = pix_active[:, fit.inlier_mask]
    fit_t = t_sim[fit.inlier_mask]
    sm_in = compute_step_mask(fit_t, lag=1, dt_nom=dt_days)
    w_unif = np.full(fit_pix.shape[0], 1.0 / fit_pix.shape[0], dtype=np.float64)
    f0 = (w_unif @ fit_pix) / np.mean(w_unif @ fit_pix)
    b_hat = _estimate_initial_scale(f0, sm_in, obj_name="tv", lag=1)
    eps_eff = max(1e-2 * b_hat, float(np.finfo(np.float64).tiny))
    _, tv_fn = resolve_objective("tv")

    # Verify brightness-invariant physical simplex KKT gap dropped by orders of magnitude:
    # (a) On the sigclip=True TV solution vs uniform starting weights
    with jax.enable_x64(True):
        pix_j = jnp.asarray(fit_pix, dtype=jnp.float64)
        p_bar_j = jnp.mean(pix_j, axis=1)
        p_rms_j = jnp.sqrt(jnp.mean(jnp.square(pix_j), axis=1))
        sm_j = jnp.asarray(sm_in, dtype=jnp.bool_)
        eps_j = jnp.asarray(eps_eff, dtype=jnp.float64)
        d_one = jnp.ones(fit_pix.shape[0], dtype=jnp.float64)

        def _eval_inlier(w: jax.Array) -> jax.Array:
            return tv_fn(flux=normalized_flux(w, pix_j), step_mask=sm_j, lag=1, eps=eps_j)

        _, gw0 = jax.value_and_grad(_eval_inlier)(jnp.asarray(w_unif, dtype=jnp.float64))
        _, kkt_init = _simplex_logit_grad_and_kkt(
            jnp.asarray(w_unif), gw0, d_one, p_bar=p_bar_j, p_rms=p_rms_j
        )

        _, gwf_sig = jax.value_and_grad(_eval_inlier)(jnp.asarray(fit.weights, dtype=jnp.float64))
        _, kkt_final_sig = _simplex_logit_grad_and_kkt(
            jnp.asarray(fit.weights), gwf_sig, d_one, p_bar=p_bar_j, p_rms=p_rms_j
        )

    assert float(kkt_final_sig) < 2e-3 * float(kkt_init)

    # (b) Smooth pseudoconvex l2v drops brightness-invariant simplex gap_KKT by >10^4x
    fit_l2_sig = optimise_halo(pix_active, t_sim, objective="l2v", sigclip=True, maxiter=1000)
    # Stopped by itself, not on maxiter. Stagnation is not convergence: see converged.
    assert fit_l2_sig.exit_reason in ("kkt", "stagnation", "line_search")
    assert fit_l2_sig.converged is (fit_l2_sig.exit_reason == "kkt")
    assert float(1.0 / np.sum(np.square(fit_l2_sig.weights))) > 15.0

    fit_pix_l2 = pix_active[:, fit_l2_sig.inlier_mask]
    fit_t_l2 = t_sim[fit_l2_sig.inlier_mask]
    _, l2_fn = resolve_objective("l2v")
    sm_l2 = compute_step_mask(fit_t_l2, lag=1, dt_nom=dt_days)
    with jax.enable_x64(True):
        pix_l2_j = jnp.asarray(fit_pix_l2, dtype=jnp.float64)
        pb_l2_j = jnp.mean(pix_l2_j, axis=1)
        pr_l2_j = jnp.sqrt(jnp.mean(jnp.square(pix_l2_j), axis=1))
        sm_l2_j = jnp.asarray(sm_l2, dtype=jnp.bool_)
        d_l2 = jnp.ones(fit_pix_l2.shape[0], dtype=jnp.float64)

        def _eval_l2(w: jax.Array) -> jax.Array:
            return l2_fn(flux=normalized_flux(w, pix_l2_j), step_mask=sm_l2_j, lag=1)

        _, gw0_l2 = jax.value_and_grad(_eval_l2)(jnp.asarray(w_unif, dtype=jnp.float64))
        _, kkt0_l2 = _simplex_logit_grad_and_kkt(
            jnp.asarray(w_unif), gw0_l2, d_l2, p_bar=pb_l2_j, p_rms=pr_l2_j
        )
        _, gwf_sig_l2 = jax.value_and_grad(_eval_l2)(
            jnp.asarray(fit_l2_sig.weights, dtype=jnp.float64)
        )
        _, kktf_sig_l2 = _simplex_logit_grad_and_kkt(
            jnp.asarray(fit_l2_sig.weights), gwf_sig_l2, d_l2, p_bar=pb_l2_j, p_rms=pr_l2_j
        )
    assert float(kktf_sig_l2) < 2e-4 * float(kkt0_l2)

    # Also confirm _compute_diag_scale remains well-conditioned and bounded in [0.1, 10.0]
    diag_sc = _compute_diag_scale(w_unif, fit_pix, sm_in, lag=1)
    assert np.all((diag_sc >= 0.1) & (diag_sc <= 10.0))


def test_full_strip_high_contrast_sub_ppm_unfreezing_and_diagnostics() -> None:
    """Verify M>=3500 high-contrast bleed strip, sub-ppm l2v/l3v, KKT unfreezing, and diagnostics."""
    rng = np.random.default_rng(20261214)

    # 1. Sub-ppm l2v (0.2 ppm) and 10-ppm l3v MUST NOT false-converge at step 0 via atol=1e-12
    n_sub = 240
    t_sub = np.arange(n_sub, dtype=np.float64) * (2.0 / 1440.0)
    for obj_name, amp in (("l2v", 2e-7), ("l3v", 1e-5)):
        p_quiet = 1000.0 * (1.0 + rng.normal(0.0, amp, size=n_sub))
        p_noisy = 1000.0 * (1.0 + rng.normal(0.0, 10.0 * amp, size=n_sub))
        fit_sub = optimise_halo(np.vstack([p_quiet, p_noisy]), t_sub, objective=obj_name, maxiter=200)
        assert fit_sub.n_steps > 0
        assert fit_sub.converged is True
        assert float(fit_sub.weights[0]) > 0.96
        assert fit_sub.loss_final < 0.1 * fit_sub.loss_init

    # 2. Selective KKT-violation unfreezing:
    # (a) Sparse w_init=[0, 1, 0, 0] wakes up KKT-violating clean pixel 0 while leaving
    #     KKT-satisfied bad pixels 2..3 at ~1e-300
    dx4 = 0.05 * ((-1.0) ** np.arange(n_sub))
    stellar4 = 1.0 + 0.002 * np.sin(2.0 * np.pi * t_sub / 0.12)
    pix_unfreeze = np.vstack(
        [
            1000.0 * stellar4 * (1.0 + dx4),
            1000.0 * stellar4 * (1.0 - dx4),
            1000.0 * stellar4 * (1.0 - 3.0 * dx4),
            1000.0 * stellar4 * (1.0 - 4.0 * dx4),
        ]
    )
    fit_sparse = optimise_halo(
        pix_unfreeze,
        t_sub,
        w_init=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        objective="l2v",
        maxiter=200,
    )
    assert fit_sparse.converged is True
    np.testing.assert_allclose(fit_sparse.weights[:2], [0.5, 0.5], atol=1e-3)
    assert float(np.max(fit_sparse.weights[2:])) < 1e-250

    # (b) sigclip=True Pass-2 cosmic-ray recovery: pixel 0 has a massive cosmic-ray spike on
    #     cadences 100..103 so Pass 1 suppresses w[0] << 1e-15, then sigclip clips 100..103 and
    #     Pass 2 selectively unfreezes pixel 0 back to ~0.5 while bad pixels 2..3 stay suppressed
    dx_tiny = 2e-3 * ((-1.0) ** np.arange(n_sub))
    pix_cr = np.vstack(
        [
            1000.0 * stellar4 * (1.0 + dx_tiny),
            1000.0 * stellar4 * (1.0 - dx_tiny),
            1000.0 * stellar4 * (1.0 - 0.35 * ((-1.0) ** np.arange(n_sub))),
            1000.0 * stellar4 * (1.0 - 0.40 * ((-1.0) ** np.arange(n_sub))),
        ]
    )
    pix_cr[0, 100:103] += 8000.0  # Massive cosmic ray on clean pixel 0
    pix_cr[1, 100:103] += 250.0  # Moderate burst on clean pixel 1 so raw_lc clips 100..103
    pix_cr[2:, 100:103] += 8000.0
    fit_cr_p1 = optimise_halo(
        pix_cr, t_sub, objective="l2v", sigclip=False, rtol=1e-13, maxiter=300
    )
    assert float(fit_cr_p1.weights[0]) < 1e-9  # < 1e-6 / M = 2.5e-7 suppression threshold
    fit_cr_p2 = optimise_halo(
        pix_cr, t_sub, objective="l2v", sigclip=True, rtol=1e-13, maxiter=300
    )
    assert fit_cr_p2.converged is True
    assert int(np.sum(~fit_cr_p2.inlier_mask[100:103])) == 3
    np.testing.assert_allclose(fit_cr_p2.weights[:2], [0.5, 0.5], atol=2e-3)
    assert float(np.max(fit_cr_p2.weights[2:])) < 1e-9

    # (c) Zero-gradient constant objective terminates immediately at step 0 (no max_steps spin)
    fit_const = optimise_halo(pix_unfreeze, t_sub, objective=lambda flux: jnp.asarray(1.0), maxiter=50)
    assert fit_const.converged is True
    assert fit_const.n_steps == 0

    # (d) Sharp eps=1e-12 legacy halo_tools.jax_func kink convergence (max_ls=54)
    res_leg = jax_func(pix_unfreeze[:3], np.zeros(3, dtype=np.float64), "tv", maxiter=200, lag=1)
    assert res_leg.solution["loss_final"] < 0.2 * res_leg.solution["loss_init"]

    # 3. Full-strip M >= 3,500 high-contrast narrow bleed strip (5..44,000 e-/s, P_max/F_bar0 > 500)
    ny_hc, nx_hc, n_hc = 320, 11, 300
    t_hc = np.arange(n_hc, dtype=np.float64) * (2.0 / 1440.0)
    stellar_hc = 1.0 + 0.0015 * np.sin(2.0 * np.pi * t_hc / 0.16)
    dx_hc = 0.06 * np.sin(2.0 * np.pi * t_hc / 0.031) + 0.04 * ((-1.0) ** np.arange(n_hc))
    dy_hc = 0.05 * np.cos(2.0 * np.pi * t_hc / 0.047)
    rg, cg = np.meshgrid(np.arange(ny_hc), np.arange(nx_hc), indexing="ij")
    dr_hc, dc_hc = rg - 157.4, cg - 4.3
    base_hc = 5.0 + 7.2e4 / (1.0 + (dr_hc / 0.9) ** 2 + (dc_hc / 0.8) ** 2) ** 1.7
    base_hc = np.minimum(base_hc, 7.2e4)
    sx_hc, sy_hc = np.tanh(dc_hc / 1.8), np.tanh(dr_hc / 8.0)
    pix_hc = (
        base_hc.ravel()[:, None]
        * stellar_hc[None, :]
        * (
            1.0
            + 0.22 * sx_hc.ravel()[:, None] * dx_hc[None, :]
            + 0.16 * sy_hc.ravel()[:, None] * dy_hc[None, :]
        )
        + rng.normal(0.0, np.sqrt(base_hc.ravel() / 120.0)[:, None], size=(ny_hc * nx_hc, n_hc))
    )
    p_bar_hc = np.mean(pix_hc, axis=1)
    assert pix_hc.shape[0] == 3520
    assert float(np.min(p_bar_hc)) < 10.0
    assert float(np.max(p_bar_hc) / np.mean(p_bar_hc)) > 500.0

    fit_hc = optimise_halo(pix_hc, t_hc, objective="l2v", maxiter=250)
    n_eff_hc = float(1.0 / np.sum(np.square(fit_hc.weights)))
    assert n_eff_hc > 25.0
    assert fit_hc.loss_final < 1e-2 * fit_hc.loss_init

    # 4. auto_sat_level=0.0 with split_times + normalize=False and plot_diagnostics 1e-300 vmin floor
    cube_sp = np.transpose(pix_unfreeze.reshape(2, 2, n_sub), (2, 0, 1)) * 50.0
    cube_sp[120:] *= 2.0
    t_mid = 0.5 * float(t_sub[119] + t_sub[120])
    lc_sp = extract_halo_lightcurve(
        cube_sp,
        times=t_sub,
        split_times=[t_mid],
        normalize=False,
        auto_sat_level=0.0,
        objective="l2v",
        maxiter=100,
    )
    f_sp = np.asarray(lc_sp.flux.value, dtype=np.float64)
    assert np.all(np.isfinite(f_sp))
    assert float(np.median(f_sp)) > 1e4
    # Second segment has 2x physical flux -> stitched unnormalized segments preserve ~2x jump
    # via unsaturated full-sector reference anchoring (which broke when sat_cut=0.0 masked all >=0)
    seg_scales = np.asarray(lc_sp.meta["SEGMENT_SCALES"], dtype=np.float64)
    assert np.all(np.isfinite(seg_scales)) and np.all(seg_scales > 0.0)

    lc_sp.meta["WEIGHTMAP"] = np.array([[0.5, 0.5], [1e-300, 0.0]], dtype=np.float64)
    fig = plot_diagnostics(lc_sp)
    try:
        ax_wmap = fig.axes[0]
        vmin_plot, vmax_plot = ax_wmap.images[0].get_clim()
        assert vmax_plot - vmin_plot <= 6.0 + 1e-9
        assert vmin_plot > -10.0
    finally:
        plt.close(fig)


def test_immutable_contract_and_precision_sha256_and_global_x64() -> None:
    """Verify _precision.py and _contract.py SHA-256 hashes are untouched and global x64 is False."""
    assert jax.config.jax_enable_x64 is False

    precision_path = REPO_ROOT / "src" / "halophot" / "_precision.py"
    contract_path = REPO_ROOT / "src" / "halophot" / "_contract.py"

    precision_sha = hashlib.sha256(precision_path.read_bytes()).hexdigest()
    contract_sha = hashlib.sha256(contract_path.read_bytes()).hexdigest()

    assert precision_sha == "1e37ee94960aece66e0b5a89be4cdcb39132c78106465d2d152d114b4ce7a42f"
    assert contract_sha == "787cb310235d8e9c1ad4a96f9c916e62f82fbcebaf4372ee0a4c574d746b2dea"
