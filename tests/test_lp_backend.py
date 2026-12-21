"""Tests for the opt-in exact HiGHS linear-programme backend (``solver="lp"``)."""

from __future__ import annotations

import dataclasses
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

import _no_halo_floor
import halophot.cli as cli
import halophot.lightcurve
import halophot.lp
from halophot.lp import LP_REL_GAP_TOL, exact_tv_mean, solve_tv_lp
from halophot.objectives import compute_step_mask
from halophot.optimise import EXIT_REASONS, OptimConfig, SolverDiagnostics, optimise_halo

DT = 120.0 / 86400.0
DT_20S = 20.0 / 86400.0


def _case(seed: int, n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n) * DT
    shared = 1.0 + 0.02 * np.sin(2 * np.pi * t / 0.04)
    gain = rng.uniform(0.5, 2.0, m) * 1e3
    pixels = gain[:, None] * shared[None, :] + rng.normal(0.0, 1.0, (m, n)) * gain[:, None] * 2e-3
    pixels += rng.normal(0.0, 1.0, n)[None, :] * gain[:, None] * rng.uniform(0, 4e-3, m)[:, None]
    return pixels, t


def _tv(norm_flux: np.ndarray, t: np.ndarray) -> float:
    mask = compute_step_mask(t, lag=1, dt_nom=float(np.median(np.diff(t))), gap_tol=0.25)
    return float(np.mean(np.abs(np.diff(norm_flux))[mask]))


def _named_tv_callable(flux: Any) -> Any:
    return flux.sum()


_named_tv_callable.__name__ = "tv"


def test_toy_balanced_pair() -> None:
    t = np.arange(6) * DT
    x = np.array([0, 1, 0, 1, 0, 1], dtype=np.float64)
    p_mat = np.vstack([100.0 + 10.0 * x, 100.0 - 10.0 * x])
    sol = solve_tv_lp(p_mat, t, DT)
    np.testing.assert_allclose(sol.weights, [0.5, 0.5], atol=1e-9, rtol=0.0)
    assert sol.tv_mean == pytest.approx(0.0, abs=1e-12)
    assert sol.n_steps_used == 5


def test_toy_mean_normalisation_decides() -> None:
    t = np.arange(6) * DT
    p_mat = 1000.0 * np.array([[1, 1, 2, 2, 2, 2], [1, 1, 1, 1, 2, 2]], dtype=np.float64)
    sol = solve_tv_lp(p_mat, t, DT)
    np.testing.assert_allclose(sol.weights, [1.0, 0.0], atol=1e-9, rtol=0.0)
    assert sol.tv_mean == pytest.approx(0.12, abs=1e-12)


def test_toy_flat_pixel_wins() -> None:
    t = np.arange(6) * DT
    p_mat = 1000.0 * np.array([[1] * 6, [1, 2, 1, 2, 1, 2]], dtype=np.float64)
    sol = solve_tv_lp(p_mat, t, DT)
    np.testing.assert_allclose(sol.weights, [1.0, 0.0], atol=1e-9, rtol=0.0)
    assert sol.tv_mean == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("seed", "n", "m", "lc_tol"),
    [
        (3, 90, 14, 5e-4),
        (7, 300, 10, 1e-4),
    ],
)
def test_lp_not_worse_than_lbfgs_and_close(seed: int, n: int, m: int, lc_tol: float) -> None:
    p_mat, t = _case(seed, n, m)
    fl = optimise_halo(p_mat, t, config=OptimConfig(maxiter=2000, rtol=1e-10))
    fp = optimise_halo(p_mat, t, config=OptimConfig(solver="lp"))

    tv_p = _tv(fp.norm_flux, t)
    tv_l = _tv(fl.norm_flux, t)
    assert tv_p <= tv_l + 1e-15
    assert tv_l <= tv_p * (1.0 + 1e-3)
    assert float(np.max(np.abs(fp.norm_flux - fl.norm_flux))) <= lc_tol

    mask = compute_step_mask(t, 1, DT, 0.25)
    assert abs(fp.loss_final - exact_tv_mean(fp.weights, p_mat, mask)) <= 1e-15


def test_lp_weights_are_simplex_and_flux_unit_mean() -> None:
    p_mat, t = _case(7, 300, 10)
    fp = optimise_halo(p_mat, t, config=OptimConfig(solver="lp"))
    assert np.all(np.isfinite(fp.weights))
    assert np.all(fp.weights >= 0.0)
    assert abs(float(np.sum(fp.weights)) - 1.0) <= 1e-12
    assert np.all(np.isfinite(fp.norm_flux))
    assert abs(float(np.mean(fp.norm_flux)) - 1.0) <= 1e-12
    assert np.array_equal(fp.raw_flux, fp.weights @ p_mat)
    assert fp.inlier_mask.all()


def test_negative_mean_pixel_is_kept_and_all_negative_raises() -> None:
    p_mat, t = _case(7, 120, 6)
    p_neg = np.vstack([p_mat, -50.0 * np.ones((1, 120)) + 0.5 * np.sin(np.arange(120))])
    sol_base = solve_tv_lp(p_mat, t, DT)
    sol_neg = solve_tv_lp(p_neg, t, DT)

    assert np.all(sol_neg.weights >= 0.0)
    assert abs(float(np.sum(sol_neg.weights)) - 1.0) <= 1e-12
    assert float(np.mean(sol_neg.weights @ p_neg)) > 0.0
    assert sol_neg.tv_mean <= sol_base.tv_mean + 1e-15

    # Zero-mean pixels (|pb| <= 1e-30) also stay feasible with scale=1, sgn=+1.
    zero_row = np.where(np.arange(120) % 2 == 0, 1.0, -1.0)[None, :]
    sol_zero = solve_tv_lp(np.vstack([p_mat, zero_row]), t, DT)
    assert np.all(sol_zero.weights >= 0.0)
    assert abs(float(np.sum(sol_zero.weights)) - 1.0) <= 1e-12
    assert sol_zero.tv_mean <= sol_base.tv_mean + 1e-15

    with pytest.raises(ValueError, match="positive mean"):
        solve_tv_lp(-p_mat, t, DT)


def test_gap_steps_are_excluded() -> None:
    p_mat, t = _case(7, 60, 6)
    p_mat = p_mat.copy()
    p_mat[:, 30:] *= 1.5
    t = t.copy()
    t[30:] += 10.0 * DT

    sol = solve_tv_lp(p_mat, t, DT)
    assert sol.n_steps_used == 58
    mask = compute_step_mask(t, 1, DT, 0.25)
    assert sol.tv_mean == pytest.approx(exact_tv_mean(sol.weights, p_mat, mask), rel=1e-9)
    assert sol.tv_mean < exact_tv_mean(sol.weights, p_mat, np.ones(59, dtype=bool))

    sol_inf = solve_tv_lp(p_mat, t, DT, gap_tol=float("inf"))
    assert sol_inf.n_steps_used == 59

    with pytest.raises(ValueError, match="at least one gap-safe step"):
        solve_tv_lp(p_mat[:, :2], np.array([0.0, 10.0 * DT]), DT)


def test_lp_is_deterministic() -> None:
    p_mat, t = _case(7, 300, 10)
    sol1 = solve_tv_lp(p_mat, t, DT)
    sol2 = solve_tv_lp(p_mat, t, DT)
    assert np.array_equal(sol1.weights, sol2.weights)
    assert sol1.tv_mean == sol2.tv_mean


def test_default_path_unchanged() -> None:
    assert OptimConfig().solver == "lbfgs"
    fields = [f.name for f in dataclasses.fields(OptimConfig)]
    assert fields[-1] == "solver"
    assert fields[:-1] == [
        "objective",
        "lag",
        "tau",
        "epsilon",
        "maxiter",
        "rtol",
        "atol",
        "precondition",
        "du_max",
        "memory_size",
        "max_lifts",
        "sigclip",
        "window_days",
        "sigma_lower",
        "sigma_upper",
        "compute_uncertainty",
        "jackknife_blocks",
        "gap_tol",
    ]

    p_mat, t = _case(3, 90, 14)
    fit_a = optimise_halo(p_mat, t, config=OptimConfig(), maxiter=200)
    fit_b = optimise_halo(p_mat, t, config=OptimConfig(solver="lbfgs"), maxiter=200)
    fit_c = optimise_halo(p_mat, t, solver="lbfgs", maxiter=200)

    for other in (fit_b, fit_c):
        assert np.array_equal(fit_a.weights, other.weights)
        assert np.array_equal(fit_a.norm_flux, other.norm_flux)
        assert np.array_equal(fit_a.raw_flux, other.raw_flux)
        assert fit_a.exit_reason == other.exit_reason
        assert fit_a.n_steps == other.n_steps
        assert fit_a.kkt_gap == other.kkt_gap
        assert fit_a.kkt_tol == other.kkt_tol
        assert fit_a.loss_init == other.loss_init
        assert fit_a.loss_final == other.loss_final
        assert fit_a.converged is other.converged
    assert fit_a.exit_reason != "lp_optimal"

    assert set(halophot.lightcurve._solver_meta(fit_a)) == {
        "HALOCONV",
        "HALOEXIT",
        "HALONIT",
        "HALOKKT",
        "HALOKTOL",
        "HALOLINI",
        "HALOLFIN",
        "HALONPAS",
    }


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"objective": "l2v"}, r"solver='lp' supports only objective='tv'"),
        ({"objective": "tv_o2"}, r"solver='lp' supports only objective='tv'"),
        ({"objective": "tv_exp"}, r"solver='lp' supports only objective='tv'"),
        ({"objective": "l3v"}, r"solver='lp' supports only objective='tv'"),
        ({"objective": "owl"}, r"solver='lp' supports only objective='tv'"),
        ({"objective": lambda flux: flux.sum()}, r"solver='lp' supports only objective='tv'"),
        ({"objective": _named_tv_callable}, r"solver='lp' supports only objective='tv'"),
        ({"lag": 2}, r"solver='lp' supports only lag=1"),
        ({"sigclip": True}, r"solver='lp' supports only sigclip=False"),
        ({"compute_uncertainty": True}, r"solver='lp' supports only compute_uncertainty=False"),
        ({"solver": "bogus"}, r"solver must be 'lbfgs' or 'lp'"),
    ],
)
def test_lp_refuses_unsupported_combinations(kwargs: dict[str, Any], pattern: str) -> None:
    p_mat, t = _case(7, 60, 4)
    call_kwargs: dict[str, Any] = {"solver": "lp"}
    call_kwargs.update(kwargs)
    with pytest.raises(ValueError, match=pattern):
        optimise_halo(p_mat, t, **call_kwargs)


def test_lp_result_fields_are_honest() -> None:
    p_mat, t = _case(7, 300, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = optimise_halo(p_mat, t, solver="lp")
        fit_one = optimise_halo(p_mat[:1], t, solver="lp")

    assert fit.converged is True
    assert fit.exit_reason == "lp_optimal"
    assert "lp_optimal" in EXIT_REASONS
    assert fit.kkt_tol == LP_REL_GAP_TOL == 1e-6
    assert 0.0 <= fit.kkt_gap <= fit.kkt_tol
    assert fit.loss_final <= fit.loss_init
    assert fit.pass1 is None
    assert np.isnan(fit.fw_gap)
    assert fit.n_steps >= 1
    assert fit.weight_std is None
    assert fit.jackknife_weights is None

    diag = SolverDiagnostics(
        exit_reason="lp_optimal",
        n_steps=fit.n_steps,
        kkt_gap=fit.kkt_gap,
        kkt_tol=fit.kkt_tol,
        loss_init=fit.loss_init,
        loss_final=fit.loss_final,
    )
    assert diag.converged is True

    assert np.array_equal(fit_one.weights, np.array([1.0]))
    assert fit_one.converged is True
    assert fit_one.n_steps == 0
    assert fit_one.kkt_gap == 0.0
    assert fit_one.exit_reason == "lp_optimal"


def test_lp_header_cards(tmp_path: Path) -> None:
    # (a) Unit check of _solver_meta and _add_halo_diagnostics
    p_mat, t = _case(7, 300, 10)
    fit = optimise_halo(p_mat, t, solver="lp")
    meta = halophot.lightcurve._solver_meta(fit)
    assert meta["HALOCONV"] is True
    assert meta["HALOEXIT"] == "lp_optimal"
    assert meta["HALOKTOL"] == 1e-6
    assert meta["HALONPAS"] == 1
    assert meta["HALOLFIN"] == fit.loss_final

    hdul = fits.HDUList([fits.PrimaryHDU()])
    halophot.lightcurve._add_halo_diagnostics(types.SimpleNamespace(meta=meta), hdul)
    assert hdul[0].header["HALOCONV"] is True
    assert hdul[0].header["HALOEXIT"] == "lp_optimal"

    # (b) End-to-end 6x6 synthetic 20-s stamp cube through extract_halo_lightcurve + to_fits
    rng = np.random.default_rng(15)
    n_cad = 300
    times = 3000.0 + np.arange(n_cad) * DT_20S
    rr, cc = np.mgrid[0:6, 0:6]
    r2 = (rr - 2.5) ** 2 + (cc - 2.5) ** 2
    img = 300.0 + 2700.0 * np.exp(-r2 / 8.0)
    slow = 1.0 + 0.002 * np.sin(2.0 * np.pi * (times - times[0]) / (100.0 * DT_20S))
    cube = img[None, :, :] * slow[:, None, None] + rng.normal(0.0, 5.0, size=(n_cad, 6, 6))

    lc = _no_halo_floor.extract_halo_lightcurve(cube, times=times, sigclip=False, solver="lp")
    assert lc.meta["HALOEXIT"] == "lp_optimal"
    assert lc.meta["HALOCONV"] is True

    out_fits = tmp_path / "lp.fits"
    lc.to_fits(out_fits, overwrite=True)
    with fits.open(out_fits) as hdul_disk:
        hdr = hdul_disk[0].header
        assert hdr["HALOEXIT"] == "lp_optimal"
        assert hdr["HALOCONV"] is True
        assert hdr["HALOKKT"] <= 1e-6


def test_cli_solver_flag(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_parser()
    assert parser.parse_args(["foo.fits"]).solver == "lbfgs"
    assert parser.parse_args(["foo.fits", "--solver", "lp"]).solver == "lp"
    with pytest.raises(SystemExit):
        parser.parse_args(["foo.fits", "--solver", "bogus"])
    capsys.readouterr()

    bad_invocations = [
        (["foo.fits", "--solver", "lp"], "--hlsp-fits"),
        (["foo.fits", "--hlsp-fits", "--solver", "lp"], "--no-sigclip"),
        (
            ["foo.fits", "--hlsp-fits", "--solver", "lp", "--no-sigclip", "--uncertainty"],
            "--uncertainty",
        ),
        (
            ["foo.fits", "--hlsp-fits", "--solver", "lp", "--no-sigclip", "--objective", "l2v"],
            "--objective",
        ),
        (["foo.fits", "--hlsp-fits", "--solver", "lp", "--no-sigclip", "--lag", "2"], "--lag"),
    ]
    for argv, expected_flag in bad_invocations:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(argv)
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert expected_flag in err


def test_lp_nonoptimal_status_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    p_mat, t = _case(7, 60, 4)
    real_linprog = halophot.lp.linprog

    def _nonoptimal_linprog(*args: Any, **kwargs: Any) -> Any:
        res = real_linprog(*args, **kwargs)
        return types.SimpleNamespace(
            status=1,
            message="Iteration limit reached",
            fun=res.fun,
            nit=res.nit,
            ineqlin=res.ineqlin,
        )

    monkeypatch.setattr(halophot.lp, "linprog", _nonoptimal_linprog)
    with pytest.raises(RuntimeError, match="did not reach optimality"):
        solve_tv_lp(p_mat, t, DT)


def test_lp_excessive_duality_gap_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    p_mat, t = _case(7, 60, 4)
    baseline = solve_tv_lp(p_mat, t, DT)
    scaled_dual = 0.5 * baseline.dual_value
    expected_gap = max(0.0, baseline.tv_mean - scaled_dual) / max(scaled_dual, 1e-6)
    assert expected_gap > LP_REL_GAP_TOL

    real_linprog = halophot.lp.linprog

    def _gapped_linprog(*args: Any, **kwargs: Any) -> Any:
        res = real_linprog(*args, **kwargs)
        return types.SimpleNamespace(
            status=res.status,
            message=res.message,
            fun=0.5 * float(res.fun),
            nit=res.nit,
            ineqlin=res.ineqlin,
        )

    monkeypatch.setattr(halophot.lp, "linprog", _gapped_linprog)
    with pytest.raises(RuntimeError) as exc_info:
        solve_tv_lp(p_mat, t, DT)
    msg = str(exc_info.value)
    assert f"{expected_gap:.3e}" in msg
    assert f"{LP_REL_GAP_TOL:.3e}" in msg


def test_zero_mean_pixel_adds_nothing_to_normalisation() -> None:
    """A zero-mean pixel may cancel jitter but must not count towards the unit mean."""
    t3 = np.arange(3, dtype=np.float64)
    star = np.array([100.0, 130.0, 70.0])

    # The zero-mean row cancels the jitter: the true unit-mean minimum is TV = 0.15.
    sol = solve_tv_lp(np.vstack([star, [10.0, -20.0, 10.0]]), t3, 1.0)
    assert sol.weights[1] > 0.0
    assert abs(sol.tv_mean - 0.15) <= 1e-12
    assert sol.rel_gap <= LP_REL_GAP_TOL

    # A dead or near-zero row cannot lower TV, so it gets no weight.
    for other in ([0.0, 0.0, 0.0], [0.0, 1e-4, -1e-4]):
        sol = solve_tv_lp(np.vstack([star, other]), t3, 1.0)
        np.testing.assert_allclose(sol.weights, [1.0, 0.0], atol=1e-12)
        assert abs(sol.tv_mean - 0.45) <= 1e-12
