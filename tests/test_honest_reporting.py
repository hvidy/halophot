"""The solver and the masks must report honestly what they did.

Covers: ``converged`` only on a satisfied KKT test, both sigma-clip passes kept,
the per-cadence ``HALO_QUALITY`` bits, and errors/centroids that follow the
cosmic-ray pixel repair.
"""

from __future__ import annotations

import types
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits

import halophot.lbfgs as lbfgs
from _no_halo_floor import build_halo_masks, extract_halo_lightcurve
from halophot.cosmic_rays import repair_cosmic_rays
from halophot.lightcurve import (
    HaloQuality,
    PixelRepairs,
    _halo_quality_flags,
    compute_coherent_flux_err,
)
from halophot.optimise import EXIT_REASONS, optimise_halo

DT_20S = 20.0 / 86400.0
DROPPED = (
    HaloQuality.GLARE
    | HaloQuality.COSMIC_RAY_CADENCE
    | HaloQuality.INPUT_EXCLUDED
    | HaloQuality.MASK_DROPPED
    | HaloQuality.PIXEL_GLITCH
    | HaloQuality.POINTING_OUTLIER
)


def _jittery_pixels(rng: np.random.Generator, m_pix: int = 8, n_cad: int = 300) -> tuple:
    """Pixels sharing one stellar signal, with pointing jitter of opposite sign in two halves."""
    t = np.arange(n_cad, dtype=np.float64) * (2.0 / 1440.0)
    star = 1.0 + 0.002 * np.sin(2.0 * np.pi * t / 0.1)
    jitter = 0.02 * np.sin(2.0 * np.pi * t / 0.013)
    side = np.where(np.arange(m_pix) < m_pix // 2, 1.0, -1.0)
    level = np.linspace(800.0, 2500.0, m_pix)
    pixels = level[:, None] * star[None, :] * (1.0 + side[:, None] * jitter[None, :])
    return pixels + rng.normal(0.0, 1.0, size=pixels.shape), t


# --------------------------------------------------------------------------
# 1. ``converged`` means the KKT tolerance was met, and nothing else
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exit_code", "reason", "converged", "warns"),
    [
        (1, "kkt", True, False),
        (2, "stagnation", False, False),
        (3, "line_search", False, True),
    ],
)
def test_only_a_met_kkt_tolerance_reports_converged(
    monkeypatch: pytest.MonkeyPatch, exit_code: int, reason: str, converged: bool, warns: bool
) -> None:
    """Whichever exit stops the loop, only the KKT exit may report ``converged=True``.

    The loop is made to stop after its first step on a chosen exit, so the test
    does not depend on which exit a given platform's arithmetic happens to take.
    """
    real_test = lbfgs._evaluate_simplex_convergence

    def _forced_exit(*args: object, **kwargs: object):
        consec, _, _, _ = real_test(*args, **kwargs)  # type: ignore[arg-type]
        return consec, jnp.bool_(True), jnp.bool_(False), jnp.int32(exit_code)

    monkeypatch.setattr(lbfgs, "_evaluate_simplex_convergence", _forced_exit)
    pixels, t = _jittery_pixels(np.random.default_rng(11))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = optimise_halo(pixels, t, objective="tv", maxiter=50)

    assert fit.exit_reason == reason
    assert fit.converged is converged
    assert fit.n_steps == 1
    stopped_short = [w for w in caught if "did not converge" in str(w.message)]
    assert bool(stopped_short) is warns
    if warns:
        assert issubclass(stopped_short[0].category, RuntimeWarning)
        assert "line search" in str(stopped_short[0].message)


def test_exit_reason_and_kkt_gap_agree_with_converged() -> None:
    """``maxiter`` is not convergence; a converged fit has its KKT gap inside the tolerance."""
    pixels, t = _jittery_pixels(np.random.default_rng(12))

    with pytest.warns(RuntimeWarning, match="did not converge.*maxiter=2"):
        short = optimise_halo(pixels, t, objective="tv", maxiter=2)
    assert short.exit_reason == "maxiter" and short.converged is False
    assert short.n_steps == 2
    assert short.kkt_gap > short.kkt_tol > 0.0

    full = optimise_halo(pixels, t, objective="l2v", maxiter=400)
    assert full.exit_reason in EXIT_REASONS
    assert full.converged is (full.exit_reason == "kkt")
    if full.converged:
        # The gap is recomputed at the returned weights, hence the rounding margin.
        assert full.kkt_gap <= full.kkt_tol * (1.0 + 1e-6)


# --------------------------------------------------------------------------
# 2. Sigma clipping fits twice; pass 1 must not be overwritten
# --------------------------------------------------------------------------


def test_sigclip_keeps_pass_one_diagnostics() -> None:
    """Pass 1 is the cold-start fit on every cadence; pass 2 must not replace its record."""
    pixels, t = _jittery_pixels(np.random.default_rng(13), n_cad=400)
    pixels[:, 200:204] *= 1.05  # a coherent 5% burst, far outside the noise

    cold = optimise_halo(pixels, t, objective="tv", maxiter=200)
    assert cold.pass1 is None  # one pass only: nothing to keep

    fit = optimise_halo(pixels, t, objective="tv", sigclip=True, maxiter=200)
    assert not np.any(fit.inlier_mask[200:204])
    assert fit.pass1 is not None
    # Pass 1 is exactly the fit without sigma clipping.
    assert fit.pass1.loss_init == pytest.approx(cold.loss_init, rel=1e-12)
    assert fit.pass1.loss_final == pytest.approx(cold.loss_final, rel=1e-12)
    assert fit.pass1.n_steps == cold.n_steps
    assert fit.pass1.exit_reason == cold.exit_reason
    assert fit.pass1.converged is cold.converged
    # Pass 2 starts from pass 1's weights on the inliers, so its starting loss
    # is far below the cold start: reporting it as ``loss_init`` alone hid that.
    assert fit.loss_init < 0.5 * fit.pass1.loss_init


def test_sigclip_warns_when_pass_one_runs_out_of_iterations() -> None:
    """The outlier mask comes from pass 1, so a pass 1 cut short must be announced."""
    pixels, t = _jittery_pixels(np.random.default_rng(14), n_cad=400)
    pixels[:, 200:204] *= 1.05

    with pytest.warns(RuntimeWarning, match="sigclip pass 1 did not converge") as caught:
        fit = optimise_halo(pixels, t, objective="tv", sigclip=True, maxiter=2)
    assert fit.pass1 is not None
    assert fit.pass1.exit_reason == "maxiter" and fit.pass1.converged is False
    assert fit.pass1.n_steps == 2
    assert any("outlier mask" in str(w.message) for w in caught)


# --------------------------------------------------------------------------
# 3. HALO_QUALITY says why a cadence is missing or altered
# --------------------------------------------------------------------------


def _flagged_cube(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A 20-s stamp with glare, a flare, a small and a large cosmic ray, and a bad pixel."""
    n_cad = 600
    rr, cc = np.mgrid[0:6, 0:6]
    img = 300.0 + 2700.0 * np.exp(-((rr - 2.5) ** 2 + (cc - 2.5) ** 2) / 8.0)
    cube = img[None, :, :] + rng.normal(0.0, 5.0, size=(n_cad, 6, 6))
    cube[50:70] += 40_000.0  # scattered light lifts the whole stamp: glare
    cube[300:303] *= 1.05  # every pixel brightens together: a stellar flare
    cube[400, 0, 0] += 400.0  # one faint pixel jumps alone: a cosmic ray, repairable
    cube[500, 2, 3] += 3000.0  # a hit of several per cent of the stamp: cadence dropped
    cube[520, 1, 1] = np.nan  # a halo pixel with no value at one cadence
    return cube, 3000.0 + np.arange(n_cad) * DT_20S


def test_build_halo_masks_itemises_every_dropped_cadence() -> None:
    """Each cut reports its own cadences; together they explain the combined mask exactly."""
    cube, times = _flagged_cube(np.random.default_rng(15))
    n_cad = cube.shape[0]
    input_ok = np.ones(n_cad, dtype=bool)
    input_ok[10] = False  # as if excluded by a QUALITY flag
    pointing = np.zeros(n_cad)
    pointing[30] = 8.0  # eight pixels off the median pointing

    res = build_halo_masks(
        cube,
        cadence_quality_mask=input_ok,
        pos_corr1=pointing,
        pos_corr2=np.zeros(n_cad),
        bkgsub=False,  # a raw cube: the sky is still in the pixels, as glare detection expects
        mission="TESS",
        dt_days=DT_20S,
        times=times,
    )
    assert np.array_equal(np.flatnonzero(res.pointing_cadence_mask), [30])
    assert np.array_equal(np.flatnonzero(res.glare_cadence_mask), np.arange(50, 70))
    assert np.array_equal(np.flatnonzero(res.glitch_cadence_mask), [520])
    assert np.array_equal(np.flatnonzero(res.cosmic_ray_cadence_mask), [500])

    steps = np.vstack(
        [
            ~input_ok,
            res.pointing_cadence_mask,
            res.glare_cadence_mask,
            res.glitch_cadence_mask,
            res.cosmic_ray_cadence_mask,
        ]
    )
    assert int(np.max(np.sum(steps, axis=0))) == 1  # one cause per dropped cadence
    assert np.array_equal(np.any(steps, axis=0), ~res.cadence_mask)  # and none unexplained


def test_halo_quality_separates_masked_clipped_and_repaired_cadences(tmp_path: Path) -> None:
    """Glare, cosmic-ray and bad-pixel drops, sigma-clip outliers and repairs get different bits."""
    cube, times = _flagged_cube(np.random.default_rng(15))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the short fit is not the subject here
        lc = extract_halo_lightcurve(cube, times=times, sigclip=True, maxiter=60)

    flags = np.asarray(lc["halo_quality"], dtype=np.int64)
    flux = np.asarray(lc.flux.value, dtype=np.float64)
    inlier = np.asarray(lc["inlier_mask"], dtype=bool)
    assert flags.shape == flux.shape

    # The glare block is dropped (NaN) and says glare, not sigma clipping.
    assert np.all(np.isnan(flux[50:70]))
    assert np.all(flags[50:70] == int(HaloQuality.GLARE))
    # The other two missing cadences each give their own, different reason.
    assert np.isnan(flux[500]) and flags[500] == int(HaloQuality.COSMIC_RAY_CADENCE)
    assert np.isnan(flux[520]) and flags[520] == int(HaloQuality.PIXEL_GLITCH)
    assert not np.any(flags & int(HaloQuality.MASK_DROPPED))  # nothing left unexplained
    # The flare is kept with a finite flux and flagged only as a sigma-clip outlier.
    assert np.all(np.isfinite(flux[300:303]))
    assert np.all(flags[300:303] == int(HaloQuality.SIGCLIP_OUTLIER))
    # The cosmic-ray cadence is kept and says a pixel was repaired.
    assert np.isfinite(flux[400]) and flags[400] & int(HaloQuality.PIXEL_REPAIRED)
    assert int(lc.meta["NCRPIX"]) >= 1

    # ``inlier_mask`` alone could not tell these apart: all are ``False`` there.
    assert not np.any(inlier[50:70]) and not np.any(inlier[300:303])
    assert not inlier[500] and not inlier[520]
    # Every missing cadence carries a "dropped" bit, and no kept cadence does.
    assert np.array_equal(np.isnan(flux), (flags & int(DROPPED)) != 0)
    not_fitted = (flags & int(DROPPED | HaloQuality.SIGCLIP_OUTLIER)) != 0
    assert np.array_equal(~inlier, not_fitted)

    # The column and the solver keywords reach the FITS file.
    out = tmp_path / "flagged_lc.fits"
    lc.to_fits(out, overwrite=True)
    with fits.open(out) as hdul:
        assert np.array_equal(hdul[1].data["HALO_QUALITY"], flags)
        assert np.array_equal(hdul[1].data["INLIER_MASK"], inlier)
        header = hdul[0].header
        assert header["HALOCVER"] == 1
        assert header["HALOEXIT"] == lc.meta["HALOEXIT"]
        assert header["HALOCONV"] is (lc.meta["HALOEXIT"] == "kkt")
        assert header["HALONIT"] == lc.meta["HALONIT"]
        assert header["HALOKKT"] == pytest.approx(lc.meta["HALOKKT"], rel=1e-12)
        assert header["HALONPAS"] == 2 and header["HALO1EXT"] == lc.meta["HALO1EXT"]
        assert header["NCRPIX"] == lc.meta["NCRPIX"]


def test_halo_quality_gives_each_reported_cause_its_own_bit() -> None:
    """Each cause the masking stage reports gets its own bit; unreported drops get the generic one."""
    n_cad = 12
    input_ok = np.ones(n_cad, dtype=bool)
    input_ok[0] = False  # for example a non-finite timestamp
    glare = np.zeros(n_cad, dtype=bool)
    glare[2:4] = True
    cosmic = np.zeros(n_cad, dtype=bool)
    cosmic[5] = True
    glitch = np.zeros(n_cad, dtype=bool)
    glitch[6] = True
    pointing = np.zeros(n_cad, dtype=bool)
    pointing[8] = True
    cadence_mask = input_ok & ~glare & ~cosmic & ~glitch & ~pointing
    cadence_mask[7] = False  # dropped for a reason the stage does not itemise
    act_idx = np.flatnonzero(cadence_mask)
    inlier_active = np.ones(act_idx.size, dtype=bool)
    inlier_active[act_idx == 9] = False
    repaired_active = act_idx == 10
    common = {
        "input_ok": input_ok,
        "act_idx": act_idx,
        "inlier_active": inlier_active,
        "repaired_active": repaired_active,
    }

    itemised = types.SimpleNamespace(
        cadence_mask=cadence_mask,
        glare_cadence_mask=glare,
        cosmic_ray_cadence_mask=cosmic,
        glitch_cadence_mask=glitch,
        pointing_cadence_mask=pointing,
    )
    flags = _halo_quality_flags(n_cad, mask_res=itemised, **common)
    assert flags[0] == HaloQuality.INPUT_EXCLUDED
    assert np.all(flags[2:4] == HaloQuality.GLARE)
    assert flags[5] == HaloQuality.COSMIC_RAY_CADENCE
    assert flags[6] == HaloQuality.PIXEL_GLITCH
    assert flags[7] == HaloQuality.MASK_DROPPED
    assert flags[8] == HaloQuality.POINTING_OUTLIER
    assert flags[9] == HaloQuality.SIGCLIP_OUTLIER
    assert flags[10] == HaloQuality.PIXEL_REPAIRED
    assert np.all(flags[[1, 4, 11]] == HaloQuality.NONE)

    # A mask result that reports only the combined mask is never mislabelled.
    combined = types.SimpleNamespace(cadence_mask=cadence_mask)
    lumped = _halo_quality_flags(n_cad, mask_res=combined, **common)
    assert np.all(lumped[[2, 3, 5, 6, 7, 8]] == HaloQuality.MASK_DROPPED)
    assert lumped[0] == HaloQuality.INPUT_EXCLUDED


def test_split_light_curve_keeps_flags_and_reports_its_worst_segment() -> None:
    """Stitching segments keeps one flag per cadence and cannot hide a poor segment."""
    cube, times = _flagged_cube(np.random.default_rng(16))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lc = extract_halo_lightcurve(cube, times=times, split_times=[float(times[250])], maxiter=60)
        first = extract_halo_lightcurve(cube[:251], times=times[:251], maxiter=60)
        second = extract_halo_lightcurve(cube[251:], times=times[251:], maxiter=60)

    flags = np.asarray(lc["halo_quality"], dtype=np.int64)
    per_segment = np.concatenate([np.asarray(s["halo_quality"]) for s in (first, second)])
    assert np.array_equal(flags, per_segment)
    assert lc.meta["HALONSEG"] == 2
    assert lc.meta["HALOCONV"] is (first.meta["HALOCONV"] and second.meta["HALOCONV"])
    assert lc.meta["HALOEXIT"] in (first.meta["HALOEXIT"], second.meta["HALOEXIT"])
    assert lc.meta["NCRPIX"] == first.meta["NCRPIX"] + second.meta["NCRPIX"]


# --------------------------------------------------------------------------
# 4. Errors and centroids use the repaired pixels
# --------------------------------------------------------------------------


def test_repair_record_describes_the_repair_exactly() -> None:
    """Each recorded sample equals the stated weighted sum of its two neighbours."""
    rng = np.random.default_rng(17)
    n_cad = 200
    level = np.linspace(300.0, 3000.0, 12)
    pixels = level[:, None] + rng.normal(0.0, 5.0, size=(12, n_cad))
    untouched = pixels.copy()
    pixels[3, 50] += 900.0  # single-cadence hit
    pixels[7, 120:122] += 700.0  # hit split over two cadences
    times = 3000.0 + np.arange(n_cad) * DT_20S

    rep = repair_cosmic_rays(pixels, times, DT_20S)
    assert rep.count == 3
    hits = {(int(p), int(c)) for p, c in zip(rep.pixel, rep.cadence, strict=True)}
    assert hits == {(3, 50), (7, 120), (7, 121)}
    rebuilt = rep.coef_a * pixels[rep.pixel, rep.src_a] + rep.coef_b * pixels[rep.pixel, rep.src_b]
    assert np.allclose(pixels[rep.pixel, rep.cadence], rebuilt, rtol=1e-12)
    assert np.allclose(rep.coef_a + rep.coef_b, 1.0)  # a point on the line, not a rescaling
    # Nothing but the three struck samples changed.
    changed = pixels != untouched
    assert int(np.sum(changed)) == 3 and all(changed[p, c] for p, c in hits)


def test_flux_err_of_repaired_sample_follows_the_interpolation() -> None:
    """A repaired sample's variance is ``coef_a^2 var_a + coef_b^2 var_b``, not the struck value."""
    n_cad, ny, nx = 6, 2, 3
    weightmap = np.array([[0.1, 0.2, 0.3], [0.25, 0.15, 0.0]])
    rng = np.random.default_rng(18)
    flux_err = rng.uniform(1.0, 2.0, size=(n_cad, ny, nx))
    flux_err[2, 0, 1] = 40.0  # the cosmic ray's own shot noise at the struck sample
    pixel = 0 * nx + 1  # flat index of pixel (row 0, col 1)

    plain = compute_coherent_flux_err(weightmap, flux_err=flux_err)
    assert plain[2] == pytest.approx(np.sqrt(np.sum((weightmap * flux_err[2]) ** 2)), rel=1e-12)

    # Single hit at cadence 2 (mean of cadences 1 and 3), split hit at 4 (2/3, 1/3 of 3 and 5).
    repairs = PixelRepairs(
        pixel=np.array([pixel, pixel]),
        cadence=np.array([2, 4]),
        src_a=np.array([1, 3]),
        src_b=np.array([3, 5]),
        coef_a=np.array([0.5, 2.0 / 3.0]),
        coef_b=np.array([0.5, 1.0 / 3.0]),
    )
    fixed = compute_coherent_flux_err(weightmap, flux_err=flux_err, repairs=repairs)

    def _expected(cad: int, a: int, b: int, ca: float, cb: float) -> float:
        var = (weightmap * flux_err[cad]) ** 2
        var[0, 1] = weightmap[0, 1] ** 2 * (
            ca**2 * flux_err[a, 0, 1] ** 2 + cb**2 * flux_err[b, 0, 1] ** 2
        )
        return float(np.sqrt(np.sum(var)))

    assert fixed[2] == pytest.approx(_expected(2, 1, 3, 0.5, 0.5), rel=1e-12)
    assert fixed[4] == pytest.approx(_expected(4, 3, 5, 2.0 / 3.0, 1.0 / 3.0), rel=1e-12)
    assert fixed[2] < 0.5 * plain[2]  # the struck sample's 40x error no longer leaks in
    assert np.array_equal(fixed[[0, 1, 3, 5]], plain[[0, 1, 3, 5]])  # other cadences untouched


def test_extracted_errors_and_centroids_use_the_repaired_pixels() -> None:
    """End to end: at a repaired cadence the error and centroid match the repaired pixel."""
    rng = np.random.default_rng(19)
    n_cad, ny, nx = 400, 6, 6
    rr, cc = np.mgrid[0:ny, 0:nx]
    img = 300.0 + 2700.0 * np.exp(-((rr - 2.5) ** 2 + (cc - 2.5) ** 2) / 8.0)
    cube = img[None, :, :] + rng.normal(0.0, 5.0, size=(n_cad, ny, nx))
    flux_err = np.full(cube.shape, 5.0)
    hit_t, hit_r, hit_c = 150, 0, 5
    cube[hit_t, hit_r, hit_c] += 400.0
    flux_err[hit_t, hit_r, hit_c] = 60.0  # the struck sample carries the cosmic ray's noise
    times = 3000.0 + np.arange(n_cad) * DT_20S

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # one step keeps every weight near 1/M
        lc = extract_halo_lightcurve(
            cube, times=times, flux_err=flux_err, normalize=False, maxiter=1
        )
    assert np.asarray(lc["halo_quality"])[hit_t] & int(HaloQuality.PIXEL_REPAIRED)
    wmap = np.asarray(lc.meta["WEIGHTMAP"], dtype=np.float64)
    assert wmap[hit_r, hit_c] > 0.2 / (ny * nx)  # the struck pixel matters to the sum

    # Error: every pixel at its own variance, except the repaired one, which is
    # the mean of its neighbours and so has a quarter of their summed variance.
    var = (wmap * flux_err[hit_t]) ** 2
    var[hit_r, hit_c] = wmap[hit_r, hit_c] ** 2 * 0.25 * (
        flux_err[hit_t - 1, hit_r, hit_c] ** 2 + flux_err[hit_t + 1, hit_r, hit_c] ** 2
    )
    got_err = float(lc.flux_err.value[hit_t])
    assert got_err == pytest.approx(np.sqrt(np.sum(var)), rel=1e-9)
    assert got_err < float(np.sqrt(np.sum((wmap * flux_err[hit_t]) ** 2)))  # not the struck value

    # Centroid: computed from the same repaired pixel values as the flux.
    frame = cube[hit_t].copy()
    frame[hit_r, hit_c] = 0.5 * (cube[hit_t - 1, hit_r, hit_c] + cube[hit_t + 1, hit_r, hit_c])
    weighted = wmap * np.maximum(frame, 0.0)
    assert float(lc.centroid_col.value[hit_t]) == pytest.approx(
        float(np.sum(weighted * cc) / np.sum(weighted)), rel=1e-9
    )
    assert float(lc.centroid_row.value[hit_t]) == pytest.approx(
        float(np.sum(weighted * rr) / np.sum(weighted)), rel=1e-9
    )
    assert float(lc.flux.value[hit_t]) == pytest.approx(float(np.sum(wmap * frame)), rel=1e-9)
