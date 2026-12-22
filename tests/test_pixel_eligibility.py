"""Physical pixel eligibility: halo-bearing floor, contaminant cut, registration, reporting.

The scene is a small synthetic TESS-like stamp (471 rows by 24 columns, 21"/pixel) with

* a very bright target (Tmag 2): saturated core and bleed columns, a power-law halo
  ``A r^-alpha``, and a stellar oscillation carried by the halo;
* a strap block (``STRAP_COL``) that covers the target's columns;
* a static background bias (``c0``), a pointing jitter and static pixel gains;
* field stars of Tmag 8-11 placed 150-230 rows away, plus two inside the halo, all
  variable, whose catalogue positions are 2 rows off with a small scale error.

The scene is rendered with a slightly different PSF from the one the masking model
assumes (core width 1.05 px against a fitted start of 0.9), so the model is tested
against a truth that it does not reproduce exactly.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import lightkurve as lk
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from scipy import optimize, sparse

from halophot._contract import PixelQuality
from halophot.contaminants import contaminant_tolerance, register_catalogue
from halophot.eligibility import weight_diagnostics
from halophot.halo_profile import fit_halo_profile, locate_target
from halophot.lightcurve import write_lightcurve_fits
from halophot.masking import (
    DEFAULT_EXCLUDE_QUALITY,
    LEGACY_EXCLUDE_QUALITY,
    MaskConfig,
    build_halo_masks,
)
from halophot.optimise import OptimConfig, optimise_halo

NY, NX = 471, 24
TARGET_ROW, TARGET_COL = 235.0, 11.6
TARGET_MAG = 2.0
ZERO_POINT = 20.44  # TESS: T of a 1 e-/s source
SKY = 150.0
HALO_A, HALO_ALPHA = 2.2e4, 2.44  # r_halo = (A / (0.1 sky))^(1/alpha) = 19.9 pixels
BACKGROUND_BIAS = -20.0  # c0: the sky was over-subtracted by this much
CORE_SIGMA_TRUE = 1.05
SAT_RATE = 7.5e4
CAT_SHIFT_ROW, CAT_SHIFT_COL, CAT_SCALE = 2.0, 0.4, 0.002
STRAP_COLS = slice(8, 16)
SIGNAL_AMP, SIGNAL_PERIOD = 0.01, 0.12  # fractional amplitude, days


def _rate(mag: float | np.ndarray) -> np.ndarray:
    return 10.0 ** (-0.4 * (np.asarray(mag, dtype=float) - ZERO_POINT))


def _wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [(NX + 1) / 2.0, (NY + 1) / 2.0]
    w.wcs.cdelt = np.array([-21.0 / 3600.0, 21.0 / 3600.0])
    w.wcs.crval = [101.287, -16.716]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


@dataclass
class Scene:
    flux: np.ndarray  # (N, NY, NX) background-subtracted e-/s
    bkg: np.ndarray
    times: np.ndarray
    pq: np.ndarray
    wcs: WCS
    catalogue: Table
    far_stars: np.ndarray  # (K, 2) true (row, col) of the far field stars
    near_stars: np.ndarray
    star_flux_image: np.ndarray  # median catalogue-star flux in the truth scene
    signal: np.ndarray  # the injected fractional signal, length N
    target_coord: tuple[float, float]


def _build_scene(
    n_cad: int = 240, seed: int = 7, far_mag_override: float | None = None, twin_far_stars: bool = False
) -> Scene:
    rng = np.random.default_rng(seed)
    times = 2.0 + np.arange(n_cad) * (120.0 / 86400.0)
    rows, cols = np.indices((NY, NX), dtype=float)
    jitter = np.cumsum(rng.normal(0.0, 0.006, (n_cad, 2)), axis=0)  # red pointing drift (px)
    jitter -= jitter.mean(axis=0)

    far = np.array(
        [[TARGET_ROW + s * d, c] for s, d, c in
         [(-1, 215, 5.0), (-1, 170, 17.5), (-1, 150, 11.0), (1, 160, 4.0),
          (1, 190, 20.0), (1, 225, 9.0), (1, 205, 14.5), (-1, 195, 8.0)]]
    )
    far_mag = np.array([8.2, 9.5, 10.8, 8.9, 10.1, 9.2, 8.6, 10.4])
    if twin_far_stars:  # two stars of the same flux, mirror images across the target
        far = np.array([[TARGET_ROW - 150.0, 5.0], [TARGET_ROW + 150.0, 18.2]])
        far_mag = np.array([9.0, 9.0])
    if far_mag_override is not None:
        far_mag = np.full(far_mag.shape, far_mag_override)
    near = np.array([[TARGET_ROW + 12.0, 3.0], [TARGET_ROW - 15.0, 18.5]])
    near_mag = np.array([9.5, 10.5])
    stars = np.vstack([far, near])
    mags = np.concatenate([far_mag, near_mag])

    ratio = _rate(mags) / _rate(TARGET_MAG)
    star_phase = rng.uniform(0, 2 * np.pi, stars.shape[0])
    star_period = rng.uniform(0.07, 0.31, stars.shape[0])
    star_amp = rng.uniform(0.01, 0.03, stars.shape[0])
    signal = SIGNAL_AMP * np.sin(2 * np.pi * (times - times[0]) / SIGNAL_PERIOD)

    flux = np.zeros((n_cad, NY, NX), dtype=np.float64)
    star_flux_image = np.zeros((NY, NX))

    def wing(r2: np.ndarray, soft2: float) -> np.ndarray:
        return HALO_A * (r2 + soft2) ** (-0.5 * HALO_ALPHA)

    for t in range(n_cad):
        dr, dc = jitter[t]
        r2 = (rows - TARGET_ROW - dr) ** 2 + (cols - TARGET_COL - dc) ** 2
        # Target: halo plus a saturated core, both carrying the oscillation.
        core = 1.5e6 / (2 * math.pi) * np.exp(-r2 / 2.0)
        flux[t] = (wing(r2, 1.0) + core) * (1.0 + signal[t])
        for k in range(stars.shape[0]):
            vary = 1.0 + star_amp[k] * np.sin(2 * np.pi * times[t] / star_period[k] + star_phase[k])
            r2k = (rows - stars[k, 0] - dr) ** 2 + (cols - stars[k, 1] - dc) ** 2
            f_k = _rate(mags[k])
            core_k = f_k / (2 * math.pi * CORE_SIGMA_TRUE**2) * np.exp(-r2k / (2 * CORE_SIGMA_TRUE**2))
            contribution = (core_k + ratio[k] * wing(r2k, 1.0)) * vary
            flux[t] += contribution
            if t == 0:
                star_flux_image += core_k + ratio[k] * wing(r2k, 1.0)

    # Bleed: the saturated column pixels are pinned at full well, whatever the star does.
    bleed = (np.abs(rows - TARGET_ROW) <= 30) & (np.abs(cols - TARGET_COL) <= 1.0)
    flux = np.where(bleed[None], 1.1e5, flux)
    gain = np.ones((NY, NX))
    gain[:, STRAP_COLS] = 1.025
    flux = flux * gain[None] + BACKGROUND_BIAS
    flux += rng.normal(0.0, 1.0, flux.shape) * np.sqrt(np.maximum(flux, 1.0) + SKY) / math.sqrt(120.0)

    pq = np.zeros((NY, NX), dtype=np.uint16)
    pq[:, STRAP_COLS] |= np.uint16(PixelQuality.STRAP_COL)
    pq[bleed] |= np.uint16(PixelQuality.SAT_BLEED)

    # Catalogue: every position (target included) shifted by 2 rows and scaled by 0.2% along rows.
    wcs = _wcs()
    all_rc = np.vstack([[TARGET_ROW, TARGET_COL], stars])
    cat_row = all_rc[:, 0] + CAT_SHIFT_ROW + CAT_SCALE * (all_rc[:, 0] - 0.5 * (NY - 1))
    cat_col = all_rc[:, 1] + CAT_SHIFT_COL
    sky = wcs.pixel_to_world(cat_col, cat_row)
    catalogue = Table(
        {"ra": sky.ra.deg, "dec": sky.dec.deg, "Tmag": np.concatenate([[TARGET_MAG], mags])}
    )
    tgt_sky = wcs.pixel_to_world(cat_col[0], cat_row[0])
    return Scene(
        flux=flux,
        bkg=np.full_like(flux, SKY),
        times=times,
        pq=pq,
        wcs=wcs,
        catalogue=catalogue,
        far_stars=far,
        near_stars=near,
        star_flux_image=star_flux_image,
        signal=signal,
        target_coord=(float(tgt_sky.ra.deg), float(tgt_sky.dec.deg)),
    )


@pytest.fixture(scope="module")
def scene() -> Scene:
    return _build_scene()


def _masks(sc: Scene, **kw):
    kwargs = dict(
        flux_bkg=sc.bkg,
        pixel_quality=sc.pq,
        wcs=sc.wcs,
        target_coord=sc.target_coord,
        target_mag=TARGET_MAG,
        catalog_table=sc.catalogue,
        offline=True,
        mission="TESS",
        dt_days=120.0 / 86400.0,
        mask_cosmic_rays=False,
        exclude_zero_mean_sky=False,
    )
    kwargs.update(kw)
    return build_halo_masks(sc.flux, **kwargs)


@pytest.fixture(scope="module")
def new_masks(scene):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return _masks(scene)


@pytest.fixture(scope="module")
def tol_masks(scene):
    """The single-tolerance rule, for the tests of that rule."""
    return _masks(scene, contaminant_rule="tolerance")


def _radius(rep) -> np.ndarray:
    return rep.profile.radius((NY, NX))


def test_defaults_make_strap_columns_eligible_and_keep_the_old_set_available() -> None:
    assert not (DEFAULT_EXCLUDE_QUALITY & PixelQuality.STRAP_COL)
    assert LEGACY_EXCLUDE_QUALITY & PixelQuality.STRAP_COL
    assert MaskConfig().minflux is None  # the fixed floor is opt-in
    assert MaskConfig().halo_fraction == pytest.approx(0.1)


def test_strap_pixels_inside_the_halo_are_eligible_and_counted(scene, new_masks) -> None:
    rep = new_masks.eligibility
    strap = (scene.pq & np.uint16(PixelQuality.STRAP_COL)) != 0
    r = _radius(rep)
    inside = strap & (r <= rep.profile.r_halo) & ~new_masks.saturated_mask
    assert inside.sum() > 50  # strap block is 8 columns; bleed dilation clears the columns next to the core
    clean_inside = inside & ~new_masks.source_excluded_mask & ((scene.pq & np.uint16(PixelQuality.SAT_BLEED)) == 0)
    assert np.all(new_masks.pixel_mask[clean_inside])
    assert rep.n_eligible_strap == int(np.sum(new_masks.pixel_mask & strap)) > 50


def test_no_eligible_pixel_beyond_the_halo_radius(scene, new_masks) -> None:
    rep = new_masks.eligibility
    r_halo = rep.profile.r_halo
    assert r_halo == pytest.approx(19.9, rel=0.12)
    assert not np.any(new_masks.pixel_mask & (_radius(rep) > r_halo))
    assert rep.removed["beyond_halo"] > 0.9 * NY * NX


def test_halo_profile_recovers_the_injected_power_law_and_the_background_bias(new_masks) -> None:
    prof = new_masks.eligibility.profile
    assert prof.alpha == pytest.approx(HALO_ALPHA, abs=0.25)
    assert prof.amplitude == pytest.approx(HALO_A, rel=0.35)
    assert prof.offset == pytest.approx(BACKGROUND_BIAS, abs=12.0)
    assert prof.sky == pytest.approx(SKY)


def test_catalogue_registration_recovers_the_offset(new_masks) -> None:
    reg = new_masks.eligibility.registration
    assert not reg.from_wcs
    assert reg.long_axis == "row" and reg.n_stars >= 5
    # The catalogue is shifted by +CAT_SHIFT_ROW, so the registration moves it back by that.
    assert reg.shift_row == pytest.approx(-CAT_SHIFT_ROW, abs=0.25)
    assert reg.shift_col == pytest.approx(-CAT_SHIFT_COL, abs=0.2)
    assert reg.scale == pytest.approx(-CAT_SCALE, abs=0.0008)


def test_field_star_wing_pixels_are_excluded_when_the_halo_floor_is_off(scene) -> None:
    """With the floor off, only the catalogue cut can remove the far stars' pixels."""
    res = _masks(scene, halo_fraction=None, sky_level=SKY)
    rows, cols = np.indices((NY, NX), dtype=float)
    r2 = (rows - TARGET_ROW) ** 2 + (cols - TARGET_COL) ** 2
    target_light = HALO_A * (r2 + 1.0) ** (-0.5 * HALO_ALPHA)
    truth_phi = scene.star_flux_image / (scene.star_flux_image + target_light)
    heavy = truth_phi > 0.02  # clearly contaminated in the truth scene
    heavy &= ~res.saturated_mask
    assert heavy.sum() > 100
    assert res.source_excluded_mask[heavy].mean() > 0.97
    # Without registering the catalogue (2 rows off) fewer contaminated pixels are caught.
    unregistered = _masks(scene, halo_fraction=None, sky_level=SKY, register_catalogue=False)
    assert (
        res.source_excluded_mask[heavy].mean() > unregistered.source_excluded_mask[heavy].mean()
    )
    # Stars 12 and 15 rows away may flag their own surroundings, but nothing close to the target.
    r = res.eligibility.profile.radius((NY, NX))
    assert not np.any(res.source_excluded_mask & (r < 6.0))


def test_near_stars_are_cut_inside_the_halo_and_clean_pixels_survive(scene, new_masks) -> None:
    for row, col in scene.near_stars:
        assert not new_masks.pixel_mask[int(round(row)), int(round(col))]
    assert new_masks.pixel_mask.sum() > 400


def test_the_report_accounts_for_every_pixel(new_masks) -> None:
    rep = new_masks.eligibility
    assert sum(rep.removed.values()) + rep.n_eligible == NY * NX
    assert rep.n_eligible == int(new_masks.pixel_mask.sum())
    assert sum(rep.band_counts) == rep.n_eligible
    assert rep.band_counts[-1] == 0  # nothing beyond r_halo
    assert rep.n_catalogue_stars >= 10
    cards = rep.header_cards()
    for key in ("HALORH", "HALOC0", "CATDROW", "ELNSTRAP", "ELRHALO", "DILLIM", "VARLIM", "SIGPHOT", "ELNFALLB"):
        assert key in cards
    assert rep.removed["contaminated"] > 0 and rep.removed["saturated"] > 0


def test_no_halo_pixel_without_target_light_raises_with_a_per_criterion_account(scene) -> None:
    with pytest.raises(ValueError, match=r"Pixels removed per criterion.*outside_aperture="):
        _masks(scene, aperture_mask=np.zeros((NY, NX), bool) | (np.arange(NY)[:, None] < 3))


def test_missing_sky_is_a_clear_error(scene) -> None:
    with pytest.raises(ValueError, match="needs the sky level"):
        build_halo_masks(scene.flux, pixel_quality=scene.pq, mission="TESS", mask_cosmic_rays=False)
    # An explicit sky level, or switching the floor off, both work without FLUX_BKG.
    res = build_halo_masks(
        scene.flux, pixel_quality=scene.pq, mission="TESS", mask_cosmic_rays=False, sky_level=SKY
    )
    assert res.eligibility.profile is not None
    build_halo_masks(
        scene.flux, pixel_quality=scene.pq, mission="TESS", mask_cosmic_rays=False, halo_fraction=None
    )


def test_old_behaviour_is_reproduced_with_the_old_options(scene) -> None:
    old = _masks(
        scene,
        halo_fraction=None,
        contaminant_rule="local_contrast",
        exclude_quality=LEGACY_EXCLUDE_QUALITY,
        minflux=-100.0,
    )
    strap = (scene.pq & np.uint16(PixelQuality.STRAP_COL)) != 0
    assert not np.any(old.pixel_mask & strap)  # strap columns are fatal again
    assert old.eligibility.profile is None  # no halo floor was applied
    assert old.eligibility.removed["beyond_halo"] == 0
    assert old.pixel_mask.sum() > 0
    # The stage-by-stage account still adds up, and the old star mask is the one reported.
    assert sum(old.eligibility.removed.values()) + old.eligibility.n_eligible == NY * NX
    assert old.source_excluded_mask.any()


def test_science_based_tolerance_formula() -> None:
    # sigma_phot = 4e-4 per cadence, a contaminant wing pixel varying by 1.8e-2 rms -> eps ~ 1e-2
    assert contaminant_tolerance(4.0e-4, 1.8e-2) == pytest.approx(math.sqrt(0.2) * 4.0e-4 / 1.8e-2)
    with pytest.raises(ValueError):
        contaminant_tolerance(0.0, 1e-2)


def test_registration_falls_back_to_the_wcs_with_too_few_stars() -> None:
    img = np.zeros((200, 24))
    reg, used = register_catalogue(
        np.array([5.0]), np.array([50.0]), np.array([1e4]), img, np.zeros_like(img, bool)
    )
    assert reg.from_wcs and used.shape == (0, 4)


def test_profile_fit_ignores_a_bright_field_star_in_the_data() -> None:
    rows, cols = np.indices((150, 40), dtype=float)
    r = np.hypot(rows - 75.0, cols - 20.0)
    img = 1.0e4 * np.maximum(r, 1.0) ** -2.0 - 5.0
    img[100:103, 30:33] += 5000.0  # a field star
    prof = fit_halo_profile(img, (75.0, 20.0), np.isfinite(img), sky=100.0, fraction=0.1)
    assert prof.alpha == pytest.approx(2.0, abs=0.1)
    assert prof.offset == pytest.approx(-5.0, abs=3.0)
    assert prof.r_halo == pytest.approx(math.sqrt(1.0e4 / 10.0), rel=0.1)


# ---------------------------------------------------------------- exact reference (LP)


def _lp_tv_objective(pixels: np.ndarray) -> tuple[float, np.ndarray]:
    """Minimum total variation of ``w . P / mean(w . P)`` over the simplex, as a linear program.

    With ``theta = w / mean(P^T w)`` the series is ``P^T theta`` with unit mean, and
    ``min sum_t u_t  s.t.  |D P^T theta| <= u,  mean(P^T theta) = 1,  theta >= 0`` is a
    linear program (Charnes-Cooper). The returned weights are normalised to sum to one.
    """
    m, n = pixels.shape
    diff = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    d_p = diff @ sparse.csr_matrix(pixels.T)  # (n-1, m)
    eye = sparse.identity(n - 1, format="csr")
    a_ub = sparse.vstack(
        [sparse.hstack([d_p, -eye]), sparse.hstack([-d_p, -eye])], format="csr"
    )
    a_eq = sparse.hstack([sparse.csr_matrix(pixels.T.mean(axis=0, keepdims=True)), sparse.csr_matrix((1, n - 1))])
    res = optimize.linprog(
        c=np.concatenate([np.zeros(m), np.ones(n - 1)]),
        A_ub=a_ub,
        b_ub=np.zeros(2 * (n - 1)),
        A_eq=a_eq,
        b_eq=[1.0],
        bounds=[(0, None)] * (m + n - 1),
        method="highs",
    )
    assert res.status == 0
    theta = res.x[:m]
    return float(res.fun), theta / theta.sum()


def test_optimise_halo_matches_the_exact_lp_on_a_small_problem() -> None:
    rng = np.random.default_rng(3)
    n, m = 90, 14
    t = np.arange(n) * (120.0 / 86400.0)
    shared = 1.0 + 0.02 * np.sin(2 * np.pi * t / 0.04)
    gain = rng.uniform(0.5, 2.0, m) * 1e3
    pixels = gain[:, None] * shared[None, :] + rng.normal(0.0, 1.0, (m, n)) * gain[:, None] * 2e-3
    pixels += rng.normal(0.0, 1.0, n)[None, :] * gain[:, None] * rng.uniform(0, 4e-3, m)[:, None]
    fit = optimise_halo(pixels, t, config=OptimConfig(maxiter=2000, rtol=1e-10))
    lp_value, lp_weights = _lp_tv_objective(pixels)

    series = fit.raw_flux / np.mean(fit.raw_flux)
    tv_fit = float(np.sum(np.abs(np.diff(series))))
    assert tv_fit == pytest.approx(lp_value, rel=1e-3)
    assert tv_fit >= lp_value * (1.0 - 1e-6)  # the LP is the true minimum
    assert np.corrcoef(fit.weights, lp_weights)[0, 1] > 0.99


# ---------------------------------------------------------------- injection recovery


def _light_curve(sc: Scene, masks) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = np.nonzero(masks.pixel_mask)
    act = np.flatnonzero(masks.cadence_mask)
    pixels = sc.flux[act][:, rows, cols].T.astype(np.float64)
    fit = optimise_halo(pixels, sc.times[act], config=OptimConfig(maxiter=1500))
    return fit.raw_flux / np.mean(fit.raw_flux), fit.weights, rows, cols


def _recovered_amplitude(sc: Scene, lc: np.ndarray, act: np.ndarray) -> float:
    template = sc.signal[act] / SIGNAL_AMP
    design = np.column_stack([template, np.ones_like(template)])
    return float(np.linalg.lstsq(design, lc, rcond=None)[0][0] / SIGNAL_AMP)


def test_injected_halo_signal_is_recovered_within_ten_percent(scene, new_masks) -> None:
    lc, weights, rows, cols = _light_curve(scene, new_masks)
    act = np.flatnonzero(new_masks.cadence_mask)
    recovered = _recovered_amplitude(scene, lc, act)
    assert recovered == pytest.approx(1.0, abs=0.10)

    # Where the weight went (reported, never tuned to): inside the halo, mostly off the strap.
    pos_corr = (None, None)
    diag = weight_diagnostics(
        weights, rows, cols, new_masks.eligibility, new_masks.pixel_mask,
        scene.flux[act][:, rows, cols].mean(axis=0), lightcurve=lc, pos_corr=pos_corr,
    )
    assert diag["ELWHALO"] == pytest.approx(1.0)
    assert 0.0 <= diag["ELW10"] <= diag["ELW20"] <= 1.0 + 1e-9
    assert 0.0 <= diag["ELCONT"] < 0.01
    assert 0.0 <= diag["ELWSTRAP"] <= 1.0 and 0.0 <= diag["ELWSPIKE"] <= 1.0


def test_eligibility_cards_reach_the_fits_header(tmp_path: Path, new_masks) -> None:
    cards = new_masks.eligibility.header_cards()
    cards["ELPCORR1"] = float("nan")  # FITS headers cannot hold NaN: the card must be skipped
    time = Time(1500.0 + np.arange(30) * 0.02, format="btjd", scale="tdb")
    lc = lk.TessLightCurve(time=time, flux=np.ones(30), flux_err=np.full(30, 1e-3))
    lc.meta["ELIGIBILITY"] = cards
    out = tmp_path / "halo_lc.fits"
    write_lightcurve_fits(lc, out)
    with fits.open(out) as hdul:
        header = hdul[0].header
    assert header["HALORH"] == pytest.approx(new_masks.eligibility.profile.r_halo)
    assert header["ELNELIG"] == new_masks.eligibility.n_eligible
    assert header["ELNSTRAP"] == new_masks.eligibility.n_eligible_strap
    assert "ELPCORR1" not in header


def test_target_is_centred_on_the_saturated_core_not_a_lopsided_bleed_trail() -> None:
    sat = np.zeros((300, 25), dtype=bool)
    sat[120:140, 7:18] = True  # core, 11 columns wide
    sat[0:120, 12:15] = True  # long bleed trail on one side only
    sat[140:200, 12:15] = True
    image = np.where(sat, 1e5, 0.0)
    row, col = locate_target(image, sat)
    assert row == pytest.approx(129.5, abs=0.6)
    assert col == pytest.approx(12.0, abs=0.3)


# ---------------------------------------------------------------- real-stamp faults (Pollux S20)


def _stamp_with_bleed_and_uncollected_columns(shift_row: float, scale: float, seed: int = 3):
    """A 471x25 median image shaped like the Pollux stamp, and the catalogue that goes with it.

    Columns 0-6 and 18-24 were never downlinked (NaN) except near the target rows; a
    saturated bleed trail at columns 11-13 runs the whole length; the field stars sit
    beside both, so their 7x7 windows reach NaN pixels or the bleed. The catalogue positions are
    the truth moved by the inverse of ``(shift_row, scale)``.
    """
    rng = np.random.default_rng(seed)
    ny, nx, sigma = 471, 25, 1.0
    rows, cols = np.indices((ny, nx), dtype=float)
    img = 20.0 + rng.normal(0.0, 1.0, (ny, nx))
    # Columns 7.4 and 16.9 put the 7x7 window against the NaN columns; the two stars at
    # column 9.6 (rows 100 and 180) have the saturated trail in their window.
    true_rc = np.array(
        [[60, 7.4], [100, 9.6], [140, 16.9], [180, 9.6], [215, 16.8], [260, 7.5], [300, 16.7],
         [330, 7.3], [360, 16.9], [400, 7.4], [430, 16.8], [455, 7.5]], dtype=float
    )
    true_rc[:, 1] += rng.uniform(-0.2, 0.2, true_rc.shape[0])
    rate = 10.0 ** rng.uniform(3.3, 4.4, true_rc.shape[0])
    for (r, c), f in zip(true_rc, rate, strict=True):
        img += f * np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / (2 * sigma**2)) / (2 * math.pi * sigma**2)
    img[:, 11:14] = 1.3e5  # the target's bleed trail, saturated along the whole stamp
    uncollected = (cols < 7) | (cols > 17)  # the 11 central columns were collected
    uncollected &= np.abs(rows - 235) > 12
    img[uncollected] = np.nan
    mid = 0.5 * (ny - 1)
    cat_row = (true_rc[:, 0] - shift_row + scale * mid) / (1.0 + scale)
    return img, cat_row, true_rc[:, 1].copy(), rate


def test_registration_uses_stars_beside_uncollected_columns_and_the_bleed_trail() -> None:
    """Stars whose window reaches NaN pixels or a saturated trail still register the catalogue.

    The earlier rule rejected any star with a NaN pixel in its 7x7 window, which on the
    real stamp (a bleed-shaped aperture, so 70% of the outer columns are NaN) left no star.
    """
    img, cat_row, cat_col, rate = _stamp_with_bleed_and_uncollected_columns(1.1, -0.006)
    blocked = ~np.isfinite(img)
    reg, used = register_catalogue(cat_col, cat_row, rate, img, blocked, sigma_pix=0.9, sat_rate=7.5e4)
    assert not reg.from_wcs
    assert reg.n_stars >= 6  # the ten clean stars, not the two beside the trail
    assert reg.shift_row == pytest.approx(1.1, abs=0.12)
    assert reg.scale == pytest.approx(-0.006, abs=0.0015)
    assert reg.shift_col == pytest.approx(0.0, abs=0.12)
    # the two stars with the saturated trail in their window (column 9.6) were not used
    assert np.all((used[:, 1] < 8.5) | (used[:, 1] > 13.5))


def test_core_width_fit_is_not_pulled_to_its_bound_by_a_free_background() -> None:
    """The Gaussian core width and flux scale of the real stamp came out at 2.5 px and 6."""
    from halophot.contaminants import fit_core_width

    img, cat_row, cat_col, rate = _stamp_with_bleed_and_uncollected_columns(0.4, 0.001)
    blocked = ~np.isfinite(img)
    reg, used = register_catalogue(cat_col, cat_row, rate, img, blocked, sigma_pix=0.9, sat_rate=7.5e4)
    assert not reg.from_wcs
    sigma, scale = fit_core_width(img, used, sigma0=0.9)
    assert sigma == pytest.approx(1.0, abs=0.12)
    assert scale == pytest.approx(1.0, abs=0.15)


def test_contaminant_fraction_is_a_ratio_of_predictions_not_of_the_observed_flux() -> None:
    from halophot.contaminants import contaminant_fraction

    predicted = np.array([0.02, 0.02, 0.0, 0.5])
    halo = np.array([10.0, 10.0, 10.0, 0.0])
    observed = np.array([-5.0, 80.0, np.nan, 3.0])  # background-biased: negative and positive
    with_halo = contaminant_fraction(predicted, observed, halo)
    assert with_halo[0] == pytest.approx(0.002) and with_halo[1] == pytest.approx(0.002)
    assert np.isnan(with_halo[2])  # no data
    assert np.isinf(with_halo[3])  # star light where the model has no target halo
    # the observed-flux ratio (no halo model) explodes at sky level
    assert np.isinf(contaminant_fraction(predicted, observed)[0])


def test_background_bias_does_not_flag_clean_halo_pixels_as_contaminated(scene, tol_masks) -> None:
    """Pixels whose observed flux is <= 0 (sky over-subtracted) are cut only if a star is there."""
    rep = tol_masks.eligibility
    rr = _radius(rep)
    rows, cols = np.indices((NY, NX), dtype=float)
    wing_true = HALO_A * (np.square(rr) + 1.0) ** (-0.5 * HALO_ALPHA)  # the rendered halo
    truth = scene.star_flux_image / np.maximum(wing_true, 1e-12)
    negative = (rr < 0.95 * rep.profile.r_halo) & (rep.median_image <= 0.0) & np.isfinite(rep.median_image)
    negative &= rr > 3.0
    assert negative.sum() > 30  # the scene does produce over-subtracted halo pixels
    flagged = rep.contaminant_fraction > rep.contaminant_tolerance
    assert not np.any(flagged[negative] & (truth[negative] < rep.contaminant_tolerance / 3.0))
    assert np.all(flagged[negative & (truth > 3.0 * rep.contaminant_tolerance)])


def test_pixels_never_downlinked_are_reported_as_no_data_not_as_too_few_cadences(scene) -> None:
    from dataclasses import replace

    flux = scene.flux.copy()
    never = (np.arange(NY)[:, None] > 300) & (np.arange(NX)[None, :] < 5)  # uncollected block
    flux[:, never] = np.nan
    res = _masks(replace(scene, flux=flux))
    rep = res.eligibility
    assert rep.removed["no_data"] == int(never.sum())
    assert rep.removed["too_few_cadences"] == 0
    assert "ELRNODT" in rep.header_cards()
    assert sum(rep.removed.values()) + rep.n_eligible == NY * NX


def test_sky_is_the_quiet_cadence_median_and_the_report_says_so(scene) -> None:
    from halophot.sky import _sky_level

    n = 400
    quiet = 150.0 + np.random.default_rng(0).normal(0.0, 0.5, n)
    series = quiet.copy()
    series[300:] += 60.0  # a scattered-light episode over a quarter of the sector
    bkg = np.broadcast_to(series[:, None, None], (n, 6, 6)).copy()
    value, n_quiet, source = _sky_level(bkg, np.arange(n), 1.0, 999.0)
    assert value == pytest.approx(150.0, abs=0.2)  # the episode is excluded, not averaged in
    assert 280 <= n_quiet <= 300
    assert "FLUX_BKG" in source
    _, none_n, none_source = _sky_level(None, np.arange(n), 1.0, 123.0)
    assert none_n == 0 and "sky_level" in none_source
    rep = new_report = _masks(scene).eligibility
    assert rep.sky_source.startswith("FLUX_BKG") and rep.sky_cadences > 0
    assert new_report.header_cards()["ELSKYN"] == rep.sky_cadences


# --------------------------------------------------------------------------- per-star rule

SIGMA_PHOT = 5.0e-5 / math.sqrt(0.2)  # variability limit sqrt(0.2) sigma_phot = 5e-5
GAIA_COLUMNS = ("phot_variable_flag", "phot_g_mean_mag", "bp_rp", "parallax", "parallax_error")


def _gaia_table(sc: Scene, variable: set[int] | None = None, all_variable: bool = False) -> Table:
    """A Gaia-like table at the catalogue positions (row 0 is the target and is left out).

    The stars are far-field dwarfs without a parallax signal, so only ``phot_variable_flag`` decides.
    """
    n = len(sc.catalogue) - 1
    flags = ["VARIABLE" if all_variable or (variable and i in variable) else "NOT_AVAILABLE" for i in range(n)]
    return Table(
        {
            "source_id": np.arange(n) + 1,
            "ra": np.asarray(sc.catalogue["ra"][1:]),
            "dec": np.asarray(sc.catalogue["dec"][1:]),
            "pmra": np.zeros(n),
            "pmdec": np.zeros(n),
            "parallax": np.full(n, np.nan),
            "parallax_error": np.full(n, np.nan),
            "phot_g_mean_mag": np.asarray(sc.catalogue["Tmag"][1:]) + 0.5,
            "bp_rp": np.full(n, 1.0),
            "phot_variable_flag": flags,
            "teff_gspphot": np.full(n, np.nan),
            "logg_gspphot": np.full(n, np.nan),
        }
    )


@pytest.fixture(scope="module")
def equal_scene() -> Scene:
    """Two far field stars of the same Tmag, mirrored across the target, so they differ only in their class."""
    return _build_scene(twin_far_stars=True)


def _per_star_masks(sc: Scene, **kw):
    kw.setdefault("halo_fraction", None)  # the far stars lie beyond the halo: use the catalogue cut alone
    kw.setdefault("sky_level", SKY)
    kw.setdefault("sigma_phot", SIGMA_PHOT)
    kw.setdefault("gaia_mag_limit", None)
    return _masks(sc, **kw)


def test_a_flagged_variable_star_loses_pixels_at_a_ratio_where_a_quiet_star_keeps_them(equal_scene) -> None:
    sc = equal_scene
    # far star 0 (150 rows above the target) is flagged variable; star 1 (150 rows below) is quiet.
    gaia = _gaia_table(sc, variable={0})
    res = _per_star_masks(sc, gaia_table=gaia)
    rep = res.eligibility
    assert rep.contaminant_rule == "per_star"
    assert rep.variability_limit == pytest.approx(5.0e-5) and rep.dilution_limit == pytest.approx(0.02)
    assert rep.n_fallback_stars == 0
    assert rep.star_classes.get("variable_flag") == 1 and rep.star_classes.get("quiet") == 3
    phi = rep.contaminant_fraction
    rows = np.arange(NY)[:, None] * np.ones((1, NX))
    # The scene is mirror-symmetric, so a ratio is reached at the same distance from either star.
    band = (phi > 0.012) & (phi < 0.018) & ~res.saturated_mask  # variable star's limit 0.01 < phi < 0.02
    var_pix = band & (rows < TARGET_ROW - 30)
    quiet_pix = band & (rows > TARGET_ROW + 30)
    assert var_pix.sum() > 20 and quiet_pix.sum() > 20
    assert np.all(res.source_excluded_mask[var_pix])  # removed by the variability limit
    assert not np.any(res.source_excluded_mask[quiet_pix])  # same ratio, quiet star: kept
    assert rep.removed_by["variability"] > 0 and rep.removed_by["dilution"] > 0
    assert sum(rep.removed_by.values()) == rep.removed["contaminated"]
    assert sum(rep.contaminated_band_counts) == rep.removed["contaminated"]
    assert rep.min_dilution is not None and rep.min_variability is not None


def test_per_star_rule_reduces_to_the_single_tolerance_when_one_star_dominates(equal_scene) -> None:
    sc = equal_scene
    a = 5.0e-3
    tol = 6.0e-3  # = variability limit / a, below the dilution limit
    kw = dict(variability_floor=a, variability_class=a, sigma_phot=tol * a / math.sqrt(0.2))
    per_star = _per_star_masks(sc, **kw)
    single = _per_star_masks(sc, contaminant_rule="tolerance", contaminant_tolerance=tol)
    rep = per_star.eligibility
    assert rep.variability_limit == pytest.approx(tol * a)
    phi, psi = rep.contaminant_fraction, rep.contaminant_psi
    ok = np.isfinite(phi) & np.isfinite(psi) & (phi > 0)
    assert np.all(psi[ok] <= a * phi[ok] * (1 + 1e-9))  # quadrature sum never exceeds the plain sum
    # Where one star supplies all of a pixel's light the two rules are the same rule.
    dominated = ok & (psi >= 0.98 * a * phi) & (np.abs(phi - tol) > 0.03 * tol)
    assert dominated.sum() > 200
    assert np.array_equal(per_star.source_excluded_mask[dominated], single.source_excluded_mask[dominated])
    assert not np.any(per_star.source_excluded_mask & ~single.source_excluded_mask)  # never stricter


def test_without_gaia_information_every_star_is_assumed_variable(equal_scene) -> None:
    sc = equal_scene
    offline = _per_star_masks(sc)  # no Gaia table at all
    rep = offline.eligibility
    assert rep.n_fallback_stars == rep.n_catalogue_stars > 0
    assert rep.star_classes == {"no_gaia_match": rep.n_catalogue_stars}
    assert rep.header_cards()["ELNFALLB"] == rep.n_catalogue_stars
    everywhere = _per_star_masks(sc, gaia_table=_gaia_table(sc, all_variable=True))
    assert everywhere.eligibility.n_fallback_stars == 0
    assert np.array_equal(offline.source_excluded_mask, everywhere.source_excluded_mask)
    assert np.array_equal(offline.pixel_mask, everywhere.pixel_mask)
    # A Gaia table that matches only some stars sends the rest to the same fallback.
    partial = _per_star_masks(sc, gaia_table=_gaia_table(sc)[:4])
    assert partial.eligibility.n_fallback_stars == rep.n_catalogue_stars - 4


def test_gaia_stars_missing_from_the_catalogue_are_added_down_to_the_magnitude_limit(equal_scene) -> None:
    sc = equal_scene
    base = _gaia_table(sc)
    extra_row, extra_col = TARGET_ROW + 120.0, 12.0
    sky = sc.wcs.pixel_to_world(extra_col, extra_row)
    new = base[:1].copy()
    new["source_id"] = 999
    new["ra"], new["dec"] = sky.ra.deg, sky.dec.deg
    new["phot_g_mean_mag"] = 8.0  # bright enough to matter, and absent from the catalogue
    from astropy.table import vstack

    blank = new.copy()  # a source with no G photometry: NaN in a CSV, a masked value once read into a Table
    blank["source_id"] = 1000
    blank["phot_g_mean_mag"] = np.ma.masked_array([0.0], mask=[True])
    gaia = vstack([base, new, blank])
    without = _per_star_masks(sc, gaia_table=gaia, gaia_mag_limit=None)
    with_extra = _per_star_masks(sc, gaia_table=gaia, gaia_mag_limit=16.0)
    # The source without a magnitude is left out (not read as G = 0, which would be the brightest star in the sky).
    assert with_extra.eligibility.n_catalogue_stars == without.eligibility.n_catalogue_stars + 1
    assert with_extra.source_excluded_mask.sum() > without.source_excluded_mask.sum()


def test_a_crowded_field_fails_loudly_and_says_which_limit_removed_the_pixels(equal_scene) -> None:
    with pytest.raises(ValueError) as err:
        _per_star_masks(equal_scene, sigma_phot=1.0e-9, gaia_table=_gaia_table(equal_scene))
    msg = str(err.value)
    assert "No valid halo pixels survived" in msg and "contaminated=" in msg
    assert "variability limit binds" in msg and "smallest" in msg
    with pytest.raises(ValueError, match="dilution limit binds"):
        _per_star_masks(equal_scene, dilution_limit=1.0e-9, gaia_table=_gaia_table(equal_scene))


def test_too_few_registration_stars_fall_back_to_the_wcs_and_say_so(equal_scene) -> None:
    from dataclasses import replace

    few = replace(equal_scene, catalogue=equal_scene.catalogue[:3])  # target plus two stars
    with pytest.warns(UserWarning, match="WCS"):
        res = _per_star_masks(few)
    rep = res.eligibility
    assert rep.registration.from_wcs
    assert rep.header_cards()["CATFROMW"] == 1
    assert rep.n_eligible > 0


def test_realised_dilution_is_reported_for_the_weights_the_optimiser_chose(new_masks) -> None:
    rep = new_masks.eligibility
    rows, cols = np.where(new_masks.pixel_mask)
    w = np.ones(rows.size)
    diag = weight_diagnostics(w, rows, cols, rep, new_masks.pixel_mask, rep.median_image[rows, cols])
    halo = rep.target_halo[rows, cols]
    expect = float(np.sum(rep.contaminant_fraction[rows, cols] * halo) / np.sum(halo))
    assert diag["ELDIL"] == pytest.approx(expect)
    assert 0.0 <= diag["ELDIL"] <= rep.dilution_limit  # a convex combination of per-pixel ratios


def test_single_tolerance_rule_is_available_by_name_and_old_name(scene, tol_masks) -> None:
    assert tol_masks.eligibility.contaminant_rule == "tolerance"
    assert tol_masks.eligibility.header_cards()["CONTEPS"] == pytest.approx(4.0e-3)
    alias = _masks(scene, contaminant_rule="flux_fraction")
    assert np.array_equal(alias.pixel_mask, tol_masks.pixel_mask)
    with pytest.raises(ValueError, match="contaminant_rule"):
        _masks(scene, contaminant_rule="nonsense")
