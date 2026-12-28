"""Regression tests for bleed-stamp star masking, 20-s cosmic rays, glare shoulders and CBVs."""

from __future__ import annotations

import types
import warnings

import lightkurve as lk
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from _no_halo_floor import build_halo_masks, extract_halo_lightcurve
from halophot.catalogue import _local_contrast_limits, _run_catalog_query
from halophot.cbv import build_ensemble_cbvs, cotrend_lightcurve, load_tess_spoc_cbvs
from halophot.masking import MaskConfig, mask_background_stars
from halophot.sky import _hysteretic_glare_mask
from halophot.stamp import _TESS_EXCLUDE_CADENCE_QUALITY, _cadence_quality_mask


def _tess_wcs(ny: int, nx: int, ra0: float = 101.287, dec0: float = -16.716) -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [(nx + 1) / 2.0, (ny + 1) / 2.0]
    w.wcs.cdelt = np.array([-21.0 / 3600.0, 21.0 / 3600.0])
    w.wcs.crval = [ra0, dec0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _star_table(wcs: WCS, pix: list[tuple[float, float]], tmag: list[float]) -> Table:
    sky = wcs.pixel_to_world(np.array([p[0] for p in pix]), np.array([p[1] for p in pix]))
    return Table({"ra": sky.ra.deg, "dec": sky.dec.deg, "Tmag": tmag})


def test_bleed_stamp_masks_faint_eclipsing_binary_far_down_the_wing() -> None:
    """Sirius-like 300-row bleed stamp with an unsaturated wing (peak 5e4 e-/s).

    A T=11.5 binary 230 rows away is masked (old cut: 9.11), and so is a T=14.5
    star far down the column, while the same T=14.5 star 5 px from the core sits
    under a 3e4 e-/s wing and is hidden by the 5-mag local contrast.
    """
    ny, nx = 300, 11
    wcs = _tess_wcs(ny, nx)
    pix = [(5.0, 20.0), (5.0, 250.0), (8.0, 200.0), (8.0, 24.0), (2.0, 280.0)]
    cat = _star_table(wcs, pix, [-0.89, 11.5, 15.5, 14.5, 14.5])
    tgt = wcs.pixel_to_world(5.0, 20.0)
    rr, cc = np.mgrid[0:ny, 0:nx]
    wing = 5.0e4 / (1.0 + (np.hypot(rr - 20.0, cc - 5.0) / 6.0) ** 2) + 200.0
    assert float(wing.max()) <= 6.5e4  # physical: below TESS full well (7.5e4 e-/s)

    kw = {"catalog_table": cat, "offline": True, "target_coord": (tgt.ra.deg, tgt.dec.deg)}
    m_local = mask_background_stars(wcs, (ny, nx), target_mag=-0.89, local_flux_2d=wing, **kw)
    assert bool(m_local[250, 5]) is True  # T=11.5 eclipsing binary masked
    assert bool(m_local[280, 2]) is True  # T=14.5 far down the wing: sky-limited, masked
    assert bool(m_local[24, 8]) is False  # T=14.5 inside the bright inner wing: local cut binds
    assert bool(m_local[200, 8]) is False  # T=15.5 is fainter than the 14.64 mag sky limit
    assert bool(m_local[20, 5]) is False  # Primary never self-masks
    m_flat = mask_background_stars(wcs, (ny, nx), target_mag=-0.89, **kw)
    assert bool(m_flat[24, 8]) is True  # Without the wing image the flat sky cut masks it
    # The old stamp-wide cut (target_mag + 10 = 9.11 mag) left the binary in the halo
    m_old = mask_background_stars(wcs, (ny, nx), mag_limit=9.11, **kw)
    assert bool(m_old[250, 5]) is False
    with pytest.raises(ValueError, match="local_flux_2d shape"):
        mask_background_stars(wcs, (ny, nx), local_flux_2d=wing[:10], **kw)


def test_local_contrast_limit_uses_smoothed_wing_not_the_contaminant_peak() -> None:
    """The 5x5 median ignores a star's own peak; a bright (unsaturated) wing raises the bar."""
    local = np.full((30, 30), 300.0)
    local[5, 5] = 5.0e4  # contaminant's own peak pixel
    local[18:30, 18:30] = 5.0e4  # extended bright wing, below TESS full well
    lims = _local_contrast_limits(np.array([5.0, 24.0]), np.array([5.0, 24.0]), local, zp=20.44)
    m_wing = 20.44 - 2.5 * np.log10(5.0e4) + 5.0  # 13.69 mag
    assert lims[0] == pytest.approx(20.44 - 2.5 * np.log10(300.0) + 5.0, abs=1e-9)
    assert lims[1] == pytest.approx(m_wing, abs=1e-9)

    wcs = _tess_wcs(30, 30)
    cat = _star_table(wcs, [(5.0, 5.0), (24.0, 24.0)], [13.5, 13.9])
    m = mask_background_stars(wcs, (30, 30), catalog_table=cat, offline=True, local_flux_2d=local)
    assert bool(m[5, 5]) is True  # 13.5 <= min(m_loc + 5, 14.64)
    assert bool(m[24, 24]) is False  # 13.9 > 20.44 - 2.5 log10(5e4) + 5 = 13.69

    # A NaN (saturated) core is ignored by the median rather than read as zero flux:
    # at (col 25, row 19) the 5x5 window holds 5 sky, 10 wing and 10 NaN pixels.
    cored = local.copy()
    cored[20:30, 20:30] = np.nan
    lim_core = _local_contrast_limits(np.array([25.0]), np.array([19.0]), cored, zp=20.44)
    assert lim_core[0] == pytest.approx(m_wing, abs=1e-9)  # NaN -> 0 fill gave the 300 e-/s sky


def test_crowding_guard_keeps_thirty_percent_of_pixels() -> None:
    """A crowded Galactic-plane field steps the faint limit brighter until >= 30% survive."""
    rng = np.random.default_rng(7341)
    ny, nx = 20, 20
    wcs = _tess_wcs(ny, nx)
    pix = [(float(c), float(r)) for c, r in rng.uniform(-0.5, 19.5, size=(220, 2))]
    pix.append((10.0, 10.0))
    cat = _star_table(wcs, pix, [*rng.uniform(12.0, 14.5, size=220).tolist(), 8.0])
    unguarded = mask_background_stars(wcs, (ny, nx), catalog_table=cat, offline=True, mag_limit=14.64)
    assert float(np.mean(unguarded)) > 0.70
    guarded = mask_background_stars(
        wcs, (ny, nx), catalog_table=cat, offline=True, local_flux_2d=np.full((ny, nx), 300.0)
    )
    assert float(np.mean(~guarded)) >= 0.30
    assert bool(guarded[10, 10]) is True  # The T=8 star is still masked


def test_live_query_pushes_magnitude_cut_and_falls_back() -> None:
    """``query_criteria`` carries Tmag / phot_g_mean_mag ranges; failures use ``query_region``."""
    calls: list[tuple[str, dict[str, object]]] = []

    def _criteria(**kw: object) -> Table:
        calls.append(("criteria", kw))
        return Table({"ra": [1.0]})

    def _region(*args: object, **kw: object) -> Table:
        calls.append(("region", kw))
        return Table({"ra": [2.0]})

    stub = types.SimpleNamespace(query_criteria=_criteria, query_region=_region)
    _run_catalog_query(stub, None, 5.0, catalog="Gaia", max_mag=14.6)
    _run_catalog_query(stub, None, 5.0, catalog="TIC", max_mag=14.6)
    _run_catalog_query(stub, None, 5.0, catalog="TIC", max_mag=None)
    _run_catalog_query(stub, None, 5.0, catalog="2MASS", max_mag=14.6)
    assert calls[0][0] == "criteria" and calls[0][1]["phot_g_mean_mag"] == [-5.0, 14.6]
    assert calls[0][1]["catalog"] == "Gaia"
    assert calls[1][0] == "criteria" and calls[1][1]["Tmag"] == [-5.0, 14.6]
    assert [c[0] for c in calls[2:]] == ["region", "region"]

    def _bad_criteria(**kw: object) -> Table:
        raise KeyError("Tmag")

    stub_bad = types.SimpleNamespace(query_criteria=_bad_criteria, query_region=_region)
    assert float(_run_catalog_query(stub_bad, None, 5.0, catalog="TIC", max_mag=14.6)["ra"][0]) == 2.0


def _fast_cadence_cube(rng: np.random.Generator, n_cad: int = 600) -> np.ndarray:
    rr, cc = np.mgrid[0:6, 0:6]
    img = 300.0 + 2700.0 * np.exp(-((rr - 2.5) ** 2 + (cc - 2.5) ** 2) / 8.0)
    return img[None, :, :] + rng.normal(0.0, 5.0, size=(n_cad, 6, 6))


def test_fast_cadence_cosmic_rays_masked_but_flares_and_eclipses_kept() -> None:
    """20-s cubes drop single and split cosmic-ray cadences, never coherent stellar events."""
    rng = np.random.default_rng(2096)
    cube = _fast_cadence_cube(rng)
    cube[100, 2, 3] += 3000.0  # single-cadence cosmic ray (~+300%)
    cube[200:202, 4, 1] += 2000.0  # cosmic ray split across two cadences
    cube[300] *= 1.5  # coherent flare: every pixel jumps together
    cube[400:411] *= 0.6  # coherent eclipse (Algol-like)
    dt20 = 20.0 / 86400.0
    times = 3000.0 + np.arange(cube.shape[0]) * dt20

    res = build_halo_masks(cube, mission="TESS", dt_days=dt20, times=times)
    assert not res.cadence_mask[100]
    assert not np.any(res.cadence_mask[200:202])
    assert res.cadence_mask[300] and np.all(res.cadence_mask[399:412])
    assert int(np.sum(~res.cadence_mask)) == 3

    off = build_halo_masks(cube, mission="TESS", dt_days=dt20, config=MaskConfig(mask_cosmic_rays=False))
    assert np.all(off.cadence_mask)
    dt2m = 120.0 / 86400.0
    assert np.all(build_halo_masks(cube, mission="TESS", dt_days=dt2m).cadence_mask)
    no_mit = build_halo_masks(cube, mission="TESS", dt_days=dt2m, crmiten=False)
    assert not no_mit.cadence_mask[100]


def test_fast_cadence_cosmic_ray_pixel_repair_keeps_cadences_and_stellar_signals() -> None:
    """Poisson space cosmic rays on a 255x11 20-s stamp are repaired pixel by pixel.

    At 2e-4 hits per pixel per cadence about 40% of frames are struck somewhere,
    so dropping every hit cadence would lose 20-60% of the data. Instead at
    least 97% of cadences survive, no cosmic-ray spike reaches the light curve,
    and a coherent flare, delta Scuti pulsation and Algol eclipse are untouched.
    """
    rng = np.random.default_rng(2026)
    n_cad, ny, nx = 4000, 255, 11
    dt20 = 20.0 / 86400.0
    times = 3000.0 + np.arange(n_cad) * dt20
    rr, cc = np.mgrid[0:ny, 0:nx]
    img = 3.0e4 / (1.0 + (np.hypot(rr - 40.0, cc - 5.0) / 6.0) ** 2) + 300.0
    model = 1.0 + 0.05 * np.sin(2.0 * np.pi * (times - times[0]) / 0.05)  # delta Scuti
    ramp = np.clip(np.abs(np.arange(n_cad) - 2500.0) - 60.0, 0.0, 30.0) / 30.0
    model *= 1.0 - 0.7 * (1.0 - ramp)  # 70%-deep Algol eclipse with 30-cadence ingress
    model[20] *= 1.5  # coherent single-cadence stellar flare
    clean = (img[None, :, :] * model[:, None, None]).astype(np.float32)  # float32 like real TPFs
    clean += (rng.standard_normal(clean.shape, dtype=np.float32) * np.sqrt(clean * 20.0) / 20.0)

    cube = clean.copy()
    n_hit = int(rng.poisson(2e-4 * cube.size))
    ti = rng.integers(1, n_cad - 2, n_hit)
    keep = np.abs(ti - 20) > 3  # keep the flare cadence itself free of hits
    ti, yi, xi = ti[keep], rng.integers(0, ny, n_hit)[keep], rng.integers(0, nx, n_hit)[keep]
    dep = np.minimum(rng.lognormal(np.log(2000.0), 1.0, ti.size), 1.0e5)  # e-/s
    split = rng.random(ti.size) < 0.2  # hits straddling two cadences
    np.add.at(cube, (ti, yi, xi), np.where(split, 0.5 * dep, dep))
    np.add.at(cube, (ti[split] + 1, yi[split], xi[split]), 0.5 * dep[split])
    for t_trk, frac in zip((700, 1500, 2200, 3100, 3700), (1.0, 1.5, 2.0, 3.0, 4.0), strict=True):
        pix = rng.choice(ny * nx, 40, replace=False)  # +100% to +400% of the stamp sum
        cube[t_trk].flat[pix] += frac * float(clean[t_trk].sum()) / 40.0

    lc = extract_halo_lightcurve(cube, times=times)
    flux = np.asarray(lc.flux.value, dtype=np.float64)
    fin = np.isfinite(flux)
    assert float(np.mean(fin)) >= 0.97
    assert int(lc.meta["NCRPIX"]) > 0

    wmap = np.asarray(lc.meta["WEIGHTMAP"], dtype=np.float64)
    ref = np.tensordot(clean, wmap, axes=([1, 2], [0, 1]))  # same weights, no cosmic rays
    raw = np.tensordot(cube, wmap, axes=([1, 2], [0, 1]))
    scale = float(np.median(flux[fin] / ref[fin]))
    rel = flux / (scale * ref) - 1.0
    assert float(np.max(raw / ref - 1.0)) > 1.0  # unrepaired, the tracks spike by > +100%
    assert float(np.mean(np.abs(raw / ref - 1.0) > 1e-3)) > 0.05  # and > 5% of frames by > 0.1%
    assert float(np.nanmax(np.abs(rel))) < 0.01  # every spike above 1% is gone
    assert float(np.nanpercentile(np.abs(rel), 99.0)) < 2e-4
    assert fin[20] and abs(rel[20]) < 1e-4  # flare kept at full amplitude
    assert np.all(fin[2380:2620]) and float(np.max(np.abs(rel[2380:2620]))) < 2e-4  # eclipse kept
    pulse = flux[fin] / np.median(flux[fin])
    assert float(np.percentile(pulse, 99.0) - np.percentile(pulse, 30.0)) > 0.05  # pulsation kept


def test_tess_quality_bits_excluded_except_collateral_and_insufficient_targets() -> None:
    """QUALITY bits 1024/2048/4096 drop cadences; bits 64 and 32768 never do; K2 is untouched."""
    n = 40
    times = np.arange(n, dtype=np.float64)
    q = np.zeros(n, dtype=np.int32)
    q[3], q[4], q[5], q[6], q[7] = 1024, 2048, 4096, 64, 32768
    tpf = types.SimpleNamespace(quality=q)
    mask = _cadence_quality_mask(tpf, times, "TESS")
    assert not np.any(mask[3:6]) and np.all(mask[6:8]) and int(np.sum(mask)) == n - 3
    assert _TESS_EXCLUDE_CADENCE_QUALITY & 64 == 0 and _TESS_EXCLUDE_CADENCE_QUALITY & 32768 == 0
    assert np.all(_cadence_quality_mask(tpf, times, "K2"))
    tpf_bad = types.SimpleNamespace(quality=np.full(n, 1024, dtype=np.int32))
    assert np.all(_cadence_quality_mask(tpf_bad, times, "TESS"))  # Keep >= 10 cadences


def test_glare_shoulders_with_steep_gradient_on_tall_stamp_are_masked() -> None:
    """Rising/falling Earthshine shoulders far below 0.2 * sat are flood-filled from the core."""
    rng = np.random.default_rng(5444)
    n_cad, ny, nx = 1200, 120, 11
    rr, cc = np.mgrid[0:ny, 0:nx]
    star = 2000.0 * np.exp(-((rr - 60.0) ** 2 + (cc - 5.0) ** 2) / 50.0) + 50.0
    flux = star[None, :, :] + rng.normal(0.0, 5.0, size=(n_cad, ny, nx))
    dist = np.abs(np.arange(n_cad) - 600.0)
    glare = np.where(dist <= 200.0, 3.0e4 * np.exp(-dist / 40.0), 0.0)
    gradient = 0.3 + 0.7 * rr / (ny - 1.0)
    bkg = 200.0 + glare[:, None, None] * gradient[None] + rng.normal(0.0, 2.0, size=(n_cad, ny, nx))

    res = build_halo_masks(flux, flux_bkg=bkg, bkgsub=True, mission="TESS", dt_days=2.0 / 1440.0)
    masked = ~res.cadence_mask
    assert np.all(masked[glare >= 1000.0])  # Old flat 15,000 e-/s cut kept |d| > 10 cadences
    assert not np.any(masked[dist > 250.0])
    assert float(np.mean(masked)) < 0.45


def test_glare_next_to_a_data_gap_seeds_with_lower_threshold() -> None:
    """A 2,700 e-/s ramp into a perigee gap is masked; quiet cadences are kept."""
    rng = np.random.default_rng(3312)
    n_cad = 600
    flux = 1500.0 + rng.normal(0.0, 5.0, size=(n_cad, 30, 11))
    ramp = np.zeros(n_cad)
    ramp[240:280] = 2500.0 * (np.arange(240, 280) - 240.0) / 40.0
    ramp[320:360] = 2500.0 * (360.0 - np.arange(320, 360)) / 40.0
    bkg = 200.0 + ramp[:, None, None] + rng.normal(0.0, 2.0, size=(n_cad, 30, 11))
    cad_ok = np.ones(n_cad, dtype=bool)
    cad_ok[280:320] = False  # perigee downlink gap
    res = build_halo_masks(
        flux, flux_bkg=bkg, bkgsub=True, cadence_quality_mask=cad_ok, mission="TESS"
    )
    assert not np.any(res.cadence_mask[250:280]) and not np.any(res.cadence_mask[321:350])
    assert np.all(res.cadence_mask[:238]) and np.all(res.cadence_mask[365:])


def test_hysteretic_glare_falls_back_to_seeds_when_flood_would_wipe_the_sector() -> None:
    """If shoulders would remove > 45% of cadences, only the high seeds are dropped."""
    n = 1000
    sky = np.full(n, 200.0)
    sky[100:555] = 700.0  # broad moderate elevation (> 0.006 * sat above baseline), 45.5%
    sky[300:305] = 30000.0  # perigee seed
    near_gap = np.zeros(n, dtype=bool)
    out = _hysteretic_glare_mask(sky, np.zeros(n), near_gap, sat_val=7.5e4, p05_sky=200.0)
    assert np.array_equal(np.flatnonzero(out), np.arange(300, 305))
    sky[100:540] = 200.0  # a narrower shoulder (< 45%) is flood-filled from the seed
    sky[300:305] = 30000.0
    out_narrow = _hysteretic_glare_mask(sky, np.zeros(n), near_gap, sat_val=7.5e4, p05_sky=200.0)
    assert np.array_equal(np.flatnonzero(out_narrow), np.arange(300, 305))
    sky[250:400] = 700.0
    sky[300:305] = 30000.0
    out_shoulder = _hysteretic_glare_mask(sky, np.zeros(n), near_gap, sat_val=7.5e4, p05_sky=200.0)
    assert np.array_equal(np.flatnonzero(out_shoulder), np.arange(250, 400))


def _ensemble(
    rng: np.random.Generator, *, noise: float, nan_frac: float, n_cad: int = 500
) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n_cad)
    trends = np.vstack([np.sin(2 * np.pi * 1.3 * t), 5.0 * ((t - 0.5) ** 2 - 1.0 / 12.0)])
    amps = rng.normal(0.0, 0.01, size=(30, 2))
    stars = 1.0 + amps @ trends + noise * rng.standard_normal((30, n_cad))
    stars *= rng.uniform(1e3, 1e5, (30, 1))
    stars[rng.random(stars.shape) < nan_frac] = np.nan
    return stars, trends


def _span_residuals(basis: np.ndarray, trends: np.ndarray) -> list[float]:
    """Norm of each unit trend left over after projecting onto span{1, V_1, ..., V_K}."""
    design = np.column_stack([np.ones(basis.shape[1]), basis.T])  # cotrending always fits an offset
    out = []
    for trend in trends:
        unit = trend / np.linalg.norm(trend)
        out.append(float(np.linalg.norm(unit - design @ np.linalg.lstsq(design, unit, rcond=None)[0])))
    return out


def test_build_ensemble_cbvs_returns_orthonormal_basis_spanning_common_trends() -> None:
    stars, trends = _ensemble(np.random.default_rng(42), noise=0.0, nan_frac=0.0)
    basis = build_ensemble_cbvs(stars, n_components=2)
    assert basis.shape == (2, stars.shape[1]) and basis.dtype == np.float64
    assert np.allclose(basis @ basis.T, np.eye(2), atol=1e-10)
    assert max(_span_residuals(basis, trends)) < 1e-8  # Noise-free rank-2 ensemble: exact span
    # Photon noise and 1% missing cadences (median-imputed) only perturb the span slightly
    stars_n, _ = _ensemble(np.random.default_rng(42), noise=2e-4, nan_frac=0.01)
    assert max(_span_residuals(build_ensemble_cbvs(stars_n, n_components=2), trends)) < 0.06
    assert build_ensemble_cbvs(stars_n[:1], n_components=4).shape[0] == 1  # Rank-limited


def _cbv_hdul(n: int, header_type: bool) -> fits.HDUList:
    cad = np.arange(1000, 1000 + n, dtype=np.int32)
    vec = np.vstack([np.sin(np.arange(n) / 10.0), np.cos(np.arange(n) / 7.0), np.linspace(-1, 1, n)])
    gap = np.zeros(n, dtype=np.int16)
    gap[5] = 1
    cols = [
        fits.Column(name="TIME", format="D", array=2000.0 + np.arange(n) * (2.0 / 1440.0)),
        fits.Column(name="CADENCENO", format="J", array=cad),
        fits.Column(name="GAP", format="I", array=gap),
        *[fits.Column(name=f"VECTOR_{k + 1}", format="D", array=vec[k]) for k in range(3)],
    ]
    spike = fits.BinTableHDU.from_columns(cols, name="CBV.SPIKE.1.1")
    single = fits.BinTableHDU.from_columns(cols, name="CBV.SINGLE-SCALE.1.1")
    if header_type:
        spike.header["CBV_TYPE"], single.header["CBV_TYPE"] = "Spike", "SingleScale"
    return fits.HDUList([fits.PrimaryHDU(), spike, single])


@pytest.mark.parametrize("header_type", [True, False])
def test_load_tess_spoc_cbvs_aligns_by_cadence_and_time(header_type: bool) -> None:
    hdul = _cbv_hdul(50, header_type)
    vec1 = np.asarray(hdul[2].data["VECTOR_1"])
    target_cad = np.array([1003, 1005, 1010, 9999, 1049])
    out = load_tess_spoc_cbvs(hdul, cadenceno=target_cad, n_components=2)
    assert out.shape == (2, 5)
    assert out[0, 0] == pytest.approx(vec1[3]) and out[0, 2] == pytest.approx(vec1[10])
    assert np.all(np.isnan(out[:, 1])) and np.all(np.isnan(out[:, 3]))  # GAP and unmatched
    t_tgt = 2000.0 + np.array([10.2, 20.6, 80.0]) * (2.0 / 1440.0)
    with pytest.warns(UserWarning, match="time_btjd alone"):
        out_t = load_tess_spoc_cbvs(hdul, time_btjd=t_tgt, n_components=5)
    assert out_t.shape == (3, 3) and out_t[0, 0] == pytest.approx(vec1[10])
    assert out_t[0, 1] == pytest.approx(vec1[21]) and np.all(np.isnan(out_t[:, 2]))
    with pytest.raises(ValueError, match="CBV_TYPE"):
        load_tess_spoc_cbvs(hdul, cbv_type="MultiScale")


def test_load_tess_spoc_cbvs_needs_cadence_numbers_across_the_two_clocks() -> None:
    """A light curve's barycentric TIME is not the CBV file's spacecraft TIME."""
    hdul = _cbv_hdul(50, header_type=True)
    vec1 = np.asarray(hdul[2].data["VECTOR_1"], dtype=np.float64)
    rows = np.arange(10, 40)
    cad = 1000 + rows
    t_barycentric = np.asarray(hdul[2].data["TIME"], dtype=np.float64)[rows] + 272.0 / 86400.0
    with pytest.warns(UserWarning, match="time_btjd alone") as caught:
        by_time = load_tess_spoc_cbvs(hdul, time_btjd=t_barycentric, n_components=1)
    assert caught[0].filename == __file__  # the warning points at the caller's line
    assert np.array_equal(by_time[0], vec1[rows + 2])  # two 2-minute cadences late
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        by_number = load_tess_spoc_cbvs(
            hdul, cadenceno=cad, time_btjd=t_barycentric, n_components=1
        )
    assert np.array_equal(by_number[0], vec1[rows])


def test_cotrend_lightcurve_recovers_systematics_and_preserves_eclipses() -> None:
    """Sigma clipping keeps Algol-like eclipses and a flare out of the CBV fit."""
    rng = np.random.default_rng(1667)
    n = 2000
    t = np.linspace(0.0, 10.0, n)
    v1, v2 = np.sin(2 * np.pi * t / 7.3), (t - 5.0) / 5.0
    cbvs = np.vstack([v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2)])
    true_beta = np.array([0.6, -0.4])
    astro = np.ones(n)
    for t0 in (1.5, 4.37, 7.24):
        astro[np.abs(t - t0) < 0.12] = 0.3  # deep eclipses
    astro[1200:1206] += 0.5  # flare
    rel = astro + cbvs.T @ true_beta + rng.normal(0.0, 5e-4, n)
    lc = lk.LightCurve(time=t, flux=5.0e4 * rel, flux_err=np.full(n, 25.0))
    lc["inlier_mask"] = np.ones(n, dtype=bool)

    out = cotrend_lightcurve(lc, cbvs)
    # Coefficients are in units of the median-normalized flux
    beta_phys = np.asarray(out.meta["CBV_COEFFS"]) * float(np.nanmedian(lc.flux.value)) / 5.0e4
    assert np.allclose(beta_phys, true_beta, atol=2e-3)
    assert out.meta["CBV_NCOMP"] == 2
    assert np.allclose(out["raw_flux"].value, lc.flux.value)
    resid = out.flux.value / 5.0e4 - astro
    assert float(np.std(resid - np.median(resid))) < 1.5e-3  # Systematic removed
    assert float(np.nanmedian(out.flux.value)) == pytest.approx(float(np.nanmedian(lc.flux.value)), rel=5e-3)
    with pytest.raises(ValueError, match="does not match"):
        cotrend_lightcurve(lc, cbvs[:, :10])


def test_cotrend_inlier_mask_exclusions_never_reenter_the_fit() -> None:
    """Excluding cadences via ``inlier_mask`` gives the same fit as deleting them."""
    rng = np.random.default_rng(904)
    n = 2000
    t = np.linspace(0.0, 10.0, n)
    v1, v2 = np.sin(2 * np.pi * t / 7.3), (t - 5.0) / 5.0
    cbvs = np.vstack([v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2)])
    rel = 1.0 + cbvs.T @ np.array([0.4, -0.25]) + rng.normal(0.0, 5e-4, n)
    rel[600:900] += 1.2e-3  # a 2.4-sigma bump: excluded by the user, too small to clip
    flux = 3.0e4 * rel
    keep = np.ones(n, dtype=bool)
    keep[600:900] = False

    lc_mask = lk.LightCurve(time=t, flux=flux, flux_err=np.full(n, 15.0))
    lc_mask["inlier_mask"] = keep
    lc_del = lk.LightCurve(time=t, flux=np.where(keep, flux, np.nan), flux_err=np.full(n, 15.0))
    out_mask, out_del = cotrend_lightcurve(lc_mask, cbvs), cotrend_lightcurve(lc_del, cbvs)
    beta_mask = np.asarray(out_mask.meta["CBV_COEFFS"]) * float(np.median(flux))
    beta_del = np.asarray(out_del.meta["CBV_COEFFS"]) * float(np.nanmedian(lc_del.flux.value))
    assert np.allclose(beta_mask, beta_del, rtol=1e-9, atol=0.0)


def test_spoc_2min_cbvs_cotrend_20s_lightcurve_via_time_fallback() -> None:
    """A 2-min CBV table matches no 20-s cadence numbers, so ``time_btjd`` interpolation is used."""
    hdul = _cbv_hdul(50, header_type=True)
    t_cbv = np.asarray(hdul[2].data["TIME"], dtype=np.float64)
    vecs = np.vstack([np.asarray(hdul[2].data[f"VECTOR_{k}"], dtype=np.float64) for k in (1, 2, 3)])
    t20 = 2000.0 + np.arange(49 * 6 + 1) * (20.0 / 86400.0)
    cad20 = 900_000 + np.arange(t20.size)

    assert np.all(np.isnan(load_tess_spoc_cbvs(hdul, cadenceno=cad20, n_components=3)))  # no time
    cbv20 = load_tess_spoc_cbvs(hdul, cadenceno=cad20, time_btjd=t20, n_components=3)
    assert cbv20.shape == (3, t20.size)
    gap = (t20 > t_cbv[4]) & (t20 < t_cbv[6])  # CBV cadence 5 is flagged GAP
    assert np.all(np.isnan(cbv20[:, gap])) and np.all(np.isfinite(cbv20[:, ~gap]))
    for k in range(3):
        assert np.allclose(cbv20[k, ~gap], np.interp(t20[~gap], t_cbv, vecs[k]), atol=1e-12)

    rng = np.random.default_rng(615)
    truth = 1.0 + 0.02 * np.nan_to_num(cbv20[0]) - 0.015 * np.nan_to_num(cbv20[1])
    flux = 8.0e4 * (truth + rng.normal(0.0, 1e-4, t20.size))
    lc = lk.LightCurve(time=t20, flux=flux, flux_err=np.full(t20.size, 8.0))
    out = cotrend_lightcurve(lc, cbv20)
    corrected = np.asarray(out.flux.value, dtype=np.float64)
    assert np.all(np.isfinite(corrected))  # CBV gap cadences are left uncorrected, not NaN
    assert np.array_equal(corrected[gap], flux[gap]) and out.meta["CBV_NGAP"] == int(np.sum(gap))
    resid = corrected[~gap] / np.median(corrected[~gap]) - 1.0
    assert float(np.std(resid)) < 2e-4  # 0.02 and 0.015 CBV trends reduced to the 1e-4 noise
