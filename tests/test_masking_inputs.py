"""How ``build_halo_masks`` and its helpers read their inputs, including odd ones."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS

import halophot
from halophot._warn import warn_user
from halophot.catalogue import Stars, add_gaia, sky_position
from halophot.config import MaskConfig
from halophot.cosmic_rays import cosmic_ray_cadences
from halophot.masking import build_halo_masks
from halophot.observation import Cube, Observation, exposure_seconds
from halophot.variability import read_gaia_sources

NAN_COORD = SkyCoord(ra=np.nan * u.deg, dec=np.nan * u.deg)


def _flux() -> np.ndarray:
    """200 cadences of a 12 by 12 stamp with a smooth star in the middle."""
    row, col = np.mgrid[:12, :12]
    star = 2.0e4 / (1.0 + np.hypot(row - 5.5, col - 5.5) ** 2)
    noise = np.random.default_rng(1).normal(0.0, 1.0, (200, 12, 12))
    return star + 50.0 + noise


def _wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [100.0, 20.0]
    wcs.wcs.crpix = [6.0, 6.0]
    wcs.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
    return wcs


def _stars(col: list[float], row: list[float]) -> Stars:
    """Catalogue stars at these pixels, as ``find_stars`` returns them."""
    sky = _wcs().pixel_to_world(np.array(col), np.array(row))
    n = len(col)
    return Stars(
        col=np.array(col, dtype=float),
        row=np.array(row, dtype=float),
        ra=np.atleast_1d(sky.ra.deg),
        dec=np.atleast_1d(sky.dec.deg),
        mag=np.full(n, 10.0),
        blend_distance=np.full(n, np.inf),
    )


def _gaia(col: float, row: float) -> Table:
    """One Gaia star, at this pixel."""
    sky = _wcs().pixel_to_world(col, row)
    return Table(
        {
            "ra": [float(sky.ra.deg)],
            "dec": [float(sky.dec.deg)],
            "phot_g_mean_mag": [9.0],
            "bp_rp": [1.0],
            "phot_variable_flag": ["NOT_AVAILABLE"],
        }
    )


def _add(stars: Stars, target: SkyCoord | None) -> Stars:
    config = MaskConfig(gaia_table=_gaia(5.0, 8.0), gaia_mag_limit=16.0)
    return add_gaia(stars, _wcs(), config, target=target, obs_time=None)


# ------------------------------------------------------------------ options


def test_a_keyword_wins_over_config() -> None:
    config = MaskConfig(halo_fraction=None, minflux=None)
    flux = _flux()
    kept = build_halo_masks(flux, config=config).pixel_mask
    cut = build_halo_masks(flux, config=config, minflux=500.0).pixel_mask
    assert cut.sum() < kept.sum()


@pytest.mark.parametrize(
    "option",
    [{"contaminant_rule": "nonsense"}, {"dilution_limit": -1.0}, {"halo_fraction": -0.1}],
)
def test_a_wrong_option_fails_when_the_config_is_built(option: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(option))):
        MaskConfig(**option)


def test_the_aperture_in_config_is_used() -> None:
    aperture = np.zeros((12, 12), dtype=bool)
    aperture[:, :6] = True
    config = MaskConfig(halo_fraction=None, aperture_mask=aperture)
    from_config = build_halo_masks(_flux(), config=config)
    from_argument = build_halo_masks(_flux(), halo_fraction=None, aperture_mask=aperture)
    assert not np.any(from_config.pixel_mask[:, 6:])
    np.testing.assert_array_equal(from_config.pixel_mask, from_argument.pixel_mask)


def test_a_named_aperture_needs_a_target_pixel_file() -> None:
    config = MaskConfig(halo_fraction=None, aperture_mask="pipeline")
    with pytest.raises(ValueError, match="needs a TargetPixelFile"):
        build_halo_masks(_flux(), config=config)


# ------------------------------------------------------------------ positions and stars


@pytest.mark.parametrize("coord", [None, (np.nan, np.nan), (100.0, np.nan), NAN_COORD])
def test_a_position_that_is_not_finite_is_unknown(coord) -> None:
    assert sky_position(coord) is None


def test_an_unknown_target_position_keeps_the_added_gaia_stars() -> None:
    stars = _stars([1.0, 10.0], [1.0, 10.0])
    assert _add(stars, sky_position((100.0, 20.0))).col.size == 3
    assert _add(stars, sky_position(NAN_COORD)).col.size == 3


def test_gaia_stars_are_not_added_without_catalogue_stars_on_the_stamp() -> None:
    assert _add(_stars([], []), None).col.size == 0
    off_grid = _stars([1.0], [1.0])
    off_grid.col[:] = np.nan
    assert _add(off_grid, None).col.size == 1


def test_star_tables_join_when_optional_fields_are_missing() -> None:
    joined = _stars([1.0], [1.0]).join(_stars([2.0, 3.0], [2.0, 3.0]))
    np.testing.assert_array_equal(joined.col, [1.0, 2.0, 3.0])
    assert joined.variability is None and joined.label is None
    with pytest.raises(ValueError, match="variability"):
        joined.join(_add(_stars([1.0], [1.0]), None))


@pytest.mark.parametrize(("present", "moved"), [("pmra", "ra"), ("pmdec", "dec")])
def test_one_missing_proper_motion_column_counts_as_zero(present: str, moved: str) -> None:
    table = _gaia(5.0, 8.0)
    table[present] = [3600.0]  # mas per year
    start = read_gaia_sources(table)
    later = read_gaia_sources(table, epoch_jyear=2026.0)
    fixed = "dec" if moved == "ra" else "ra"
    assert getattr(later, moved)[0] > getattr(start, moved)[0]
    assert getattr(later, fixed)[0] == getattr(start, fixed)[0]


# ------------------------------------------------------------------ smaller helpers


@pytest.mark.parametrize("dt_days", [None, 0.0, -1.0, np.nan, np.inf])
def test_an_impossible_exposure_time_is_unknown(dt_days: float | None) -> None:
    assert exposure_seconds(dt_days, default=120.0) == 120.0


def test_no_pixels_means_no_cosmic_rays() -> None:
    nothing = np.zeros(0, dtype=int)
    obs = Observation(
        flux=Cube(_flux()),
        background=None,
        background_subtracted=True,
        pixel_quality=np.zeros((12, 12), dtype=np.uint16),
        dt_days=20.0 / 86400.0,
    )
    assert not np.any(cosmic_ray_cadences(obs, np.arange(200), nothing, nothing))


def test_warnings_point_outside_the_package() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_user("look here")
    assert Path(caught[0].filename).parent != Path(halophot.__file__).parent
