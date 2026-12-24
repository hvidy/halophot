"""What a new user meets: clear refusals, a saved file with cadence numbers, no stray warnings."""

from __future__ import annotations

import warnings
from pathlib import Path

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits

import halophot
from halophot.cli import main
from halophot.halo_tools import halo_tpf, halo_tpf_tess
from halophot.optimise import HaloFitResult, check_names, warn_if_not_converged
from test_halo_tools import _write_synthetic_tess_tpf

K2_TPF = Path(__file__).resolve().parents[1] / "data" / "ktwo205897543-c03_lpd-targ.fits.gz"


@pytest.fixture
def tpf(tmp_path: Path) -> lk.TessTargetPixelFile:
    path = tmp_path / "tess_tp.fits"
    _write_synthetic_tess_tpf(path)
    with fits.open(path, mode="update") as hdul:  # values that nothing would make up
        hdul[1].data["CADENCENO"] += 5000
        hdul[1].data["QUALITY"][3] = 64  # a flag that is kept
        hdul[1].data["QUALITY"][7] = 1  # a flag whose cadence is left out
    return lk.read(path, quality_bitmask="none")


def test_several_files_are_refused_before_they_are_read(tpf) -> None:
    collection = lk.TargetPixelFileCollection([tpf, tpf])
    paths = ["a_tp.fits", "b_tp.fits"]
    for several in (collection, lk.SearchResult(), [tpf, tpf], paths, (Path(paths[0]),)):
        with pytest.raises(TypeError, match=r"collection\[0\]"):
            halophot.extract_halo_lightcurve(several)
    with pytest.raises(TypeError, match="got dict"):
        halophot.extract_halo_lightcurve({"flux": 1.0})
    light_curve = lk.LightCurve(time=[1.0, 2.0], flux=[1.0, 1.0])
    with pytest.raises(TypeError, match="search_targetpixelfile"):
        halophot.extract_halo_lightcurve(light_curve)


@pytest.mark.parametrize("legacy", [halo_tpf, halo_tpf_tess])
def test_legacy_class_names_the_function_for_an_open_file(tpf, legacy) -> None:
    with pytest.warns(DeprecationWarning), pytest.raises(TypeError, match="extract_halo_light"):
        legacy(tpf)


def test_quality_bitmask_says_where_it_belongs() -> None:
    with pytest.raises(TypeError, match=r"lk\.read\(path, quality_bitmask"):
        check_names("extract_halo_lightcurve", ["quality_bitmask"], {"sigclip"})


def test_solver_warning_says_what_to_do() -> None:
    fit = HaloFitResult.__new__(HaloFitResult)
    for name, value in (("pass1", None), ("exit_reason", "maxiter"), ("n_steps", 2000)):
        object.__setattr__(fit, name, value)
    object.__setattr__(fit, "weights", np.ones(3))
    with pytest.warns(RuntimeWarning, match=r"maxiter=5000.*https://github\.com/hvidy"):
        warn_if_not_converged(fit)


def test_saved_light_curve_keeps_cadence_numbers_and_quality(tpf, tmp_path: Path) -> None:
    lc = halophot.extract_halo_lightcurve(tpf, sky_level=10.0, maxiter=20)
    lc.to_fits(tmp_path / "lc.fits")
    saved = lk.read(tmp_path / "lc.fits", quality_bitmask="none")
    np.testing.assert_array_equal(saved.cadenceno, tpf.cadenceno)
    np.testing.assert_array_equal(saved.quality, tpf.quality)


def test_k2_plot_and_save_are_free_of_stray_warnings(tmp_path: Path) -> None:
    k2 = lk.read(K2_TPF)[:200]
    lc = halophot.extract_halo_lightcurve(k2, maxiter=20)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plt.close(halophot.plot_diagnostics(lc, k2))
        lc.to_fits(tmp_path / "lc.fits")
    messages = [f"{w.category.__name__}: {w.message}" for w in caught]
    assert not [m for m in messages if "All-NaN" in m or "TimeDelta" in m], messages


def test_command_line_refuses_k2_superpixels_in_one_line(tmp_path: Path, capsys) -> None:
    options = ["--hlsp-fits", "--superpixels", "contained", "--save-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        main([str(K2_TPF), *options])
    error = capsys.readouterr().err.strip().splitlines()[-1]
    assert error.startswith("halo: error: superpixels='contained' is only supported for TESS")
