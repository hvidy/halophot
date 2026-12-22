import functools
import warnings
from typing import Any, NamedTuple

import astropy.table
import jax
import jax.numpy as jnp
import lightkurve
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.table import Table
from astropy.time import Time
from astropy.timeseries import LombScargle
from astropy.units import Quantity
from lightkurve.utils import KeplerQualityFlags, TessQualityFlags
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d as gaussfilt
from scipy.signal import savgol_filter
from tqdm import tqdm

from . import halo_objectives as objectives
from ._contract import (
    BkgCovariance,
    PixelQuality,
    infer_bkg_poly_order,
    read_bkg_covariance,
    read_bkgsub_state,
    read_pixel_quality,
    read_smear_err,
)
from ._precision import in_float64
from .lbfgs import _run_simplex_lbfgs_loop
from .lightcurve import compute_coherent_flux_err
from .masking import remove_stars as remove_stars
from .optimise import _compute_diag_scale
from .simplex import initial_logits, logits_to_weights

"""-----------------------------------------------------------------
halo_tools.py

In this package we include all the functions that are necessary for
halo photometry in Python.

-----------------------------------------------------------------"""

# Exact conversion factor from cycles per day (d^-1) to microhertz (uHz).
DAY_TO_MUHZ: float = 1e6 / 86400.0

simbadgreek = [
    "alf",
    "bet",
    "gam",
    "del",
    "eps",
    "zet",
    "eta",
    "tet",
    "iot",
    "kap",
    "lam",
    "mu",
    "nu",
    "ksi",
    "omi",
    "pi",
    "rho",
    "sig",
    "tau",
    "ups",
    "phi",
    "khi",
    "psi",
    "ome",
]
latexgreek = [
    "\\alpha",
    "\\beta",
    "\\gamma",
    "\\delta",
    "\\epsilon",
    "\\zeta",
    "\\eta",
    "\\theta",
    "\\iota",
    "\\kappa",
    "\\lambda",
    "\\mu",
    "\\nu",
    "\\xi",
    "o",
    "\\pi",
    "\\rho",
    "\\sigma",
    "\\tau",
    "\\upsilon",
    "\\phi",
    "\\chi",
    "\\psi",
    "\\omega",
]


def translate_greek(word):
    if word[0].isupper():
        return word
    else:
        for j, letter in enumerate(simbadgreek):
            if letter in word:
                word = word.replace(letter, f"${latexgreek[j]}$")
                return word
        return word


# =========================================================================
# =========================================================================


def softmax(x):
    """From https://gist.github.com/stober/1946926"""
    x_arr = np.asarray(x, dtype=np.float64)
    e_x = np.exp(x_arr - np.max(x_arr))
    out = e_x / e_x.sum()
    return out


# =========================================================================
# =========================================================================


def get_pgram(time, flux, min_p=1.0 / 24.0, max_p=20.0):
    finite = np.isfinite(flux)
    ls = LombScargle(time[finite], flux[finite], normalization="psd")

    frequency, power = ls.autopower(
        minimum_frequency=1.0 / max_p, maximum_frequency=1.0 / min_p, samples_per_peak=5
    )

    norm = np.nanstd(flux * 1e6) ** 2 / np.sum(
        power
    )  # normalize according to Parseval's theorem - same form used by Oliver Hall in lightkurve
    fs = np.mean(np.diff(frequency * DAY_TO_MUHZ))  # ppm^2/muHz

    power *= norm / fs

    spower = gaussfilt(power, 15)

    return frequency, power, spower


# =========================================================================
# =========================================================================


def print_time(t):
    if t > 3600:
        hours = int(np.floor(t / 3600))
        mins = int(np.floor(np.mod(t, 3600) / 60))
        secs = float(np.mod(t, 60))
        print(f"Time taken: {hours:d} h {mins:d} m {secs:3f} s")
    elif t > 60:
        mins = int(np.floor(np.mod(t, 3600) / 60))
        secs = float(np.mod(t, 60))
        print(f"Time taken: {mins:d} m {secs:3f} s")
    else:
        print(f"Time taken: {t:3f} s")


# =========================================================================
# =========================================================================


def read_tpf(fname):
    with fits.open(fname) as target_fits:
        data = target_fits[1].data
        tpf = np.array(data["FLUX"][:])
        t = np.array(data["TIME"][:])
        x = np.array(data["POS_CORR1"][:])
        y = np.array(data["POS_CORR2"][:])
        cad = np.array(data["CADENCENO"][:])
        quality = np.array(data["QUALITY"][:], dtype="int32")

    ts = Table({"time": t, "cadence": cad, "x": x, "y": y, "quality": quality})
    return tpf, ts


# =========================================================================
# =========================================================================


def censor_tpf(
    tpf,
    ts,
    thresh=-1,
    minflux=-100.0,
    do_quality=True,
    verbose=True,
    sub=1,
    lag=1,
    objective="tv",
    mission="kepler",
    bitmask="default",
):
    """Throw away bad pixels and bad cadences"""

    if not np.any(np.isfinite(tpf)):
        raise ValueError("No valid pixels survived censoring in censor_tpf.")
    dummy = tpf.copy()
    tsd = ts.copy()
    maxflux = np.nanmax(tpf)

    # find bad pixels

    if do_quality:
        if mission == "kepler":
            qf = KeplerQualityFlags()
            m = np.asarray(qf.create_quality_mask(ts["quality"], bitmask=bitmask), dtype=bool)
        elif mission == "tess":
            qf = TessQualityFlags()
            m = np.asarray(qf.create_quality_mask(ts["quality"], bitmask=bitmask), dtype=bool)
        else:
            m = np.asarray(ts["quality"] == 0, dtype=bool)  # get bad quality
    else:
        m = np.ones(len(ts["quality"]), dtype=bool)

    # Preserve negative background-subtracted noise excursions above minflux.
    if not np.any(m):
        raise ValueError("No valid cadences survived quality filtering in censor_tpf.")

    if thresh >= 0:
        valid_sat = np.any(np.isfinite(dummy[m, :, :]), axis=0)
        sat_raw = np.zeros(dummy.shape[1:], dtype=bool)
        if np.any(valid_sat):
            sat_raw[valid_sat] = np.nanmax(dummy[m][:, valid_sat], axis=0) > (thresh * maxflux)
        saturated = ndimage.binary_dilation(
            sat_raw,
            structure=np.ones((3, 1), dtype=bool),
        )
        dummy[:, saturated] = np.nan
        n_sat = int(np.sum(saturated))
        if verbose:
            print(f"{n_sat:d} saturated pixels")

    # automatic saturation threshold
    # TODO: does not have binary dilation mask implemented
    if thresh < 0:
        nstart = max(0, np.sum(np.nanmedian(dummy[m, :, :], axis=0) > 7e4) - 20)
        nfinish = np.sum(np.nanmedian(dummy[m, :, :], axis=0) > 5e4)
        if verbose:
            print(
                f"Searching for number of saturated pixels to cut between {int(nstart):d} and {int(nfinish):d}"
            )
        stds = []
        threshs = np.arange(nstart, nfinish)
        if len(threshs) == 0:
            pix = 0
        else:
            for thr in tqdm(threshs, desc="thresholds"):
                med_img = np.nanmedian(dummy[m, :, :], axis=0)
                saturated = np.unravel_index((-med_img).argsort(axis=None)[:thr], med_img.shape)
                dummy2 = dummy.copy()
                dummy2[:, saturated[0], saturated[1]] = np.nan
                pf, ts_iter, weights, weightmap, pixels_sub = do_lc(
                    dummy2,
                    tsd,
                    (None, None),
                    sub,
                    maxiter=101,
                    w_init=None,
                    random_init=False,
                    thresh=1.0,
                    minflux=-100,
                    analytic=True,
                    sigclip=False,
                    verbose=False,
                    lag=lag,
                    objective=objective,
                    mission=mission,
                    bitmask=bitmask,
                )
                fl = ts_iter["corr_flux"]
                fs = fl[~np.isnan(fl)] / np.nanmedian(fl)
                win_sg = int(np.floor(len(fs) / 8) * 2 - 1)
                max_odd = len(fs) if len(fs) % 2 == 1 else (len(fs) - 1)
                win_sg = max(3, min(win_sg, max_odd))
                if len(fs) >= 3 and win_sg >= 3:
                    sfs = savgol_filter(fs, win_sg, min(3, win_sg - 1))
                    stds.append(np.std(fs / sfs))
                else:
                    stds.append(float(np.std(fs)) if len(fs) > 0 else np.inf)
            stds = np.asarray(stds)
            d1 = np.r_[0, stds[1:] - stds[:-1]]
            d2 = np.r_[0, stds[2:] - 2 * stds[1:-1] + stds[:-2], 0]
            i1 = []
            for cut in [3, 2, 1, 0]:  # no while loop!!
                ind = (
                    (stds > cut * stds[0])
                    & (d1 > 0)
                    & np.r_[True, d2[1:] < d2[:-1]]
                    & np.r_[d2[:-1] < d2[1:], True]
                    & (d2 < 0)
                )
                i1 = np.arange(len(ind))[ind]
                if len(i1) != 0:
                    break

            if len(i1) == 0:
                pix = int(threshs[0])
            else:
                if len(i1) > 3:
                    i1 = i1[i1.argsort(axis=None)][0:3]

                if threshs[i1[np.argmax(d1[i1])]] == threshs[i1[np.argmin(d2[i1])]]:
                    pix = threshs[i1[np.argmax(d1[i1])]]
                else:
                    p1 = i1[np.argmax(d1[i1])]
                    p2 = i1[np.argmin(d2[i1])]
                    if abs(d1[p1] - d1[p2]) > abs(d2[p1] - d2[p2]):
                        pix = threshs[p1]
                    else:
                        pix = threshs[p2]
        if verbose:
            print(f"Finished optimization: {int(pix):d} saturated pixels")
        max_img = np.nanmax(dummy[m, :, :], axis=0)
        saturated = np.unravel_index((-max_img).argsort(axis=None)[:pix], max_img.shape)
        dummy[:, saturated[0], saturated[1]] = np.nan
        n_sat = int(len(saturated[0]))

    valid_pix = np.any(np.isfinite(dummy[m, :, :]), axis=0)
    no_flux = np.zeros(dummy.shape[1:], dtype=bool)
    if np.any(valid_pix):
        no_flux[valid_pix] = np.nanmin(dummy[m][:, valid_pix], axis=0) < minflux
    dummy[:, no_flux] = np.nan

    xc, yc = np.nanmedian(ts["x"][m]), np.nanmedian(ts["y"][m])

    if np.sum(np.isfinite(ts["x"])) >= 0.8 * tsd["x"][m].shape[0]:
        rr = np.sqrt((tsd["x"][m] - xc) ** 2 + (tsd["y"][m] - yc) ** 2)
        goodpos = (rr < 5) * np.isfinite(tsd["x"][m]) * np.isfinite(tsd["y"][m])
        m[np.flatnonzero(m)[~goodpos]] = False
        if np.sum(~goodpos) > 0:
            if verbose:
                print(f"Throwing out {int(np.sum(~goodpos)):d} bad cadences")

    # then pick only pixels which are mostly good

    n_good_cad = dummy[m, :, :].shape[0]
    if n_good_cad == 0:
        raise ValueError("No valid cadences survived quality and centroid filtering in censor_tpf.")
    pixels = np.reshape(dummy[m, :, :].T, (tpf.shape[1] * tpf.shape[2], n_good_cad))
    indic = np.sum(np.isfinite(pixels), axis=1)
    min_valid = min(60, (n_good_cad - 1) // 2)
    keep_pix = indic > min_valid
    if not np.any(keep_pix):
        raise ValueError("No valid pixels survived censoring in censor_tpf.")
    pixels = pixels[keep_pix, :]

    good_cols = np.all(np.isfinite(pixels), axis=0)
    if not np.any(good_cols):
        raise ValueError("No cadences with all-finite surviving pixels remained in censor_tpf.")
    m[np.flatnonzero(m)[~good_cols]] = False
    tsd = ts[m]
    pixels = pixels[:, good_cols]

    # this should get all the nans but if not just set them to 0

    pixels[~np.isfinite(pixels)] = 0

    return pixels, tsd, m, np.where(keep_pix), n_sat


# =========================================================================
# =========================================================================


def get_slice(tpf, ts, start, stop):
    return tpf[start:stop, :, :], ts[start:stop]


# =========================================================================
# =========================================================================


def get_annulus(tpf, rmin, rmax):
    xs, ys = np.arange(tpf.shape[2]) - tpf.shape[2] / 2.0, np.arange(tpf.shape[1]) - tpf.shape[1] / 2.0
    xx, yy = np.meshgrid(xs, ys)
    rr = np.sqrt(xx**2 + yy**2)
    mask = (rr > rmax) + (rr < rmin)
    tpf[:, mask] = np.nan
    return tpf


# =========================================================================
# =========================================================================


def stitch(tslist):
    newts = tslist[0].copy()
    newts["corr_flux"] /= np.nanmedian(tslist[0]["corr_flux"])
    for tsj in tslist[1:]:
        tsj_copy = tsj.copy()
        tsj_copy["corr_flux"] /= np.nanmedian(tsj_copy["corr_flux"])
        newts = astropy.table.vstack([newts, tsj_copy])
    return newts


"""-----------------------------------------------------------------
In this section we include the actual detrending code.
-----------------------------------------------------------------"""

## it seems to be faster than using np.diff?


def diff_1(z):
    return np.sum(np.abs(z[1:] - z[:-1]))


# =========================================================================
# =========================================================================


class OptimResult(NamedTuple):
    """Optimization result pairing parameter logits with solver diagnostics."""

    params: jax.Array
    solution: dict[str, Any]


def _min_cadences_for_objective(objective: str, lag: int) -> int:
    """Return the minimum number of cadences required to evaluate ``objective`` cleanly."""
    if objective == "owl":
        return 2
    if objective == "tv_o2":
        return 2 * lag + 1
    return lag + 1


@functools.lru_cache(maxsize=32)
def _get_cached_minimiser(objective: str, lag: int):
    """Build and cache a JIT-compiled trust-capped L-BFGS runner for ``(objective, lag)``."""
    weight_callable = objectives.weight_mapping[objective]

    @jax.jit
    def _run(
        w0: jax.Array,
        pvec: jax.Array,
        d_scale: jax.Array,
        u_cold: jax.Array,
        max_steps: int,
    ):
        if objective == "owl":

            def _eval_w(w: jax.Array) -> jax.Array:
                return weight_callable(w, pvec)

        else:

            def _eval_w(w: jax.Array) -> jax.Array:
                return weight_callable(w, lag, pvec)

        u_start = w0 - jnp.mean(w0)
        p_bar = jnp.mean(pvec, axis=1)
        p_rms = jnp.sqrt(jnp.mean(jnp.square(pvec), axis=1))
        u_final, _, v0, best_v, conv, n_steps = _run_simplex_lbfgs_loop(
            _eval_w,
            u_start,
            d_scale,
            max_steps,
            1e-7,
            1e-12,
            p_bar=p_bar,
            p_rms=p_rms,
            u_ref=u_cold,
        )
        return u_final, v0, best_v, conv, n_steps

    return _run


@in_float64
def jax_func(pixelvector_jax, w_init, objective, maxiter, lag):
    """Solve a halo photometry objective function using trust-capped L-BFGS in float64."""
    if objective not in objectives.mapping:
        valid = ", ".join(sorted(objectives.mapping))
        raise ValueError(f"Unknown objective {objective!r}; expected one of: {valid}")

    if isinstance(maxiter, bool) or int(maxiter) < 1:
        raise ValueError(f"maxiter must be an integer >= 1, got {maxiter!r}.")
    maxiter_int = int(maxiter)

    if isinstance(lag, bool) or int(lag) < 1:
        raise ValueError(f"lag must be an integer >= 1, got {lag!r}.")
    lag_int = int(lag)

    pvec_np = np.asarray(pixelvector_jax, dtype=np.float64)
    if pvec_np.ndim != 2:
        raise ValueError(f"pixelvector_jax must be 2D (npix, n_cad), got shape {pvec_np.shape}.")
    npix, n_cad = pvec_np.shape
    if npix < 1:
        raise ValueError(f"pixelvector_jax must contain at least 1 pixel, got npix={npix}.")
    min_cad = _min_cadences_for_objective(objective, lag_int)
    if n_cad < min_cad:
        raise ValueError(
            f"Objective {objective!r} with lag={lag_int} requires at least {min_cad} cadences, "
            f"got n_cad={n_cad}."
        )
    if not np.all(np.isfinite(pvec_np)):
        raise ValueError("pixelvector_jax contains non-finite values.")
    if not np.any(np.abs(pvec_np) > 1e-30):
        raise ValueError("pixelvector_jax has zero flux (non-finite normalized objective).")

    pvec = jnp.asarray(pvec_np, dtype=jnp.float64)
    w0 = jnp.asarray(w_init, dtype=jnp.float64)
    if w0.shape != (npix,):
        raise ValueError(f"w_init shape {w0.shape} does not match (npix,) = ({npix},).")
    if not bool(jnp.all(jnp.isfinite(w0))):
        raise ValueError("w_init contains non-finite values.")

    p_bar_np = np.mean(pvec_np, axis=1)
    u_ref = initial_logits(p_bar_np, w_init=None)
    if npix > 1:
        w_ref_np = np.asarray(logits_to_weights(u_ref), dtype=np.float64)
        step_len = max(n_cad - lag_int, 0)
        step_mask_np = np.ones(step_len, dtype=bool)
        d_scale = jnp.asarray(
            _compute_diag_scale(w_ref_np, pvec_np, step_mask_np, lag_int),
            dtype=jnp.float64,
        )
    else:
        d_scale = jnp.ones(1, dtype=jnp.float64)

    runner = _get_cached_minimiser(objective, lag_int)
    best_logits, loss_init, final_loss, converged, n_steps = runner(
        w0, pvec, d_scale, u_ref, maxiter_int
    )
    if not bool(jnp.all(jnp.isfinite(best_logits))) or not bool(jnp.isfinite(final_loss)):
        raise ValueError(
            f"Optimization for objective={objective!r} produced a non-finite solution or loss."
        )
    sol_info = {
        "loss_init": float(loss_init),
        "loss_final": float(final_loss),
        "converged": bool(converged),
        "n_steps": int(n_steps),
    }
    return OptimResult(params=best_logits, solution=sol_info)


@in_float64
def tv_tpf(
    pixelvector,
    w_init=None,
    maxiter=101,
    analytic=False,
    sigclip=False,
    verbose=True,
    lag=1,
    objective="tv",
):
    """
    This is the main function here - once you have loaded the data, pass it to this
    to do a TV-min light curve. Implemented in JAX.

    Keywords

    maxiter: int
        Number of iterations to optimize. 101 is default & usually sufficient.
    w_init: None or array-like.
        Initialize weights with a particular simplex weight vector - useful if you have
        already run TV-min and want to update, but otherwise set to None
        and it will have default uniform initialization.
    random_init: Boolean
        If False, and w_init is None, it will initialize with uniform weights; if True, it
        will initialize with random weights. False is usually better.
    thresh: float
        A float greater than 0. Pixels less than this fraction of the maximum
        flux at any pixel will be masked out - this is to deal with saturation.
        Because halo is usually intended for saturated stars, the default is 0.8,
        to deal with saturated pixels. If your star is not saturated, set this
        greater than 1.0.
    analytic: Boolean
        If True, it will optimize the TV with JAX analytic derivatives, which is
        several orders of magnitude faster than with numerical derivatives. This is
        by default True but you can run it numerically with False if you prefer.
    sigclip: Boolean
        If True, it will iteratively run the TV-min algorithm clipping outliers.
        Use this for data with a lot of outliers, but by default it is set False.
    """
    del analytic  # JAX reverse-mode AD is always used.

    pixelvector_np = np.asarray(pixelvector, dtype=np.float64)
    if pixelvector_np.ndim != 2 or pixelvector_np.shape[0] < 1:
        raise ValueError(
            f"pixelvector must be 2D (npix, n_cad) with npix >= 1, got shape {pixelvector_np.shape}."
        )
    npix = pixelvector_np.shape[0]

    if w_init is None:
        logits_init = initial_logits(np.mean(pixelvector_np, axis=1), w_init=None)
    else:
        w_arr = jnp.asarray(w_init, dtype=jnp.float64)
        if w_arr.shape != (npix,):
            raise ValueError(f"w_init shape {w_arr.shape} does not match (npix,) = ({npix},).")
        if not bool(jnp.all(jnp.isfinite(w_arr))) or bool(jnp.any(w_arr < 0.0)):
            raise ValueError("w_init simplex weights must be finite and non-negative.")
        w_sum = jnp.sum(w_arr)
        if not bool(w_sum > 0.0):
            raise ValueError("w_init simplex weights must have strictly positive sum.")
        w_norm = w_arr / w_sum
        logits_init = jnp.log(jnp.maximum(w_norm, jnp.finfo(jnp.float64).tiny))

    if verbose:
        print("Using Analytic Derivatives")

    pixelvector_jax = jnp.asarray(pixelvector_np, dtype=jnp.float64)

    res = jax_func(pixelvector_jax, logits_init, objective, maxiter, lag)
    obj_params, _ = res

    w_best = np.asarray(objectives.softmax(obj_params), dtype=np.float64)

    lc_first_try = np.dot(w_best.T, pixelvector_np)

    if sigclip:
        if verbose:
            print("Sigma clipping")

        if len(lc_first_try) >= 3:
            win = min(
                51, len(lc_first_try) if len(lc_first_try) % 2 == 1 else len(lc_first_try) - 1
            )
            win = max(3, win)
            baseline = savgol_filter(lc_first_try, win, 1)
        else:
            baseline = np.nanmedian(lc_first_try)
        good = ~sigma_clip(
            lc_first_try - baseline,
            sigma_lower=10.0,
            sigma_upper=3.0,
        ).mask

        min_cad = _min_cadences_for_objective(objective, int(lag))
        if np.sum(~good) > 0 and int(np.sum(good)) >= min_cad:
            if verbose:
                print(f"Clipping {int(np.sum(~good)):d} bad points")

            pixels_masked = jnp.asarray(pixelvector_np[:, good], dtype=jnp.float64)

            res = jax_func(pixels_masked, logits_init, objective, maxiter, lag)
            tv_params, _ = res

            w_best = np.asarray(objectives.softmax(tv_params), dtype=np.float64)

        elif np.sum(~good) > 0:
            if verbose:
                print("Too few cadences remain after clipping for refit; retaining initial fit")
            good = np.isfinite(lc_first_try)
        else:
            if verbose:
                print("No outliers found, continuing")
    else:
        good = np.isfinite(lc_first_try)

    lc_opt = np.asarray(np.dot(w_best.T, pixelvector_np), dtype=np.float64).copy()
    lc_opt[~good] = np.nan
    return w_best, lc_opt, res


# =========================================================================
# =========================================================================


def do_lc(
    tpf,
    ts,
    splits,
    sub,
    maxiter=101,
    split_times=None,
    w_init=None,
    random_init=False,
    thresh=-1.0,
    minflux=-100.0,
    analytic=False,
    sigclip=False,
    verbose=True,
    lag=1,
    objective="tv",
    mission="kepler",
    bitmask="default",
):
    ### get a slice corresponding to the splits you want
    if isinstance(sub, bool) or int(sub) < 1:
        raise ValueError(f"sub must be an integer >= 1, got {sub!r}.")
    sub = int(sub)

    if split_times is not None:
        split_arr = np.sort(np.asarray(split_times, dtype=np.float64).ravel())
        if split_arr.size < 1 or not np.all(np.isfinite(split_arr)):
            raise ValueError("split_times must contain at least one finite timestamp.")
        if split_arr[0] <= np.nanmin(ts["time"]) or split_arr[-1] >= np.nanmax(ts["time"]):
            raise ValueError("All split_times must lie strictly inside the campaign time span.")
        splits = [int(np.min(np.where(ts["time"] > split))) for split in split_arr]
        if len(set(splits)) != len(splits):
            raise ValueError(f"split_times map to duplicate cadence indices {splits}.")
        if w_init is not None and np.asarray(w_init).ndim == 1:
            raise ValueError(
                "When split_times is provided, w_init must be None or a 2D (nx, ny) weightmap."
            )
        all_splits = [None, *splits, None]
        tss = []
        cad1 = []
        cad2 = []
        sat = []
        weightmap = []

        for j, low in enumerate(all_splits[:-1]):
            high = all_splits[j + 1]
            pff, tsj, weights, pmap, pixels_sub = do_lc(
                tpf,
                ts,
                (low, high),
                sub,
                maxiter=maxiter,
                split_times=None,
                w_init=w_init,
                random_init=random_init,
                thresh=thresh,
                minflux=minflux,
                analytic=analytic,
                sigclip=sigclip,
                verbose=verbose,
                lag=lag,
                objective=objective,
                mission=mission,
                bitmask=bitmask,
            )
            tss.append(tsj)
            if low is None:
                cad1.append(ts["cadence"][0])
            else:
                cad1.append(ts["cadence"][low])
            if high is None:
                cad2.append(ts["cadence"][-1])
            else:
                cad2.append(ts["cadence"][high - 1])
            sat.append(pmap["sat_pixels"])
            weightmap.append(pmap["weightmap"])
        wmap = {
            "initial_cadence": cad1,
            "final_cadence": cad2,
            "sat_pixels": sat,
            "weightmap": weightmap[0],
            "weightmaps": np.stack(weightmap, axis=0),
            "split_indices": splits,
        }
        ts = stitch(tss)

    else:
        start_idx, stop_idx, _ = slice(splits[0], splits[1]).indices(len(ts))
        if stop_idx <= start_idx:
            raise ValueError(
                f"Empty cadence slice splits={splits!r} for table of length {len(ts)}."
            )
        c1 = ts["cadence"][start_idx]
        c2 = ts["cadence"][stop_idx - 1]

        if verbose:
            if splits[0] is None and splits[1] is not None:
                print("Taking cadences from beginning to", splits[1])
            elif splits[0] is not None and splits[1] is None:
                print("Taking cadences from", splits[0], "to end")
            elif splits[0] is None and splits[1] is None:
                print("Taking cadences from beginning to end")
            else:
                print("Taking cadences from", splits[0], "to", splits[1])

        tpf, ts = get_slice(tpf, ts, splits[0], splits[1])

        ### now throw away saturated columns, nan pixels and nan cadences

        pixels, tsd, goodcad, mapping, sat = censor_tpf(
            tpf,
            ts,
            thresh=thresh,
            minflux=minflux,
            verbose=verbose,
            sub=sub,
            lag=lag,
            objective=objective,
            mission=mission,
            bitmask=bitmask,
        )
        pixelmap = np.zeros((tpf.shape[2], tpf.shape[1]))
        if verbose:
            print("Censored TPF")

        ### subsample

        pixels_sub = pixels[::sub, :]
        if pixels_sub.shape[0] < 1:
            raise ValueError("No pixels remained after subsampling.")
        if verbose:
            print(f"Subsampling by a factor of {sub:d}")

        ### now calculate the halo

        if verbose:
            print("Calculating weights")

        w_seg_init = w_init
        if w_init is not None:
            w_init_arr = np.asarray(w_init, dtype=np.float64)
            if w_init_arr.ndim == 2:
                expected_2d = (tpf.shape[2], tpf.shape[1])
                if w_init_arr.shape != expected_2d:
                    raise ValueError(
                        f"2D w_init shape {w_init_arr.shape} does not match weightmap shape "
                        f"{expected_2d}."
                    )
                active_idx = mapping[0] if sub == 1 else mapping[0][::sub]
                raw_w = w_init_arr.ravel()[active_idx]
                extracted = np.where(np.isfinite(raw_w) & (raw_w > 0.0), raw_w, 0.0)
                w_sum = float(np.sum(extracted))
                w_seg_init = extracted / w_sum if w_sum > 0.0 else None

        if random_init:
            rng = np.random.default_rng()
            u_draws = np.clip(
                rng.uniform(size=pixels_sub.shape[0]),
                np.finfo(np.float64).tiny,
                1.0 - np.finfo(np.float64).eps,
            )
            exp_draws = -np.log(u_draws)
            w_seg_init = exp_draws / np.sum(exp_draws)

        weights, opt_lc, _ = tv_tpf(
            pixels_sub,
            maxiter=maxiter,
            w_init=w_seg_init,
            analytic=analytic,
            verbose=verbose,
            sigclip=sigclip,
            lag=lag,
            objective=objective,
        )
        if verbose:
            print("Calculated weights!")

        ts["corr_flux"] = np.nan * np.ones_like(ts["x"], dtype=np.float64)
        ts["corr_flux"][goodcad] = opt_lc / np.nanmedian(opt_lc)

        if sub == 1:
            pixelmap.ravel()[mapping] = weights
        else:
            pixelmap.ravel()[mapping[0][::sub]] = weights

        wmap = {
            "initial_cadence": c1,
            "final_cadence": c2,
            "sat_pixels": sat,
            "weightmap": pixelmap,
        }

    return tpf, ts, weights, wmap, pixels_sub


# =========================================================================
# Make Plots
# =========================================================================


def plot_lc(ax1, time, lc, name, trends=None, title=False):
    import matplotlib as mpl

    m = (lc > 0.0) * (np.isfinite(lc))

    ax1.plot(time[m], lc[m] / np.nanmedian(lc[m]), ".")
    dt = np.nanmedian(time[m][1:] - time[m][:-1])
    ax1.set_xlim(time[m].min() - dt, time[m].max() + dt)
    if trends is not None:
        colours = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        for j, trend in enumerate(trends):
            ax1.plot(
                time[m],
                trend[m] / np.nanmedian(trend[m]),
                "-",
                color=colours[(2 - j) % len(colours)],
            )
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Relative Flux")
    if title:
        ax1.set_title(f"{name}")


def plot_fluxmap(ax1, image, name, title=False):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import axes_size, make_axes_locatable

    cmap = mpl.colormaps["hot"].with_extremes(bad="k")
    img_arr = np.asarray(image, dtype=np.float64)
    pos = np.isfinite(img_arr) & (img_arr > 0.0)
    im = np.where(pos, np.log10(np.where(pos, img_arr, 1.0)), np.nan)
    pic = ax1.imshow(im, cmap=cmap, vmax=np.nanmax(im), interpolation="nearest", origin="lower")
    if title:
        ax1.set_title(f"{name} Flux Map")

    aspect = 20
    pad_fraction = 0.5

    divider = make_axes_locatable(ax1)
    width = axes_size.AxesY(ax1, aspect=1.0 / aspect)
    pad = axes_size.Fraction(pad_fraction, width)
    cax = divider.append_axes("left", size=width, pad=pad)
    plt.colorbar(pic, cax=cax)

    ax1.yaxis.set_ticks_position("right")
    cax.yaxis.set_ticks_position("left")


def plot_weightmap(ax1, weightmap, name, title=False, aspect=None):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import axes_size, make_axes_locatable

    norm = np.size(weightmap)
    cmap = mpl.colormaps["seismic"].with_extremes(bad="k")

    wm_scaled = np.ma.filled(weightmap.T * norm, np.nan).astype(np.float64)
    pos = np.isfinite(wm_scaled) & (wm_scaled > 0.0)
    im = np.where(pos, np.log10(np.where(pos, wm_scaled, 1.0)), np.nan)
    pic = ax1.imshow(
        im,
        cmap=cmap,
        vmin=-2 * np.nanmax(im),
        vmax=2 * np.nanmax(im),
        interpolation=None,
        origin="lower",
        aspect=aspect,
    )
    if title:
        ax1.set_title(f"TV-min Weightmap: {name}")

    divider = make_axes_locatable(ax1)
    width = axes_size.AxesY(ax1, aspect=1.0 / 20)
    pad = axes_size.Fraction(0.5, width)
    size_arg = 0.1 * width if aspect is not None else width
    pad_arg = 0.1 * pad if aspect is not None else pad
    cax = divider.append_axes("right", size=size_arg, pad=pad_arg)

    plt.colorbar(pic, cax=cax, label="log Weight")
    ax1.yaxis.set_ticks_position("left")


def plot_pgram(
    ax1,
    frequency,
    power,
    spower,
    name,
    min_p=1.0 / 24.0,
    max_p=20.0,
    title=False,
    fontsize=14,
    alias=1,
):
    ax1.plot(frequency * DAY_TO_MUHZ, power, "0.8", label="Raw")
    ax1.plot(frequency * DAY_TO_MUHZ, spower, linewidth=3.0, label="Smoothed")
    ax1.set_xlim(1.0 / max_p * DAY_TO_MUHZ, 1.0 / min_p * DAY_TO_MUHZ)
    ax1.set_xlabel(r"Frequency ($\mu$Hz)")
    ax1.set_ylabel(r"Power (ppm$^2/{\mu}Hz)$")
    ax1.set_ylim(0, np.max(power))

    ax2 = ax1.twiny()
    ax2.tick_params(axis="x", direction="in", pad=-20)
    ax2.set_xlim(1.0 / max_p, 1.0 / min_p)
    ax2.set_xlabel("c/d", labelpad=-20)

    if title:
        ax1.set_title(f"{name} Power Spectrum", y=1.01)
    ax1.legend()
    peak_period = 1.0 / frequency[np.argmax(power)] * alias
    ax1.text(
        frequency[np.argmax(power)] * DAY_TO_MUHZ * 1.2,
        np.nanmax(power) * 0.7,
        f"P = {peak_period:.3f} d",
        fontsize=fontsize,
    )


def plot_log_pgram(ax1, frequency, power, spower, name, min_p=1.0 / 24.0, max_p=20.0, title=False):
    ax1.plot(frequency * DAY_TO_MUHZ, power, "0.8", label="Raw")
    ax1.plot(frequency * DAY_TO_MUHZ, spower, linewidth=3.0, label="Smoothed")
    ax1.set_xlim(1.0 / max_p * DAY_TO_MUHZ, 1.0 / min_p * DAY_TO_MUHZ)
    ax1.set_xlabel(r"Frequency ($\mu$Hz)")
    ax1.set_ylabel(r"Power (ppm$^2/{\mu}Hz)$")
    ax1.set_ylim(np.percentile(spower, 5), np.max(power))
    ax1.set_xscale("log")
    ax1.set_yscale("log")

    ax2 = ax1.twiny()
    ax2.tick_params(axis="x", direction="in", pad=-20)
    ax2.set_xlim(1.0 / max_p, 1.0 / min_p)
    ax2.set_xlabel("c/d", labelpad=-35)
    ax2.set_xscale("log")

    if title:
        ax1.set_title(f"{name} Power Spectrum", y=1.01)
    ax1.legend()


def plot_all(ts, image, weightmap, save_file=None, formal_name="test", title=True):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    min_p, max_p = 1.0 / 24.0, 20.0
    PW, PH = 8.27, 11.69

    frequency, power, spower = get_pgram(ts["time"], ts["whitened"], min_p=min_p, max_p=max_p)

    local_rc = {
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "font.size": 6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": 1,
    }
    with mpl.rc_context(local_rc):
        fig = plt.figure(figsize=(PW, PH))
        gs1 = GridSpec(2, 2)
        gs1.update(top=0.95, bottom=2 / 3.0 * 1.05, hspace=0.0, left=0.09, right=0.96)
        gs2 = GridSpec(1, 2)
        gs2.update(top=2 / 3.0 * 0.97, bottom=1 / 3.0 * 1.07, hspace=0.35, left=0.09, right=0.96)
        gs3 = GridSpec(2, 2)
        gs3.update(top=1 / 3.0 * 0.96, bottom=0.04, hspace=0.07, left=0.09, right=0.96)

        ax_lctime = fig.add_subplot(gs1[0, :])
        ax_lcwhite = fig.add_subplot(gs1[1, :], sharex=ax_lctime)
        ax_fluxmap = fig.add_subplot(gs2[0, 0])
        ax_weightmap = fig.add_subplot(gs2[0, 1])
        ax_periodogram = fig.add_subplot(gs3[0, :])
        ax_logpgram = fig.add_subplot(gs3[1, :])

        plot_lc(ax_lctime, ts["time"], ts["corr_flux"], formal_name, trends=[ts["trend"]])
        plot_lc(ax_lcwhite, ts["time"], ts["whitened"], formal_name + ": Whitened")
        plot_weightmap(ax_weightmap, weightmap, formal_name)
        plot_fluxmap(ax_fluxmap, image, formal_name)
        plot_pgram(ax_periodogram, frequency, power, spower, formal_name)
        plot_log_pgram(ax_logpgram, frequency, power, spower, formal_name)

        if title:
            fig.suptitle(formal_name, y=0.99, fontsize=20)
        ax_periodogram.set_title("Periodograms")
        ax_fluxmap.set_title("Flux Map")
        ax_weightmap.set_title("TV-Min Weight Map")

        if save_file is not None:
            fig.savefig(save_file)
    return fig


# =========================================================================
# Coherent flux_err helper for halo_tpf / halo_tpf_tess shims
# =========================================================================


def _safe_tpf_attr(tpf_obj: object, attr: str) -> Any:
    """Read an optional Lightkurve TPF attribute, returning ``None`` on ``AttributeError``/``KeyError``."""
    try:
        return getattr(tpf_obj, attr, None)
    except (AttributeError, KeyError):
        return None


def _compute_legacy_tpf_flux_err(
    tpf_obj,
    weightmap_dict: dict[str, object],
    corr_flux: np.ndarray,
    flux_arr: np.ndarray,
    *,
    split_times=None,
) -> np.ndarray:
    """Propagate coherent normalized ``flux_err`` on ``halo_tpf`` / ``halo_tpf_tess``."""
    n_total = len(corr_flux)
    raw_f_obj = _safe_tpf_attr(tpf_obj, "flux")
    full_flux_arr = (
        np.asarray(
            raw_f_obj.value if hasattr(raw_f_obj, "value") else raw_f_obj,
            dtype=np.float64,
        )
        if raw_f_obj is not None
        else None
    )
    if full_flux_arr is None or full_flux_arr.shape != flux_arr.shape:
        full_flux_arr = flux_arr
    fe_obj = _safe_tpf_attr(tpf_obj, "flux_err")
    fe_arr = (
        np.asarray(fe_obj.value if hasattr(fe_obj, "value") else fe_obj, dtype=np.float64)
        if fe_obj is not None
        else None
    )
    if fe_arr is not None and not np.any(np.isfinite(fe_arr) & (fe_arr > 0.0)):
        fe_arr = None

    fbe_obj = _safe_tpf_attr(tpf_obj, "flux_bkg_err")
    fbe_arr = (
        np.asarray(fbe_obj.value if hasattr(fbe_obj, "value") else fbe_obj, dtype=np.float64)
        if fbe_obj is not None
        else None
    )
    if fbe_arr is not None and not np.any(np.isfinite(fbe_arr) & (fbe_arr > 0.0)):
        fbe_arr = None

    se_arr = read_smear_err(tpf_obj, quality_mask=True)
    bkg_cov = read_bkg_covariance(tpf_obj, quality_mask=True)
    if fe_arr is None and se_arr is None and bkg_cov is None and fbe_arr is None:
        return np.full(n_total, np.nan, dtype=np.float64)

    bkgsub = read_bkgsub_state(tpf_obj, warn_legacy_mundey=False)
    bkg_order = infer_bkg_poly_order(tpf_obj)
    pq_2d = read_pixel_quality(tpf_obj)
    bg_mask_2d = (pq_2d & np.uint16(PixelQuality.BKG_USED)) != 0
    bg_mask_arg = bg_mask_2d if np.any(bg_mask_2d) else None

    if "weightmaps" in weightmap_dict:
        wmaps_3d = np.asarray(weightmap_dict["weightmaps"], dtype=np.float64)
        raw_splits = weightmap_dict.get("split_indices")
        if raw_splits is not None:
            split_idx = [int(i) for i in raw_splits]
        elif split_times is not None:
            t_col = np.asarray(tpf_obj.time.value, dtype=np.float64)
            split_arr = np.sort(np.asarray(split_times, dtype=np.float64).ravel())
            split_idx = [int(np.min(np.where(t_col > st))) for st in split_arr]
        else:
            split_idx = []

        if len(split_idx) + 1 != wmaps_3d.shape[0]:
            return np.full(n_total, np.nan, dtype=np.float64)

        bounds = [0, *split_idx, n_total]
        err_out = np.full(n_total, np.nan, dtype=np.float64)
        for s_idx, (low, high) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            sl = slice(low, high)
            w_ny_nx = np.asarray(wmaps_3d[s_idx], dtype=np.float64).T
            rows_h, cols_h = np.where(np.isfinite(w_ny_nx) & (w_ny_nx > 0.0))
            if rows_h.size == 0:
                continue
            corr_seg = np.asarray(corr_flux[sl], dtype=np.float64)
            valid_seg = np.isfinite(corr_seg)
            if not np.any(valid_seg):
                continue
            raw_lc_seg = flux_arr[sl][valid_seg][:, rows_h, cols_h] @ w_ny_nx[rows_h, cols_h]
            med_raw = float(np.nanmedian(raw_lc_seg))
            if not np.isfinite(med_raw) or abs(med_raw) <= 1e-30:
                continue
            bkg_cov_seg = (
                BkgCovariance(chol=bkg_cov.chol[sl], basis=bkg_cov.basis)
                if bkg_cov is not None
                else None
            )
            seg_err = compute_coherent_flux_err(
                w_ny_nx,
                flux_err=None if fe_arr is None else fe_arr[sl],
                flux=full_flux_arr[sl],
                smear_err=None if se_arr is None else se_arr[sl],
                bkg_cov=bkg_cov_seg,
                flux_bkg_err=None if fbe_arr is None else fbe_arr[sl],
                bg_mask=bg_mask_arg,
                bkgsub=bkgsub,
                bkg_order=bkg_order,
                norm_factor=med_raw,
            )
            seg_err[~valid_seg] = np.nan
            err_out[sl] = seg_err
        return err_out

    w_ny_nx = np.asarray(weightmap_dict["weightmap"], dtype=np.float64).T
    rows_h, cols_h = np.where(np.isfinite(w_ny_nx) & (w_ny_nx > 0.0))
    if rows_h.size == 0:
        return np.full(n_total, np.nan, dtype=np.float64)

    valid_cad = np.isfinite(corr_flux)
    if not np.any(valid_cad):
        return np.full(n_total, np.nan, dtype=np.float64)

    raw_lc = flux_arr[valid_cad][:, rows_h, cols_h] @ w_ny_nx[rows_h, cols_h]
    med_raw = float(np.nanmedian(raw_lc))
    if not np.isfinite(med_raw) or abs(med_raw) <= 1e-30:
        return np.full(n_total, np.nan, dtype=np.float64)

    err_out = compute_coherent_flux_err(
        w_ny_nx,
        flux_err=fe_arr,
        flux=full_flux_arr,
        smear_err=se_arr,
        bkg_cov=bkg_cov,
        flux_bkg_err=fbe_arr,
        bg_mask=bg_mask_arg,
        bkgsub=bkgsub,
        bkg_order=bkg_order,
        norm_factor=med_raw,
    )
    err_out[~valid_cad] = np.nan
    return err_out


"""-----------------------------------------------------------------
The cuts for Campaign 4 are

0:550
550:2200
2200:
-----------------------------------------------------------------"""


_HALO_TPF_DEPRECATION_MSG = (
    "halo_tpf is deprecated in halophot 2.0 and will be removed in a future release; "
    "use halophot.extract_halo_lightcurve(tpf, ...) instead."
)
_HALO_TPF_TESS_DEPRECATION_MSG = (
    "halo_tpf_tess is deprecated in halophot 2.0 and will be removed in a future release; "
    "use halophot.extract_halo_lightcurve(tpf, ...) instead."
)


def _deprecated(message: str):
    """PEP 702-compatible deprecation decorator supporting Python >= 3.11."""

    def decorator(obj):
        if isinstance(obj, type):
            orig_init = obj.__init__

            @functools.wraps(orig_init)
            def wrapped_init(self, *args, **kwargs):
                warnings.warn(message, DeprecationWarning, stacklevel=2)
                orig_init(self, *args, **kwargs)

            obj.__init__ = wrapped_init
            obj.__deprecated__ = message
            return obj

        @functools.wraps(obj)
        def wrapped(*args, **kwargs):
            warnings.warn(message, DeprecationWarning, stacklevel=2)
            return obj(*args, **kwargs)

        wrapped.__deprecated__ = message
        return wrapped

    return decorator


def _run_legacy_tpf_halo(
    tpf_obj,
    lc_cls,
    extra_keys: dict[str, Any],
    *,
    use_tpf_headers: bool,
    aperture_mask="pipeline",
    split_times=None,
    sub=1,
    maxiter=101,
    w_init=None,
    random_init=False,
    thresh=-1,
    minflux=-100.0,
    objective="tv",
    rr=None,
    analytic=True,
    sigclip=False,
    mask=None,
    verbose=True,
    lag=1,
    bitmask="default",
):
    """Shared implementation backing deprecated ``halo_tpf.halo`` and ``halo_tpf_tess.halo``."""
    ap_mask = tpf_obj._parse_aperture_mask(aperture_mask) if mask is None else mask
    mission = "tess" if tpf_obj.mission == "TESS" else "kepler"

    cent_col, cent_row = tpf_obj.estimate_centroids(aperture_mask=ap_mask)
    pc1 = _safe_tpf_attr(tpf_obj, "pos_corr1")
    pc2 = _safe_tpf_attr(tpf_obj, "pos_corr2")
    n_q = len(tpf_obj.time.value)
    ts = Table(
        {
            "time": tpf_obj.time.value,
            "cadence": tpf_obj.cadenceno,
            "x": np.zeros(n_q, dtype=np.float64) if pc1 is None else np.asarray(pc1),
            "y": np.zeros(n_q, dtype=np.float64) if pc2 is None else np.asarray(pc2),
            "quality": tpf_obj.quality,
        }
    )

    flux = np.copy(tpf_obj.flux)
    flux[:, ~ap_mask] = np.nan
    if rr is not None:
        rmin, rmax = rr
        if verbose:
            print("Getting annulus from", rmin, "to", rmax)
        flux = get_annulus(flux, rmin, rmax)
        if verbose:
            print("Using", np.sum(np.isfinite(flux[0, :, :])), "pixels")

    flux_arr = flux.value if hasattr(flux, "value") else np.asarray(flux)
    _, ts, _, weightmap, _ = do_lc(
        flux_arr,
        ts,
        (None, None),
        sub,
        maxiter=maxiter,
        split_times=split_times,
        w_init=w_init,
        random_init=random_init,
        thresh=thresh,
        minflux=minflux,
        analytic=analytic,
        sigclip=sigclip,
        verbose=verbose,
        lag=lag,
        objective=objective,
        mission=mission,
        bitmask=bitmask,
    )

    keys = {
        "centroid_col": cent_col,
        "centroid_row": cent_row,
        "quality": ts["quality"],
        "targetid": tpf_obj.targetid,
        "mission": tpf_obj.mission,
        "ra": tpf_obj.ra,
        "dec": tpf_obj.dec,
        "cadenceno": ts["cadence"],
        **extra_keys,
    }
    flux_err_lc = _compute_legacy_tpf_flux_err(
        tpf_obj, weightmap, ts["corr_flux"], flux_arr, split_times=split_times
    )
    lc_out = lc_cls(
        flux=ts["corr_flux"],
        time=Time(ts["time"], format=tpf_obj.time.format, scale=tpf_obj.time.scale),
        flux_err=flux_err_lc,
        **keys,
    )
    if pc1 is not None:
        lc_out["pos_corr1"] = pc1
    if pc2 is not None:
        lc_out["pos_corr2"] = pc2
    lc_out.meta = dict(lc_out.meta)
    if use_tpf_headers:
        object.__setattr__(lc_out, "primary_header", tpf_obj.hdu[0].header)
        object.__setattr__(lc_out, "data_header", tpf_obj.hdu[1].header)
    else:
        hdu = lc_out.to_fits()
        object.__setattr__(lc_out, "primary_header", hdu[0].header)
        object.__setattr__(lc_out, "data_header", hdu[1].header)

    if "weightmaps" in weightmap:
        lc_out.meta["WEIGHTMAP"] = np.swapaxes(
            np.asarray(weightmap["weightmaps"], dtype=np.float64), -1, -2
        )
        if split_times is not None:
            lc_out.meta["SPLIT_TIMES"] = np.sort(
                np.asarray(split_times, dtype=np.float64).ravel()
            ).tolist()
    else:
        lc_out.meta["WEIGHTMAP"] = np.asarray(weightmap["weightmap"], dtype=np.float64).T
    return weightmap, lc_out


@_deprecated(_HALO_TPF_DEPRECATION_MSG)
class halo_tpf(lightkurve.KeplerTargetPixelFile):
    @_deprecated(_HALO_TPF_DEPRECATION_MSG)
    def halo(
        self,
        aperture_mask="pipeline",
        split_times=None,
        sub=1,
        maxiter=101,
        w_init=None,
        random_init=False,
        thresh=-1,
        minflux=-100.0,
        objective="tv",
        rr=None,
        analytic=True,
        sigclip=False,
        mask=None,
        verbose=True,
        lag=1,
        bitmask="default",
    ):
        """Performs legacy 'halo' TV-min weighted-aperture photometry on Kepler/K2 TPFs."""
        return _run_legacy_tpf_halo(
            self,
            lightkurve.KeplerLightCurve,
            {"channel": self.channel, "campaign": self.campaign, "quarter": self.quarter},
            use_tpf_headers=False,
            aperture_mask=aperture_mask,
            split_times=split_times,
            sub=sub,
            maxiter=maxiter,
            w_init=w_init,
            random_init=random_init,
            thresh=thresh,
            minflux=minflux,
            objective=objective,
            rr=rr,
            analytic=analytic,
            sigclip=sigclip,
            mask=mask,
            verbose=verbose,
            lag=lag,
            bitmask=bitmask,
        )


@_deprecated(_HALO_TPF_TESS_DEPRECATION_MSG)
class halo_tpf_tess(lightkurve.TessTargetPixelFile):
    @_deprecated(_HALO_TPF_TESS_DEPRECATION_MSG)
    def halo(
        self,
        aperture_mask="pipeline",
        split_times=None,
        sub=1,
        maxiter=101,
        w_init=None,
        random_init=False,
        thresh=-1,
        minflux=-100.0,
        objective="tv",
        rr=None,
        analytic=True,
        sigclip=False,
        mask=None,
        verbose=True,
        lag=1,
        bitmask="default",
    ):
        """Performs legacy 'halo' TV-min weighted-aperture photometry on TESS TPFs."""
        return _run_legacy_tpf_halo(
            self,
            lightkurve.TessLightCurve,
            {"sector": self.sector, "camera": self.camera, "ccd": self.ccd},
            use_tpf_headers=True,
            aperture_mask=aperture_mask,
            split_times=split_times,
            sub=sub,
            maxiter=maxiter,
            w_init=w_init,
            random_init=random_init,
            thresh=thresh,
            minflux=minflux,
            objective=objective,
            rr=rr,
            analytic=analytic,
            sigclip=sigclip,
            mask=mask,
            verbose=verbose,
            lag=lag,
            bitmask=bitmask,
        )

    @property
    def flux(self) -> Quantity:
        """Returns the flux for all good-quality cadences."""
        unit = None
        if self.get_header(1).get("TUNIT5") == "e-/s":
            unit = "electron/s"
        return Quantity(self.hdu[1].data["FLUX"][self.quality_mask], unit=unit)

    @flux.setter
    def flux(self, value):
        raw = value.value if hasattr(value, "value") else value
        self.hdu[1].data["FLUX"][self.quality_mask] = raw

    @property
    def flux_bkg(self) -> Quantity:
        """Returns the background flux for all good-quality cadences."""
        return Quantity(self.hdu[1].data["FLUX_BKG"][self.quality_mask], unit="electron/s")

    @flux_bkg.setter
    def flux_bkg(self, value):
        raw = value.value if hasattr(value, "value") else value
        self.hdu[1].data["FLUX_BKG"][self.quality_mask] = raw

    @property
    def raw_cnts(self):
        """Returns the raw counts for all good-quality cadences."""
        return self.hdu[1].data["RAW_CNTS"][self.quality_mask]

    @raw_cnts.setter
    def raw_cnts(self, value):
        self.hdu[1].data["RAW_CNTS"][self.quality_mask] = value
