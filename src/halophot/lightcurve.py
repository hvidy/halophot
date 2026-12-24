"""The main function, :func:`extract_halo_lightcurve`: from a target pixel file to a light curve.

The steps, in the order they run:

1. :func:`~halophot.stamp.read_stamp` reads the file and converts it to e-/s.
2. :func:`~halophot.masking.build_halo_masks` chooses the pixels and cadences.
3. ``_prepare_inputs`` reads what will be added up: one row per halo pixel.
4. ``_fit`` finds the weight of every row, as :func:`~halophot.optimise_halo` does.
5. ``_light_curve`` adds up the flux, its error and the centroid, and collects what
   ``lc.meta`` reports.

With ``superpixels="contained"`` or ``"all"`` step 3 also makes rows that are the sum of a
saturated column, step 4 scales the rows before the fit, because the sums are much brighter
than the pixels, and step 5 adds a report on the columns.

With ``split_times`` this is done for each part of the observation, and
:mod:`halophot.segments` joins the results.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import astropy.units as u
import numpy as np
from astropy.time import Time
from lightkurve.targetpixelfile import KeplerTargetPixelFile, TessTargetPixelFile

from ._precision import in_float64
from ._warn import warn_user
from .cosmic_rays import PixelRepairs, cosmic_rays_expected, repair_cosmic_rays
from .eligibility import weight_diagnostics
from .masking import HaloMaskResult, MaskConfig, build_halo_masks
from .noise import (
    BLOCK,
    NoiseData,
    blocks,
    column_orthogonal_smear_weights,
    compute_coherent_flux_err,
    light_curve_error,
)
from .observation import mean_or_one
from .optimise import (
    HaloFitResult,
    OptimConfig,
    check_names,
    fit_weights,
    warn_if_not_converged,
)
from .output import (
    HaloKeplerLightCurve,
    HaloLightCurve,
    HaloQuality,
    HaloTessLightCurve,
    _halo_quality_flags,
    _solver_meta,
    write_lightcurve_fits,
)
from .plotting import plot_diagnostics
from .segments import join_segments, match_flux_scales, split_cadences
from .shot_noise import shot_noise_variance
from .stamp import Stamp, read_stamp
from .superpixels import (
    SuperpixelReport,
    SuperpixelUnit,
    at_cadences,
    build_superpixel_units,
    finalize_superpixel_report,
    flux_shares,
    solve_in_contribution_space,
    unit_series,
    validate_superpixel_mode,
)
from .tpf import cosmic_rays_mitigated, is_photon_rate, median_time, tpf_attribute, tpf_wcs

__all__ = [
    "HaloKeplerLightCurve",
    "HaloLightCurve",
    "HaloQuality",
    "HaloTessLightCurve",
    "PixelRepairs",
    "column_orthogonal_smear_weights",
    "compute_coherent_flux_err",
    "extract_halo_lightcurve",
    "write_lightcurve_fits",
    "plot_diagnostics",
]


# ------------------------------------------------------------------------------- options


def _resolve_configs(
    mask_config: MaskConfig | None,
    optim_config: OptimConfig | None,
    named: dict[str, Any],
    options: dict[str, Any],
) -> tuple[MaskConfig, OptimConfig]:
    """Put the keywords of :func:`extract_halo_lightcurve` into the two config objects.

    ``named`` are its own arguments, where ``None`` means "not given"; ``options`` are the
    others.
    """
    options = options | {name: value for name, value in named.items() if value is not None}
    if "deathstar" in options:
        warn_user("deathstar is deprecated; use remove_contaminants instead.", DeprecationWarning)
        options.setdefault("remove_contaminants", bool(options.pop("deathstar")))
    configs = (mask_config or MaskConfig(), optim_config or OptimConfig())
    resolved = []
    for config in configs:
        names = {f.name for f in dataclasses.fields(config)} & set(options)
        resolved.append(dataclasses.replace(config, **{name: options.pop(name) for name in names}))
    known = {f.name for config in configs for f in dataclasses.fields(config)}
    known |= set(inspect.signature(extract_halo_lightcurve).parameters)
    check_names("extract_halo_lightcurve", options, known)
    return resolved[0], resolved[1]


# ------------------------------------------------------------ the rows that are added up


@dataclass(frozen=True)
class _Inputs:
    """The time series that the light curve is a weighted sum of.

    Each row of ``series`` gets one weight. The first rows are summed saturated columns, which
    ``sums`` describes (none with ``superpixels="none"``). The others are single halo
    pixels, at ``(rows, cols)``.
    """

    sums: tuple[SuperpixelUnit, ...]
    rows: np.ndarray
    cols: np.ndarray
    #: Numbers of the cadences used, and their times.
    cadences: np.ndarray
    times: np.ndarray
    #: ``(row, cadence)`` flux, e-/s.
    series: np.ndarray
    #: Cosmic-ray hits mended in ``pixels``; ``None`` if they were not looked for.
    repairs: PixelRepairs | None
    #: What the masking returned, and the halo pixels without the summed columns.
    choice: HaloMaskResult
    halo: np.ndarray
    #: When columns are summed: the columns looked at, and two masks of the cadences
    #: dropped because charge may have left a sum, or because a sum was not finite.
    report: SuperpixelReport | None = None
    charge_lost: np.ndarray | None = None
    not_finite: np.ndarray | None = None

    @property
    def pixels(self) -> np.ndarray:
        """The rows of ``series`` that are single pixels."""
        return self.series[len(self.sums) :]

    @property
    def any_repaired(self) -> bool:
        """Whether a cosmic-ray hit was mended."""
        return self.repairs is not None and self.repairs.count > 0

    @property
    def repaired(self) -> np.ndarray:
        """Which of ``cadences`` have a mended pixel."""
        repaired = np.zeros(self.cadences.size, dtype=bool)
        if self.repairs is not None:
            repaired[self.repairs.cadence] = True
        return repaired

    def on_stamp(self, values: np.ndarray, elsewhere: float = 0.0) -> np.ndarray:
        """An image with one value per row of ``series`` at the pixels that it came from."""
        image = np.full(self.halo.shape, elsewhere)
        for value, unit in zip(values, self.sums, strict=False):
            image[unit.row_lo : unit.row_hi + 1, unit.col] = value
        image[self.rows, self.cols] = values[len(self.sums) :]
        return image

    def every_pixel(self) -> tuple[np.ndarray, np.ndarray]:
        """Rows and columns of all pixels that have a weight, those of the summed columns first."""
        rows = [np.arange(unit.row_lo, unit.row_hi + 1) for unit in self.sums]
        cols = [np.full(unit.n_rows, unit.col) for unit in self.sums]
        return np.concatenate([*rows, self.rows]), np.concatenate([*cols, self.cols])

    def starting_weights(self, w_init: np.ndarray | None) -> np.ndarray | None:
        """The user's ``w_init`` as one weight per row; it may be a map of the stamp."""
        if w_init is None:
            return None
        w_init, n, shape = np.asarray(w_init, dtype=np.float64), len(self.series), self.halo.shape
        if w_init.ndim == 1:
            if w_init.shape != (n,):
                raise ValueError(f"1D w_init shape {w_init.shape} does not match ({n},).")
            return w_init
        if w_init.ndim != 2:
            raise ValueError(f"w_init must be 1D ({n},) or 2D {shape}, got shape {w_init.shape}.")
        if w_init.shape != shape:
            raise ValueError(f"2D w_init shape {w_init.shape} does not match {shape}.")
        in_units = [np.nanmean(w_init[x.row_lo : x.row_hi + 1, x.col]) for x in self.sums]
        start = np.concatenate([in_units, w_init[self.rows, self.cols]])
        start = np.where(np.isfinite(start) & (start > 0.0), start, 0.0)
        total = float(np.sum(start))
        return start / total if total > 0.0 else None


def _choose_pixels(stamp: Stamp, config: MaskConfig) -> HaloMaskResult:
    """Run the masking on ``stamp``."""
    background = stamp.background
    flux_err = stamp.flux_err
    return build_halo_masks(
        stamp.flux.data,
        flux_err=None if flux_err is None else flux_err.data,
        flux_bkg=None if background is None else background.data,
        bkgsub=stamp.background_subtracted,
        pixel_quality=stamp.pixel_quality,
        aperture_mask=stamp.aperture(config),
        cadence_quality_mask=stamp.usable_cadences,
        pos_corr1=stamp.pointing[0],
        pos_corr2=stamp.pointing[1],
        wcs=tpf_wcs(stamp.tpf),
        target_coord=stamp.target_position,
        target_mag=stamp.target_mag(config),
        obs_time=median_time(stamp.tpf),
        mission=stamp.mission,
        dt_days=stamp.dt_days,
        times=stamp.times,
        crmiten=cosmic_rays_mitigated(stamp.tpf),
        flux_scale=stamp.flux.scale,
        flux_err_scale=1.0 if flux_err is None else flux_err.scale,
        flux_bkg_scale=1.0 if background is None else background.scale,
        config=config,
    )


def _noise_with_fallback(
    stamp: Stamp,
    cadences: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    mean_rates: np.ndarray | None = None,
) -> NoiseData:
    """The uncertainties of ``stamp``, plus the shot noise of the pixels ``(rows, cols)``.

    Shot noise is only a fallback, for a pixel whose own noise cannot be told apart from the
    errors that it shares with other pixels (``noise._random_variance``).
    """
    noise = stamp.noise or NoiseData(stamp.flux.shape[0])
    if rows.size == 0 or not is_photon_rate(stamp.unit):
        return noise
    shot_var = shot_noise_variance(
        stamp.tpf,
        stamp.flux,
        stamp.subtracted_background,
        cadences,
        rows,
        cols,
        dt_days=stamp.dt_days,
        mean_rates=mean_rates,
    )
    return dataclasses.replace(noise, shot_var=shot_var)


def _saturated_columns(
    stamp: Stamp, choice: HaloMaskResult, config: MaskConfig
) -> tuple[SuperpixelReport, np.ndarray, np.ndarray, np.ndarray]:
    """Find the saturated columns that can be summed."""
    wanted = choice.pixel_mask | np.any(choice.saturated_mask, axis=0)
    cadences = np.flatnonzero(choice.cadence_mask)
    return build_superpixel_units(
        stamp.flux,
        good_cadence_mask=choice.cadence_mask,
        halo_pixel_mask=choice.pixel_mask,
        tpf_obj=stamp.tpf,
        background=stamp.background,
        noise=_noise_with_fallback(stamp, cadences, *np.nonzero(wanted)),
        bkgsub=stamp.background_subtracted,
        dt_days=stamp.dt_days,
        sky_level=config.sky_level,
        full_well_rate=config.full_well_rate,
        pos_corr=stamp.pointing,
        pixel_quality_2d=stamp.pixel_quality,
        use_edge_columns=config.superpixels == "all",
    )


def _every_nth(rows: np.ndarray, cols: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """One pixel in ``n``, along diagonals so that every row and column keeps some."""
    keep = ((rows + cols) % n) == 0
    if not np.any(keep):
        keep = (np.arange(rows.size) % n) == 0
    return rows[keep], cols[keep]


def _prepare_inputs(stamp: Stamp, config: MaskConfig) -> _Inputs:
    """Choose the pixels and cadences, read them, and mend cosmic-ray hits.

    Summed columns (``superpixels="contained"`` or ``"all"``) are put above the pixels, and their
    pixels are taken out of the halo.
    """
    choice = _choose_pixels(stamp, config)
    halo, use = choice.pixel_mask, choice.cadence_mask
    report, charge_lost, not_finite, sums = None, None, None, ()
    if config.superpixels != "none":
        report, halo, charge_lost, not_finite = _saturated_columns(stamp, choice, config)
        sums = tuple(unit for unit in report.units if unit.offered)
        if sums:
            use = use & ~charge_lost & ~not_finite
        else:  # no column is summed, so no cadence needs dropping for it
            charge_lost = not_finite = None
    cadences = np.flatnonzero(use)
    rows, cols = _every_nth(*np.nonzero(halo), int(config.sub))
    if len(sums) + rows.size < 1:
        offered = "" if report is None else "offered superpixel units or "
        raise ValueError(f"No {offered}halo pixels remained after subsampling.")
    if sums and cadences.size < 2:
        raise ValueError(
            "Fewer than 2 valid cadences remained after superpixel validity filtering."
        )

    series = np.empty((len(sums) + rows.size, cadences.size))
    for k, total in enumerate(unit_series(stamp.flux, sums, cadences)):
        series[k] = total
    pixels = series[len(sums) :]
    for where, values in stamp.flux.blocks(cadences, rows, cols, BLOCK):
        pixels[:, where] = values.T
    times, repairs = stamp.times[cadences], None
    expected = cosmic_rays_expected(stamp.dt_days, cosmic_rays_mitigated(stamp.tpf))
    if config.mask_cosmic_rays and expected and rows.size >= 5:
        repairs = repair_cosmic_rays(pixels, times, stamp.dt_days)
    return _Inputs(
        sums=sums,
        rows=rows,
        cols=cols,
        cadences=cadences,
        times=times,
        series=series,
        repairs=repairs,
        choice=choice,
        halo=halo,
        report=report,
        charge_lost=charge_lost,
        not_finite=not_finite,
    )


def _fit(
    inputs: _Inputs, w_init: np.ndarray | None, config: OptimConfig
) -> tuple[HaloFitResult, np.ndarray]:
    """Find the weight of every row. Returns the fit, and each row's share of the flux."""
    start = inputs.starting_weights(w_init)
    if inputs.sums:
        return solve_in_contribution_space(
            inputs.series, inputs.times, w_init_phys=start, config=config
        )
    fit = fit_weights(inputs.series, inputs.times, w_init=start, config=config)
    return fit, flux_shares(inputs.series, fit.weights, default=fit.weights)


# --------------------------------------------------------------------------- the results


def _centroids(
    stamp: Stamp, inputs: _Inputs, weightmap: np.ndarray
) -> tuple[u.Quantity, u.Quantity]:
    """Column and row of the centre of the weighted light in every cadence.

    Without any light it is the centre of the weights, and NaN if no pixel is finite.
    """
    rows, cols = inputs.every_pixel()
    weights = weightmap[rows, cols]
    # The first in_units pixels belong to summed columns, the rest are halo pixels.
    in_units = rows.size - inputs.rows.size
    x = float(tpf_attribute(stamp.tpf, "column", 0) or 0) + cols
    y = float(tpf_attribute(stamp.tpf, "row", 0) or 0) + rows
    total = float(np.sum(weights))
    default = [float(np.dot(weights, at) / total) if total > 0.0 else np.nan for at in (x, y)]
    centre = np.full((2, stamp.flux.shape[0]), np.nan)

    def measure(cadences: slice | np.ndarray, flux: np.ndarray) -> None:
        finite = np.isfinite(flux)
        light = np.where(finite, np.maximum(flux, 0.0), 0.0) * weights[None, :]
        amount = np.sum(light, axis=1)
        lit = amount > 0.0
        for k, at in enumerate((x, y)):
            dark = np.where(np.any(finite, axis=1), default[k], np.nan)
            centre[k, cadences] = np.where(lit, (light @ at) / np.where(lit, amount, 1.0), dark)

    for where in blocks(stamp.flux.shape[0]):
        measure(where, stamp.flux.read(where, rows, cols))
    if inputs.any_repaired:  # again for these cadences, from the mended pixels
        mended = np.flatnonzero(inputs.repaired)
        for where in blocks(mended.size):
            some = mended[where]
            pixels = inputs.pixels[:, some].T
            if in_units:
                flux = np.asfortranarray(stamp.flux.read(inputs.cadences[some], rows, cols))
                flux[:, in_units:] = pixels
                pixels = flux
            measure(inputs.cadences[some], pixels)
    return u.Quantity(centre[0], unit=u.pixel), u.Quantity(centre[1], unit=u.pixel)


def _flux_error(stamp: Stamp, inputs: _Inputs, weightmap: np.ndarray, norm: float) -> np.ndarray:
    """1-sigma error of the light curve; NaN without uncertainties and in unused cadences."""
    n_cadences, _, nx = stamp.flux.shape
    error = np.full(n_cadences, np.nan)
    if stamp.noise is None:
        return error
    rows, cols = inputs.every_pixel()
    # The shot noise of a mended pixel belongs to its mended flux, without the cosmic ray.
    mean_rates = np.mean(inputs.pixels, axis=1) if inputs.any_repaired else None
    noise = _noise_with_fallback(stamp, inputs.cadences, rows, cols, mean_rates)
    repairs = None
    if inputs.any_repaired:
        repairs = inputs.repairs.in_cube(inputs.rows, inputs.cols, inputs.cadences, nx)
    used = inputs.cadences
    error[used] = light_curve_error(noise, weightmap, norm=norm, repairs=repairs)[used]
    return error


def _describe(
    stamp: Stamp, inputs: _Inputs, fit: HaloFitResult, config: OptimConfig, flux: np.ndarray
) -> dict[str, Any]:
    """What was done and how it went, for ``lc.meta``."""
    objective = config.objective
    if not isinstance(objective, str):
        objective = getattr(objective, "__name__", "custom")
    meta: dict[str, Any] = {
        "HALO_OBJ": str(objective)[:32],
        "HALO_LAG": int(config.lag),
        "BKGSUB": bool(stamp.background_subtracted),
    }
    if stamp.background_order is not None:
        meta["BKG_ORD"] = int(stamp.background_order)
    if inputs.repairs is not None:
        meta["NCRPIX"] = inputs.repairs.count

    # Reported, never tuned to: what the masks removed and where the weight went.
    eligibility = inputs.choice.eligibility
    cards = dict(eligibility.header_cards())
    weights = fit.weights[len(inputs.sums) :]
    if float(np.sum(weights)) > 0.0:
        cards |= weight_diagnostics(
            weights,
            inputs.rows,
            inputs.cols,
            eligibility,
            inputs.halo,
            np.mean(inputs.pixels, axis=1),
            lightcurve=flux,
            pos_corr=stamp.pointing,
        )
    meta["ELIGIBILITY"] = cards
    meta |= _solver_meta(fit)
    if config.compute_uncertainty and fit.weight_std is not None:
        unknown = np.all(np.isnan(fit.weight_std))
        meta["WEIGHTMAP_ERR"] = inputs.on_stamp(fit.weight_std, np.nan if unknown else 0.0)
    return meta


def _new_light_curve(stamp: Stamp, meta: dict[str, Any], **columns: Any) -> HaloLightCurve:
    """A light curve of the class that suits the mission, with the facts from the file."""
    tpf = stamp.tpf
    inherited = dict(getattr(tpf, "meta", None) or {})
    inherited.pop("FILENAME", None)
    inherited.pop("filename", None)
    mission = str(stamp.mission or "").upper()
    kind, own = HaloLightCurve, None
    if isinstance(tpf, TessTargetPixelFile) or mission == "TESS":
        kind, own = HaloTessLightCurve, ("sector", "camera", "ccd")
    elif isinstance(tpf, KeplerTargetPixelFile) or mission in ("KEPLER", "K2"):
        kind, own = HaloKeplerLightCurve, ("channel", "campaign", "quarter")
    if own is not None:
        names = ("quality", "cadenceno", "ra", "dec", "targetid", "mission", *own)
        columns |= {name: tpf_attribute(tpf, name) for name in names}
        columns["label"] = tpf.get_keyword("OBJECT") if hasattr(tpf, "get_keyword") else None
    lc = kind(time=stamp.time, meta=inherited | meta, **columns)
    for name in ("pos_corr1", "pos_corr2"):
        offset = tpf_attribute(tpf, name)
        if offset is not None:
            lc[name] = offset
    return lc


def _light_curve(
    stamp: Stamp,
    inputs: _Inputs,
    fit: HaloFitResult,
    shares: np.ndarray,
    config: OptimConfig,
    normalize: bool,
) -> HaloLightCurve:
    """Put together the light curve that the weights in ``fit`` give."""
    n_cadences, used = stamp.flux.shape[0], inputs.cadences

    # Clipped outliers are left out of the mean but stay in the light curve.
    inlier = np.zeros(n_cadences, dtype=bool)
    inlier[used[fit.inlier_mask]] = True
    in_mean = fit.inlier_mask if np.any(fit.inlier_mask) else slice(None)
    mean_flux = mean_or_one(fit.raw_flux[in_mean])
    norm = mean_flux if normalize else 1.0

    flux = np.full(n_cadences, np.nan)
    flux[used] = fit.raw_flux / norm
    weightmap = inputs.on_stamp(fit.weights)
    flux_err = _flux_error(stamp, inputs, weightmap, norm)
    centroid_col, centroid_row = _centroids(stamp, inputs, weightmap)
    meta = {"WEIGHTMAP": weightmap} | _describe(stamp, inputs, fit, config, flux)

    report = inputs.report
    if report is not None:
        report = finalize_superpixel_report(
            report,
            design=inputs.series,
            times=inputs.times,
            weights=fit.weights,
            shares=shares,
            flux=fit.raw_flux / mean_flux,
            flux_err=flux_err[used] / (1.0 if normalize else mean_flux),
            config=config,
            pos_corr=tuple(at_cadences(x, used, n_cadences) for x in stamp.pointing),
            dt_days=stamp.dt_days,
        )
        meta["SUPERPIXEL_REPORT"] = report
        meta |= {key: value for key, (value, _) in report.header_cards().items()}

    def with_unit(values: np.ndarray) -> np.ndarray | u.Quantity:
        relative = normalize or stamp.unit in (None, u.dimensionless_unscaled)
        return values if relative else u.Quantity(values, unit=stamp.unit)

    lc = _new_light_curve(
        stamp,
        meta,
        flux=with_unit(flux),
        flux_err=with_unit(flux_err),
        centroid_col=centroid_col,
        centroid_row=centroid_row,
    )
    lc["inlier_mask"] = inlier
    lc["halo_quality"] = _halo_quality_flags(
        n_cadences,
        input_ok=stamp.usable_cadences,
        mask_res=inputs.choice,
        act_idx=used,
        inlier_active=fit.inlier_mask,
        repaired_active=inputs.repaired,
        superpixel_invalid_mask=inputs.charge_lost,
        superpixel_glitch_mask=inputs.not_finite,
    )
    if report is not None:
        excess = float(report.scatter_factor)
        # The measured scatter may raise the error, never lower it.
        excess = max(excess, 1.0) if np.isfinite(excess) else 1.0
        lc["flux_err_empirical"] = with_unit(flux_err * excess)
    return lc


def _extract(
    stamp: Stamp,
    mask_config: MaskConfig,
    optim_config: OptimConfig,
    normalize: bool,
    w_init: np.ndarray | None,
    part: str = "",
) -> HaloLightCurve:
    """Extract the light curve of one unsplit observation, or of the named ``part`` of one."""
    inputs = _prepare_inputs(stamp, mask_config)
    fit, shares = _fit(inputs, w_init, optim_config)
    warn_if_not_converged(fit, part)
    return _light_curve(stamp, inputs, fit, shares, optim_config, normalize)


def _extract_parts(
    stamp: Stamp,
    split_times: Sequence[float] | np.ndarray,
    mask_config: MaskConfig,
    optim_config: OptimConfig,
    normalize: bool,
    w_init: np.ndarray | None,
) -> HaloLightCurve:
    """Extract each part of an observation split at ``split_times``, and join them."""
    splits, parts = split_cadences(stamp.times, split_times)
    if w_init is not None and np.ndim(w_init) == 1:
        raise ValueError("When split_times is provided, w_init must be None or 2D (ny, nx).")
    segments = []
    for number, cadences in enumerate(parts, start=1):
        name = f"Part {number} of {len(parts)}"
        segment = stamp.part(cadences)
        segments.append(_extract(segment, mask_config, optim_config, normalize, w_init, name))
    scales = None
    if not normalize:
        segments, scales = match_flux_scales(stamp, segments, mask_config)
    return join_segments(segments, splits, scales)


# --------------------------------------------------------------------- the main function


@in_float64
def extract_halo_lightcurve(
    tpf: Any,
    *,
    aperture_mask: str | np.ndarray | None = None,
    split_times: np.ndarray | list[float] | tuple[float, ...] | None = None,
    objective: str | Callable[..., Any] | None = None,
    sigclip: bool | None = None,
    normalize: bool = True,
    compute_uncertainty: bool | None = None,
    superpixels: str | None = None,
    times: np.ndarray | Time | None = None,
    flux_err: np.ndarray | None = None,
    mask_config: MaskConfig | None = None,
    optim_config: OptimConfig | None = None,
    lag: int | None = None,
    w_init: np.ndarray | None = None,
    legacy_tv: bool | None = None,
    **kwargs: Any,
) -> HaloLightCurve:
    """Extract the light curve of a bright star from the halo of unsaturated pixels around it.

    The light curve is a weighted sum of the halo pixels. The weights are not negative, add
    up to one, and are chosen to minimise the total variation of the light curve.
    ``halophot.extract_halo_lightcurve(tpf)`` is enough for most stars. The options you may
    want next, all given by name:

    * ``aperture_mask``: which pixels may be used at all;
    * ``sigclip=True``: leave outliers out when the weights are chosen;
    * ``split_times``: fit parts of the observation separately;
    * ``remove_contaminants=True``: leave out the pixels of other stars;
    * ``halo_fraction``: how far out pixels are used, as a fraction of the sky (default 0.1);
    * ``sky_level``: the sky in e-/s per pixel, for an array;
    * ``superpixels="contained"``: also use saturated columns (``"all"``: even those that run
      off the edge);
    * ``solver="lp"``: the exact solver.

    The rest is advanced, and is described under "Other Parameters", :class:`MaskConfig` and
    :class:`OptimConfig`.

    Parameters
    ----------
    tpf : TargetPixelFile, str, path-like, HDUList or ndarray
        A ``lightkurve.TargetPixelFile``, a TPF FITS path / ``HDUList``, or a raw 3D
        ``(N_cad, ny, nx)`` array of background-subtracted flux. A raw array should
        come with ``times`` and needs either ``sky_level`` or ``halo_fraction=None``
        (the halo-bearing floor needs the sky, which a target pixel file supplies in
        ``FLUX_BKG``); without one of those a ``ValueError`` is raised.
    aperture_mask : str or ndarray, optional
        The pixels that may be used at all; by default the whole stamp.
    split_times : array-like of float, optional
        Times strictly inside the observation at which to split it; each segment
        is fitted separately and the segments are stitched (``WEIGHTMAP`` then has
        one map per segment, plus ``SPLIT_TIMES`` and ``SEGMENT_SCALES``).
    objective : str or callable, optional
        What to minimise: a name in :data:`~halophot.OBJECTIVES` (default ``"tv"``) or a
        custom JAX function (see :func:`optimise_halo`).
    sigclip : bool, optional
        Leave local flux outliers out of the weight fit and mark them in ``inlier_mask``
        (default ``False``).
    normalize : bool, default True
        If ``True`` the flux is divided by its mean (unit-mean light curve); if
        ``False`` it is the weighted sum of the pixel fluxes in their own units.
    compute_uncertainty : bool, optional
        Also estimate the uncertainties of the weights (``WEIGHTMAP_ERR``), by leaving out
        one block of time at a time (default ``False``; four blocks, split at long gaps).
    superpixels : {"none", "contained", "all"}, optional
        ``"contained"`` also uses the summed charge of the saturated columns that keep all of it
        on the stamp. ``"all"`` also uses those that run off one edge of the stamp or CCD, summed
        from the star's row to the end that is on the stamp; amplitudes then have an extra error,
        given by the header card ``SPGAINER``. Both are for *TESS* 20-s and 2-min data, and cannot
        be combined with ``solver="lp"``.

    Other Parameters
    ----------------
    times : array-like or astropy ``Time``, optional
        For a raw array only: times of the cadences, in days (``btjd`` unless the
        median exceeds 2.4e6, then ``jd``). Without it, a spacing of
        1/48 day (30 minutes) is assumed, with a warning.
    flux_err : ndarray, optional
        For a raw array only: flux uncertainties of every pixel, shape ``(N_cad, ny, nx)``.
    mask_config : MaskConfig, optional
        Advanced options for choosing pixels and cadences; see :class:`MaskConfig`.
    optim_config : OptimConfig, optional
        Advanced options for the solver; see :class:`OptimConfig`.
    **kwargs
        Any field of the two config objects may also be given as a keyword (for example
        ``solver="lp"``, ``halo_fraction=0.05``, ``sky_level=20.0``, ``maxiter=300``). A
        keyword, here or above, wins over the config object.
    lag : int, optional
        Compare each cadence with the one ``lag`` later (default 1).
    w_init : ndarray, optional
        Weights to start from: a ``(ny, nx)`` map, or one weight per fitted pixel (after one
        per summed column, if columns are summed).
    legacy_tv : bool, optional
        Deprecated, has no effect.

    Returns
    -------
    HaloLightCurve
        Columns ``time``, ``flux``, ``flux_err``, ``centroid_col``, ``centroid_row``,
        ``inlier_mask`` and ``halo_quality`` (plus ``flux_err_empirical`` if columns
        are summed). ``lc.meta`` holds ``WEIGHTMAP`` and the solver
        outcome (``HALOCONV``, ``HALOEXIT``, ...); ``HALOCONV = False`` is common
        on long light curves and is not a measure of accuracy.

    Raises
    ------
    ValueError
        For unsupported option combinations, among them ``solver="lp"`` with
        ``sigclip=True``, ``lag != 1``, a non-``"tv"`` objective,
        ``compute_uncertainty=True`` or summed columns, and for a
        missing sky level (see ``tpf``).
    """
    if legacy_tv is not None:
        warn_user(
            "legacy_tv is deprecated and has no effect; halophot now optimizes "
            "physical simplex weights directly.",
            DeprecationWarning,
        )
    named = {
        "aperture_mask": aperture_mask,
        "objective": objective,
        "sigclip": sigclip,
        "compute_uncertainty": compute_uncertainty,
        "superpixels": superpixels,
        "lag": lag,
    }
    mask, optim = _resolve_configs(mask_config, optim_config, named, kwargs)
    stamp = read_stamp(tpf, times, flux_err)
    validate_superpixel_mode(
        mask.superpixels, mission=stamp.mission, dt_days=stamp.dt_days, solver=optim.solver
    )
    if split_times is None:
        return _extract(stamp, mask, optim, normalize, w_init)
    return _extract_parts(stamp, split_times, mask, optim, normalize, w_init)
