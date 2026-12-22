"""What the pixel selection removed, and where the optimiser then put its weight.

The optimiser (pure total variation) cannot tell clean starlight from anything else that
happens to be smooth, so *which pixels it is offered* has to be decided beforehand, from
physical criteria, and never by looking at the target's light curve. The criteria are

* the halo-bearing floor (:mod:`halophot.halo_profile`): keep a pixel only if the target's
  own light there is above a fraction of the sky;
* the contaminant cut (:mod:`halophot.contaminants`): drop a pixel with too much predicted
  light from other stars.

:func:`~halophot.masking.build_halo_masks` applies them. This module holds the report,
:class:`EligibilityReport`, and :func:`weight_diagnostics`. Their numbers are for reading;
nothing is tuned to them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .contaminants import (
    CatalogueRegistration,
    ContaminantCut,
    contaminant_fraction,
    contaminant_tolerance,
    fit_core_width,
    register_catalogue,
)
from .halo_profile import HaloProfile, TargetHalo, fit_halo_profile, locate_target

__all__ = [
    "CatalogueRegistration",
    "EligibilityReport",
    "HaloProfile",
    "contaminant_fraction",
    "contaminant_tolerance",
    "fit_core_width",
    "fit_halo_profile",
    "locate_target",
    "register_catalogue",
    "weight_diagnostics",
]

#: Every reason to remove a pixel, in the order they are counted, and its FITS keyword.
REMOVED_CARDS: dict[str, str] = {
    "outside_aperture": "ELRAPER",
    "no_data": "ELRNODT",  # NaN in every cadence, or never downlinked
    "saturated": "ELRSAT",
    "quality_flags": "ELRQUAL",
    "beyond_halo": "ELRHALO",
    "contaminated": "ELRCONT",
    "below_minflux": "ELRMINF",
    "too_few_cadences": "ELRCADS",
    "zero_mean_sky": "ELRSKY",
    "glitchy": "ELRGLIT",
    "low_snr": "ELRSNR",
}
_REMOVED_BY_CARDS = {"dilution": "ELCBYDIL", "variability": "ELCBYVAR", "both": "ELCBYBTH"}
_STAR_CLASS_CARDS = {
    "variable_flag": "ELNCVARF",
    "instability_strip": "ELNCSTRP",
    "giant_in_band": "ELNCGIANT",
    "quiet": "ELNCQUIET",
}
_BAND_EDGES_PIX: tuple[float, float] = (10.0, 20.0)


@dataclass(frozen=True)
class EligibilityReport:
    """What the eligibility stage did, for the result object and the FITS header.

    ``removed`` maps each criterion to the number of pixels it removed when the
    criteria are applied in the order listed (a pixel is counted once, under the
    first criterion that removes it). ``profile`` and ``registration`` are
    ``None`` when that stage did not run. ``contaminant_fraction`` is the
    per-pixel ``phi`` (predicted catalogue flux over the predicted target halo
    flux; ``NaN`` where not computed) and ``median_image`` the background-subtracted median
    image both were measured against. ``sky_source`` says how ``profile.sky`` (the sky
    level that sets ``r_halo``) was obtained and ``sky_cadences`` how many quiet
    cadences its median used.

    With ``contaminant_rule == "per_star"`` the contaminant cut has two limits:
    ``dilution_limit`` on ``phi`` (the summed contaminant-to-halo ratio) and
    ``variability_limit`` on ``psi`` (its variability-weighted quadrature sum, see
    :func:`~halophot.contaminants.cut_contaminants`). ``removed_by`` counts the pixels the ``contaminated``
    criterion removed, by which limit failed (``dilution``, ``variability`` or
    ``both``); ``contaminated_band_counts`` splits the same pixels by radius band
    (as ``band_counts``); ``star_classes`` counts catalogue stars by assumed
    variability class and ``n_fallback_stars`` those given the fallback value for lack of a
    Gaia match; ``min_dilution`` and ``min_variability`` are the smallest ``phi`` and
    ``psi`` over the pixels that passed every earlier criterion, i.e. the best any
    pixel could do. ``target_halo`` is the predicted target halo (e-/s) behind ``phi``.
    """

    removed: dict[str, int]
    n_eligible: int
    n_eligible_strap: int
    profile: HaloProfile | None = None
    registration: CatalogueRegistration | None = None
    contaminant_tolerance: float | None = None
    n_catalogue_stars: int = 0
    core_sigma_pix: float | None = None
    flux_scale: float = 1.0
    band_edges_pix: tuple[float, ...] = ()
    band_counts: tuple[int, ...] = ()
    contaminant_fraction: np.ndarray | None = field(default=None, repr=False)
    median_image: np.ndarray | None = field(default=None, repr=False)
    strap_mask: np.ndarray | None = field(default=None, repr=False)
    sky_source: str = ""
    sky_cadences: int = 0
    contaminant_rule: str = ""
    dilution_limit: float | None = None
    variability_limit: float | None = None
    sigma_phot: float | None = None
    sigma_phot_source: str = ""
    removed_by: dict[str, int] = field(default_factory=dict)
    contaminated_band_counts: tuple[int, ...] = ()
    star_classes: dict[str, int] = field(default_factory=dict)
    n_fallback_stars: int = 0
    min_dilution: float | None = None
    min_variability: float | None = None
    target_halo: np.ndarray | None = field(default=None, repr=False)
    contaminant_psi: np.ndarray | None = field(default=None, repr=False)

    def header_cards(self) -> dict[str, float | int]:
        """Scalar summary for ``lc.meta`` and the primary FITS header (finite values only)."""
        cards: dict[str, float | int] = {
            "ELNELIG": self.n_eligible,
            "ELNSTRAP": self.n_eligible_strap,
            "ELNCAT": self.n_catalogue_stars,
        }
        prof = self.profile
        if prof is not None:
            cards.update(
                HALORH=prof.r_halo,
                HALOAMP=prof.amplitude,
                HALOALPH=prof.alpha,
                HALOC0=prof.offset,
                HALOSKY=prof.sky,
                HALOFRAC=prof.fraction,
            )
        reg = self.registration
        if reg is not None:
            cards.update(
                CATDROW=reg.shift_row,
                CATDCOL=reg.shift_col,
                CATSCALE=reg.scale,
                CATNREG=reg.n_stars,
            )
        if self.contaminant_tolerance is not None:
            cards["CONTEPS"] = self.contaminant_tolerance
        if reg is not None:
            cards["CATFROMW"] = int(reg.from_wcs)  # 1: too few stars, WCS positions kept
        if self.core_sigma_pix is not None:
            cards["COREPSIG"] = self.core_sigma_pix
        if self.contaminant_rule == "per_star":
            cards.update(
                DILLIM=self.dilution_limit,
                VARLIM=self.variability_limit,
                SIGPHOT=self.sigma_phot,
                ELCMINDL=self.min_dilution,
                ELCMINVR=self.min_variability,
                ELNFALLB=self.n_fallback_stars,
            )
            for names, counts in (
                (_REMOVED_BY_CARDS, self.removed_by),
                (_STAR_CLASS_CARDS, self.star_classes),
            ):
                cards.update({card: counts[name] for name, card in names.items() if name in counts})
        if self.sky_source:
            cards["ELSKYN"] = (
                self.sky_cadences
            )  # quiet cadences in the sky median; 0 = sky_level argument
        for name, count in self.removed.items():
            cards[REMOVED_CARDS[name]] = count
        for i, count in enumerate(self.band_counts):
            cards[f"ELBAND{i + 1}"] = count
        return {k: v for k, v in cards.items() if not isinstance(v, float) or math.isfinite(v)}


def count_removed(removed: dict[str, np.ndarray]) -> dict[str, int]:
    """Pixels removed by each criterion, each counted once, under the first that removes it."""
    counts = dict.fromkeys(REMOVED_CARDS, 0)
    remaining: np.ndarray | bool = True
    for name in REMOVED_CARDS:
        if name in removed:
            counts[name] = int(np.sum(remaining & removed[name]))
            remaining = remaining & ~removed[name]
    return counts


def _count_by_radius(
    pixels: np.ndarray, radius: np.ndarray, edges: tuple[float, ...]
) -> tuple[int, ...]:
    """Number of ``pixels`` inside the first edge, between each pair, and beyond the last."""
    bounds = [0.0, *edges, np.inf]
    return tuple(
        int(np.sum(pixels & (radius >= low) & (radius < high)))
        for low, high in zip(bounds[:-1], bounds[1:], strict=True)
    )


def make_report(
    removed: dict[str, np.ndarray],
    eligible: np.ndarray,
    strap: np.ndarray,
    halo: TargetHalo | None,
    cut: ContaminantCut | None,
    sky: tuple[int, str] = (0, ""),
) -> EligibilityReport:
    """Summarise the pixel selection.

    ``removed`` maps criteria to the pixels they removed, ``halo`` and ``cut`` are ``None``
    when that step did not run, and ``sky`` is ``(quiet cadences, source)`` of the sky level.
    """
    report: dict[str, object] = {
        "removed": count_removed(removed),
        "n_eligible": int(eligible.sum()),
        "n_eligible_strap": int(np.sum(eligible & strap)),
        "strap_mask": strap,
        "sky_cadences": sky[0],
        "sky_source": sky[1],
    }
    if halo is not None:
        edges = _BAND_EDGES_PIX
        if (
            halo.profile is not None
            and "beyond_halo" in removed
            and halo.profile.r_halo > edges[-1]
        ):
            edges = (*edges, halo.profile.r_halo)
        report.update(
            profile=halo.profile,
            median_image=halo.image,
            band_edges_pix=edges,
            band_counts=_count_by_radius(eligible, halo.radius, edges),
        )
    if halo is not None and cut is not None:
        report.update(
            registration=cut.registration,
            n_catalogue_stars=cut.n_stars,
            core_sigma_pix=cut.core_sigma_pix,
            flux_scale=cut.flux_scale,
            contaminant_fraction=cut.phi,
            contaminant_rule=cut.rule,
            target_halo=cut.target_halo,
        )
        if cut.psi is None:
            report["contaminant_tolerance"] = cut.dilution_limit
        else:
            reached = reached_contaminant_cut(removed)
            dropped = reached & cut.contaminated
            diluted, variable = cut.too_diluted, cut.too_variable
            smallest = cut.smallest_ratios(reached) or (None, None)
            report.update(
                dilution_limit=cut.dilution_limit,
                variability_limit=cut.variability_limit,
                sigma_phot=cut.sigma_phot,
                sigma_phot_source=cut.sigma_phot_source,
                removed_by={
                    "dilution": int(np.sum(dropped & diluted & ~variable)),
                    "variability": int(np.sum(dropped & variable & ~diluted)),
                    "both": int(np.sum(dropped & diluted & variable)),
                },
                contaminated_band_counts=_count_by_radius(dropped, halo.radius, edges),
                star_classes=cut.star_classes,
                n_fallback_stars=cut.star_classes.get("no_gaia_match", 0),
                min_dilution=smallest[0],
                min_variability=smallest[1],
                contaminant_psi=cut.psi,
            )
    return EligibilityReport(**report)


def reached_contaminant_cut(removed: dict[str, np.ndarray]) -> np.ndarray:
    """Pixels that passed every criterion listed before ``contaminated``."""
    names = list(REMOVED_CARDS)
    before = names[: names.index("contaminated")]
    return ~np.any([removed[name] for name in before if name in removed], axis=0)


def explain_no_pixels(
    stage: str, removed: dict[str, np.ndarray], cut: ContaminantCut | None
) -> ValueError:
    """The error to raise when no pixel is left, saying which criteria removed them."""
    counts = count_removed(removed)
    detail = ", ".join(f"{name}={n}" for name, n in counts.items() if n) or "none"
    message = (
        f"No valid halo pixels survived {stage}. Pixels removed per criterion, in order: {detail}."
    )
    smallest = None if cut is None else cut.smallest_ratios(reached_contaminant_cut(removed))
    if cut is None or smallest is None or counts["contaminated"] == 0:
        return ValueError(message)
    in_halo = ~removed.get("beyond_halo", np.zeros(cut.phi.shape, dtype=bool))
    binding = {
        (True, True): "both limits bind",
        (True, False): "the dilution limit binds",
        (False, True): "the variability limit binds",
        (False, False): "no single pixel passes both limits at once",
    }[smallest[0] > cut.dilution_limit, smallest[1] > cut.variability_limit]
    return ValueError(
        f"{message} The per-star contaminant cut removed them: {binding}. The smallest summed "
        f"contaminant-to-halo ratio on any pixel that reached it is {smallest[0]:.3g} "
        f"(dilution limit {cut.dilution_limit:.3g}) and the smallest variability-weighted "
        f"ratio {smallest[1]:.3g} (limit {cut.variability_limit:.3g}); "
        f"{int(np.sum(cut.too_diluted & in_halo))} pixels exceed the first and "
        f"{int(np.sum(cut.too_variable & in_halo))} the second. The catalogue is too "
        "crowded for this target at these limits; the limits are not loosened automatically."
    )


def weight_diagnostics(
    weights: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    report: EligibilityReport,
    eligible: np.ndarray,
    mean_flux: np.ndarray,
    *,
    lightcurve: np.ndarray | None = None,
    pos_corr: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
) -> dict[str, float]:
    """Where the optimiser put its weight, for the FITS header. Reported, never tuned to.

    ``weights``, ``rows``, ``cols`` and ``mean_flux`` (time-mean rate per weighted
    pixel) describe the fitted pixels; ``eligible`` is the 2-D mask of pixels the
    optimiser was offered. Returned fractions are of the total weight.
    ``ELWSPIKE`` is the weight on the brightest 5% of the eligible pixels (the
    diffraction spikes), ``ELCONT`` the contaminant fraction of the weighted flux
    ``sum_i w_i phi_i p_i / sum_i w_i p_i``, ``ELDIL`` the realised dilution
    ``sum_i w_i C_i / sum_i w_i H_i`` of the light curve (``C`` predicted contaminant flux, ``H``
    predicted target halo; weights that are all-finite only), and ``ELPCORR1/2`` the Pearson
    correlation of the light curve with ``POS_CORR1/2`` when those exist.
    """
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    out: dict[str, float] = {}
    if not (total > 0.0 and np.isfinite(total)):
        return out
    w = w / total
    prof = report.profile
    if prof is not None:
        radius = np.hypot(rows - prof.row, cols - prof.col)
        out["ELW10"] = float(w[radius <= 10.0].sum())
        out["ELW20"] = float(w[radius <= 20.0].sum())
        out["ELWHALO"] = float(w[radius <= prof.r_halo].sum())
    if report.strap_mask is not None:
        out["ELWSTRAP"] = float(w[report.strap_mask[rows, cols]].sum())
    if report.median_image is not None and np.any(eligible):
        image = report.median_image
        cut = float(np.nanpercentile(image[eligible], 95.0))
        out["ELWSPIKE"] = float(w[image[rows, cols] >= cut].sum())
    if report.contaminant_fraction is not None:
        phi = report.contaminant_fraction[rows, cols]
        flux = np.asarray(mean_flux, dtype=np.float64)
        denom = float(np.sum(w * flux))
        if denom > 0.0:
            out["ELCONT"] = float(np.sum(w * np.nan_to_num(phi) * flux) / denom)
    if report.contaminant_fraction is not None and report.target_halo is not None:
        # Realised dilution of the light curve: sum_i w_i C_i / sum_i w_i H_i, with
        # C_i = phi_i H_i the predicted contaminant flux and H_i the predicted target halo.
        halo = report.target_halo[rows, cols]
        phi = report.contaminant_fraction[rows, cols]
        denom = float(np.sum(w * halo))
        if denom > 0.0 and np.all(np.isfinite(phi)):
            out["ELDIL"] = float(np.sum(w * phi * halo) / denom)
    if lightcurve is not None:
        lc = np.asarray(lightcurve, dtype=np.float64)
        for name, series in zip(("ELPCORR1", "ELPCORR2"), pos_corr, strict=True):
            if series is None or np.shape(series) != lc.shape:
                continue
            s = np.asarray(series, dtype=np.float64)
            ok = np.isfinite(lc) & np.isfinite(s)
            if int(ok.sum()) > 10 and np.std(lc[ok]) > 0.0 and np.std(s[ok]) > 0.0:
                out[name] = float(np.corrcoef(lc[ok], s[ok])[0, 1])
    return out
