"""halophot: Kepler/K2 and TESS halo photometry in JAX."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import re
from typing import Any

name = "halophot"
__version__ = "2.1.0"

# jaxlib 0.10.x is the newest release that installs on Python 3.11 (0.11 needs 3.12).
# It can deadlock in the XLA CPU runtime when the intra-op thread pool has 2 or 3
# threads, which a 2- or 3-core machine gets: the host waits forever in
# ``jax.device_get`` while a compiled kernel runs (pool sizes 1, 4, 6 and 8 and
# JAX 0.12 are fine; 0.11 was not tested and is left alone). Turning off XLA's
# concurrency-optimized CPU scheduler avoids it. The flag is read when JAX starts its
# CPU backend, so it only takes effect if it is in ``XLA_FLAGS`` before the first JAX
# computation in the process (importing jax is fine); if JAX has already computed
# something before ``halophot`` is imported, set the flag in the environment yourself.
# A per-kernel ``compiler_options`` setting does not reach it.
#
# XLA aborts the process on a flag it does not know, and jaxlib first knows this one
# in 0.4.30 (0.4.29 and earlier abort), which jax>=0.4.30 alone does not guarantee.
# The jaxlib version is read from the package metadata so that a bare
# ``import halophot`` stays lazy and does not import jax.
_CPU_SCHEDULER_FLAG = "xla_cpu_enable_concurrency_optimized_scheduler"
# Either of these already set by the user means leave the scheduler alone (the first
# is a deprecated alias that would overwrite the second).
_USER_SCHEDULER_PATTERN = rf"(?:^|\s)--(?:{_CPU_SCHEDULER_FLAG}|xla_cpu_scheduler_type)(?:=|\s|$)"


def _jax_release(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in version.split(".")[:3]:
        match = re.match(r"\d+", piece)
        if match is None:
            break
        parts.append(int(match.group()))
    return tuple(parts)


def _xla_flags_with_cpu_scheduler_workaround(
    xla_flags: str | None, jaxlib_version: str
) -> str | None:
    """Return ``XLA_FLAGS`` with the small-pool deadlock workaround added, or ``None``.

    ``None`` means leave the environment alone: jaxlib is outside ``[0.4.30, 0.11)``
    (or its version cannot be read), or the caller already chose a CPU scheduler,
    which we never override.
    """
    if not (0, 4, 30) <= _jax_release(jaxlib_version) < (0, 11):
        return None
    current = xla_flags or ""
    if re.search(_USER_SCHEDULER_PATTERN, current):
        return None
    return f"{current} --{_CPU_SCHEDULER_FLAG}=false".strip()


def _apply_cpu_scheduler_workaround() -> None:
    try:
        jaxlib_version = importlib.metadata.version("jaxlib")
    except importlib.metadata.PackageNotFoundError:
        return
    new = _xla_flags_with_cpu_scheduler_workaround(os.environ.get("XLA_FLAGS"), jaxlib_version)
    if new is not None:
        os.environ["XLA_FLAGS"] = new


_apply_cpu_scheduler_workaround()

__all__ = [
    "HaloFitResult",
    "HaloLightCurve",
    "MaskConfig",
    "OBJECTIVES",
    "OptimConfig",
    "PixelQuality",
    "__version__",
    "build_ensemble_cbvs",
    "cotrend_lightcurve",
    "extract_halo_lightcurve",
    "halo_tpf",
    "halo_tpf_tess",
    "load_tess_spoc_cbvs",
    "optimise_halo",
    "plot_diagnostics",
    "read_weightmap",
    "read_weightmap_err",
    "register_objective",
    "write_fits",
]

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "_contract",
        "_precision",
        "cbv",
        "cli",
        "halo_objectives",
        "halo_tools",
        "lightcurve",
        "masking",
        "objectives",
        "optimise",
        "simplex",
        "superpixels",
    }
)

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    # Public __all__ symbols
    "HaloFitResult": (".optimise", "HaloFitResult"),
    "HaloLightCurve": (".lightcurve", "HaloLightCurve"),
    "MaskConfig": (".masking", "MaskConfig"),
    "OBJECTIVES": (".objectives", "OBJECTIVES"),
    "OptimConfig": (".optimise", "OptimConfig"),
    "PixelQuality": ("._contract", "PixelQuality"),
    "build_ensemble_cbvs": (".cbv", "build_ensemble_cbvs"),
    "cotrend_lightcurve": (".cbv", "cotrend_lightcurve"),
    "extract_halo_lightcurve": (".lightcurve", "extract_halo_lightcurve"),
    "halo_tpf": (".halo_tools", "halo_tpf"),
    "halo_tpf_tess": (".halo_tools", "halo_tpf_tess"),
    "load_tess_spoc_cbvs": (".cbv", "load_tess_spoc_cbvs"),
    "optimise_halo": (".optimise", "optimise_halo"),
    "plot_diagnostics": (".lightcurve", "plot_diagnostics"),
    "read_weightmap": ("._contract", "read_weightmap"),
    "read_weightmap_err": ("._contract", "read_weightmap_err"),
    "register_objective": (".objectives", "register_objective"),
    "write_fits": (".lightcurve", "write_lightcurve_fits"),
    # Backwards-compatible contract / precision / helper attributes (not in __all__)
    "BkgCovariance": ("._contract", "BkgCovariance"),
    "HALOCVER": ("._contract", "HALOCVER"),
    "HaloMaskResult": (".masking", "HaloMaskResult"),
    "SuperpixelReport": (".superpixels", "SuperpixelReport"),
    "SuperpixelUnit": (".superpixels", "SuperpixelUnit"),
    "build_halo_masks": (".masking", "build_halo_masks"),
    "build_superpixel_units": (".superpixels", "build_superpixel_units"),
    "cadence_scaled_savgol_window": (".optimise", "cadence_scaled_savgol_window"),
    "cadence_scaled_sigclip_mask": (".optimise", "cadence_scaled_sigclip_mask"),
    "cast_tree": ("._precision", "cast_tree"),
    "charbonnier_abs": (".objectives", "charbonnier_abs"),
    "column_orthogonal_smear_weights": (".lightcurve", "column_orthogonal_smear_weights"),
    "compute_coherent_flux_err": (".lightcurve", "compute_coherent_flux_err"),
    "in_float64": ("._precision", "in_float64"),
    "infer_bkg_poly_order": ("._contract", "infer_bkg_poly_order"),
    "mask_background_stars": (".masking", "mask_background_stars"),
    "orbit_block_jackknife": (".optimise", "orbit_block_jackknife"),
    "pack_bkg_chol": ("._contract", "pack_bkg_chol"),
    "read_bkg_covariance": ("._contract", "read_bkg_covariance"),
    "read_bkgsub_state": ("._contract", "read_bkgsub_state"),
    "read_pixel_quality": ("._contract", "read_pixel_quality"),
    "read_segment_scales": ("._contract", "read_segment_scales"),
    "read_smear_err": ("._contract", "read_smear_err"),
    "read_split_times": ("._contract", "read_split_times"),
    "remove_stars": (".masking", "remove_stars"),
    "resolve_cache_dir": ("._contract", "resolve_cache_dir"),
    "run_in": ("._precision", "run_in"),
    "write_lightcurve_fits": (".lightcurve", "write_lightcurve_fits"),
}


def __getattr__(attr: str) -> Any:
    if attr in _LAZY_ATTRS:
        mod_name, obj_name = _LAZY_ATTRS[attr]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, obj_name)
    if attr in _LAZY_SUBMODULES:
        return importlib.import_module(f".{attr}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
