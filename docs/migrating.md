# Migrating from v1

`halophot` v2 uses pure-JAX optimisation (`jax`, `numpy`, `scipy`, `astropy` and `lightkurve`; no `optax`, `equinox` or `optimistix`). The v1 entry points `halo_tpf`, `halo_tpf_tess`, `do_lc` and the `deathstar=...` argument remain available but are deprecated (they emit `DeprecationWarning`); `deathstar` maps to `remove_contaminants`.

| v1 | v2 |
|---|---|
| `halo_tpf(...)` / `halo_tpf_tess(...)` and `.do_lc(...)` | `halophot.extract_halo_lightcurve(tpf, ...)` |
| `deathstar=True` | `remove_contaminants=True` |
| the `--legacy-tv` flag | A deprecated no-op: weights are optimised directly on the simplex |

Note that `pip install halophot` still installs v1; see [Installation](install.md).

Structured options replace long argument lists: masking in `halophot.MaskConfig` ([Pixel eligibility](eligibility.md)), solver settings in `halophot.OptimConfig` ([Solvers](solvers.md)). Either can be passed whole (`mask_config=`, `optim_config=`) or field by field as keyword arguments.

Compared with v1 and with v2.0, the pixel selection has changed in v2.1.0: pixels are now selected by physical criteria (a halo-bearing floor and a per-star contaminant rule) rather than a fixed `minflux` cut and a local-contrast contaminant rule, and `STRAP_COL` pixels are no longer excluded. A raw array now needs `sky_level=` (e⁻/s per pixel), or `halo_fraction=None`, because the first criterion compares the halo with the sky. To reproduce the old selection, use the settings given under [Quality flags](eligibility.md#quality-flags).
