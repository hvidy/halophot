# Source Code

Package sources live under `src/halophot/`:

- `__init__.py`: package metadata and public exports.
- `_precision.py`: locally scoped `@in_float64` JAX precision helpers.
- `_contract.py`: versioned `HALOCVER = 1` FITS contract readers, writers (`WEIGHTMAP`, `WEIGHTMAP_ERR`, `SPLIT_TIMES`), and HPC cache path utilities.
- `_warn.py`: `warn_user`, a warning that points at the user's own line.
- `simplex.py`: singularity-free $\mathcal{O}(M)$ Helmert isometric log-ratio (ILR) transforms and Charnes–Cooper flux-share bijection.
- `objectives.py`: gap-masked Charbonnier total variation (`tv`, `tv_o2`), $\mathcal{O}(N)$ `jax.lax.scan` `tv_exp`, `l2v`, `l3v`, `owl`, photon-noise regularization, and `legacy_tv=True` compatibility.
- `optimise.py`: `optimistix.LBFGS` and `zodiax.optimisation` solvers, rank-guarded Gauss–Newton Fisher preconditioning, cadence-scaled Savitzky–Golay clipping, and orbit block-jackknife weight uncertainties.
- `masking.py`: `build_halo_masks`, the ordered list of steps that choose pixels and cadences.
- `config.py`: `MaskConfig`, the options of those steps, and their defaults.
- `observation.py`: the data of one stamp, read block by block in e-/s, and the images made from it.
- `sky.py`: sky level, pixels with only sky, and scattered light.
- `cosmic_rays.py`: cosmic-ray hits in fast cadences.
- `halo_profile.py`: position of the target and the power law of its halo.
- `catalogue.py`: catalogue stars on the stamp (query, proper motion, projection), `mask_background_stars` and `remove_stars`.
- `variability.py`: assumed variability of a field star, from *Gaia*.
- `contaminants.py`: light of the field stars in every pixel, and the limits on it.
- `eligibility.py`: the report of what was removed and why.
- `tpf.py`: units, exposure, WCS and target magnitude read from a target pixel file.
- `lightcurve.py`: functional `lightkurve` API (`extract_halo_lightcurve`) and unified coherent `flux_err` propagation (`compute_coherent_flux_err`).
- `halo_objectives.py`: legacy softmax total-variation objective functions in JAX.
- `halo_tools.py`: legacy halo photometry extraction (`do_lc`, `halo_tpf`, `halo_tpf_tess`) and diagnostic plotting routines.
- `cli.py`: `halo` command-line interface (classic and `--hlsp-fits` HLSP modes).
