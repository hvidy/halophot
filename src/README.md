# Source Code

Package sources live under `src/halophot/`.

Extraction, in the order in which it happens:

- `lightcurve.py`: `extract_halo_lightcurve`, the list of steps from a target pixel file to a light curve.
- `stamp.py`: reads the file, in e-/s.
- `masking.py`: `build_halo_masks`, the ordered list of steps that choose pixels and cadences.
- `superpixels.py`: sums the bleed columns that stay inside the stamp (`superpixels="contained"`).
- `optimise.py`: `optimise_halo`, which finds the weights.
- `noise.py`: the error of the light curve, including errors that pixels share.
- `segments.py`: fits each side of `split_times` and joins them.
- `output.py`: `HaloLightCurve`, `HALO_QUALITY`, the header cards and the FITS file.
- `plotting.py`: `plot_diagnostics`.
- `cli.py`: the `halo` command.

Choosing pixels:

- `config.py`: `MaskConfig`, the options of the masking, and their defaults.
- `observation.py`: the data of one stamp, read block by block, and the images made from it.
- `tpf.py`: units, exposure, WCS and target magnitude read from a target pixel file.
- `sky.py`: sky level, pixels with only sky, and scattered light.
- `cosmic_rays.py`: cosmic-ray hits in fast cadences.
- `halo_profile.py`: position of the target and the power law of its halo.
- `catalogue.py`: catalogue stars on the stamp (query, proper motion, projection), `mask_background_stars` and `remove_stars`.
- `variability.py`: assumed variability of a field star, from *Gaia*.
- `contaminants.py`: light of the field stars in every pixel, and the limits on it.
- `eligibility.py`: the report of what was removed and why.
- `superpixel_report.py`: the same for the summed columns.

Finding weights:

- `objectives.py`: the functions of the light curve that can be minimised, and `register_objective`.
- `simplex.py`: weights that are positive and add up to one, as free parameters.
- `lbfgs.py`: the default solver.
- `lp.py`: the exact solver (`solver="lp"`).
- `clipping.py`: outlying cadences (`sigclip=True`).
- `shot_noise.py`: the least variance the detector allows.
- `cbv.py`: removing trends that several stars share.

Shared with the sibling packages, and not to be changed here:

- `_contract.py`: the `HALOCVER = 1` FITS format and cache paths.
- `_precision.py`: 64-bit arithmetic in JAX (`@in_float64`).

Legacy, kept so that version 1 scripts give the same numbers:

- `halo_tools.py`: `do_lc`, `halo_tpf`, `halo_tpf_tess` and their plots.
- `halo_objectives.py`: version 1 names of the objectives.

`_warn.py` makes warnings point at the user's own line. `__init__.py` lists the public names.
