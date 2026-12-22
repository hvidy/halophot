# How halophot works inside

This page is for someone who wants to change the code. `halophot.extract_halo_lightcurve` in `lightcurve.py` is the place to start reading: it calls the steps below in order.

| Step | What happens | Module |
|---|---|---|
| 1 | Read the target pixel file, in e⁻/s | `stamp.py`, `tpf.py` |
| 2 | Choose the pixels and cadences to use | `masking.py` |
| 3 | Sum saturated columns, if asked to | `superpixels.py` |
| 4 | Find the weights | `optimise.py` |
| 5 | Work out the uncertainties | `noise.py` |
| 6 | Build the light curve and write the file | `output.py` |

With `split_times`, `segments.py` splits the observation, steps 2 to 5 run on each part, and the parts are joined.

## Where to look to change a thing

| To change | Look in |
|---|---|
| an option for choosing pixels, or its default | `MaskConfig` in `config.py` |
| an option of the solver, or its default | `OptimConfig` in `optimise.py` |
| the order in which pixels and cadences are removed | `build_halo_masks` in `masking.py` |
| the sky level, or how scattered light is found | `sky.py` |
| how cosmic rays are found and repaired | `cosmic_rays.py` |
| the fit to the star's halo | `halo_profile.py` |
| which other stars are on the stamp | `catalogue.py` |
| how much light of other stars is allowed | `contaminants.py`, and `variability.py` for how much each star may vary |
| the report of what was removed | `eligibility.py` |
| what is minimised | `objectives.py`, or add your own with [`register_objective`](objectives.md) |
| how it is minimised | `lbfgs.py` (default) or `lp.py` (exact) |
| which cadences `sigclip` leaves out | `clipping.py` |
| the diagnostic figure | `plotting.py` |
| header cards and quality flags | `output.py` |
| the `halo` command | `cli.py` |

## Leave these alone

- `_contract.py` and `_precision.py` are shared with `mundey` and `tessbkgd`, which carry their own copies. The three packages have to agree on them, and no test here notices if they stop doing so.
- `halo_tools.py` and `halo_objectives.py` are version 1. They are kept so that old scripts give the same numbers.

## After a change

Run the tests with `pytest` and the style check with `ruff check src tests`. If a change is not meant to alter results, extract one light curve before and after it and compare them with `np.array_equal`. The numbers should be identical, not just close.
