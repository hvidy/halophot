# halophot: instructions for AI agents

`halophot` makes light curves of very bright, saturated *Kepler*, *K2* and *TESS* stars from the halo of pixels around them. It is step 3 of `mundey` -> `tessbkgd` -> `halophot` -> `sippy`.

## Using it on a star

Install from PyPI. You need Python 3.11 or later: on an older Python, `pip` silently installs an old version of `halophot`. `pip install sippy` gets an unrelated package: the one here is `sippy-astro`. For all four, see [docs/install.md](docs/install.md).

```bash
pip install halophot
```

```python
import halophot
import lightkurve as lk

tpf = lk.read("clean_tp.fits")            # or any target pixel file
lc = halophot.extract_halo_lightcurve(tpf, sigclip=True)  # add superpixels=... as below
halophot.plot_diagnostics(lc, tpf, save_path="diagnostics.png")
lc.to_fits("star_halo_lc.fits", overwrite=True)
```

- The function is `extract_halo_lightcurve`. `halo_tpf` and `.halo()` are version 1.
- If it is a very bright *TESS* star, run `mundey`, then `tessbkgd`, first ([guide](docs/bright-tess-star.md)). *K2* needs neither.
- Run each step in its own Python process, because memory of an earlier step is not given back. Save with `.to_fits(...)` and read it back with `lightkurve.read`.
- If several columns are saturated (*TESS* 20-second or 2-minute data only), start with `superpixels="contained"`. It also uses the total light of each saturated column that fits inside the stamp.
- Otherwise keep the default, `superpixels="none"` (halo pixels only).
- If `"contained"` shows no clear oscillations, try `"all"`. Its amplitudes have an extra error of a few per cent (header `SPGAINER`).
- If a warning says that the step limit `maxiter` was reached, run again with a larger one than the default and compare the two light curves.
- Report amplitudes from saturated columns with an error of about 10 %. Frequencies are not affected.
- `sigclip=True` only marks outliers. Drop them before a power spectrum: `lc = lc[lc["inlier_mask"]]`.
- When you report a result, name the reduction: `superpixels`, `sigclip`, solver and any other option you set.

### Do not

- Do not detrend, high-pass filter or bin the light curve before `sippy`.
- Do not tune options until a peak appears. If an option changes the result, report every version you tried.
- Do not silence warnings. Tell the user what each one means, in plain words.
- Do not commit data files, calibration files, or unpublished light curves and results: the repository is public.

### Check before you trust the result

- Open `diagnostics.png` and describe it to the user. Code that runs without an error is not a success.
- Weights spread over many halo pixels, not piled on a few.
- No jumps or ramps in the light curve that follow the spacecraft. Do not trust slow drifts over days.
- How many cadences were dropped, and why (`lc["halo_quality"]`).
- A warning that the solver "failed" means that the light curve must not be used.
- The full list is in [docs/choosing-options.md](docs/choosing-options.md#what-to-check-before-you-trust-a-light-curve).

## Changing the code

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,docs]"
pytest                    # 12 to 16 minutes on GitHub, which runs it on every pull request
ruff check src tests      # a few seconds
mkdocs build --strict     # about half a minute
```

The design is described in [docs/how-it-works.md](docs/how-it-works.md), and every module in [src/README.md](src/README.md).

- Do not edit `_contract.py` or `_precision.py` alone. A test pins their checksums, and `mundey` and `tessbkgd` carry their own copies, so all three must change together.
- A test limits some solver helpers in `optimise.py` to fewer than 45 lines of code (comments not counted).
- A pure clean-up must not change any number. Extract one light curve before and after, and compare with `np.array_equal(..., equal_nan=True)`.
- The version 1 code (`halo_tools.py`, `halo_objectives.py`) must keep giving the same numbers. Parts of the newer modules feed it.
- Do not loosen a test's tolerance to make it pass.
- Pull requests go to `dev`.
