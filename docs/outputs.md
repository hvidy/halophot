# Outputs

`extract_halo_lightcurve` returns a `halophot.HaloLightCurve`, a `lightkurve.LightCurve` subclass. Everything below except the `centroid_col` and `centroid_row` columns is also written by `lc.to_fits(path)`. The examples continue from [the made-up star](choosing-options.md#your-own-array).

## Columns

```python
import numpy as np

print(lc.colnames)
print("dropped cadences (NaN flux):", int(np.sum(~np.isfinite(lc.flux.value))))
```

| Column | Meaning |
|---|---|
| `time` | Cadence times |
| `flux` | Light curve, normalised to unit mean (with `normalize=False`, the weighted sum of the pixel fluxes in their native units) |
| `flux_err` | Uncertainty of each point, from the detector noise |
| `centroid_col`, `centroid_row` | Weight-averaged centroid of the weighted pixels, per cadence |
| `inlier_mask` | `False` for cadences that `sigclip` left out of the weight fit (all `True` without `sigclip`) |
| `halo_quality` | What `halophot` itself did to each cadence (next section) |
| `cadenceno`, `quality` | Only for a target pixel file: its cadence numbers and quality flags (`CADENCENO` and `QUALITY` in the saved file) |
| `pos_corr1`, `pos_corr2` | Only for a target pixel file that has them: the pointing offsets |
| `flux_err_empirical` | Only with [saturated columns](superpixels.md) (`superpixels="contained"` or `"all"`): an empirically scaled uncertainty. If you read the saved file back with `lightkurve`, this column is called `flux_err_emp` |

A cadence that `halophot` dropped has `flux = NaN` and a nonzero `halo_quality`. The input's own `QUALITY` column, if any, is passed through unchanged.

To read a saved file back:

<!-- notest -->
```python
import lightkurve as lk
import halophot

lc = lk.read("my_star_halo_lc.fits")
weights = halophot.read_weightmap("my_star_halo_lc.fits")
```

## `halo_quality` bits

```python
from halophot.lightcurve import HaloQuality

q = np.asarray(lc["halo_quality"]).astype(int)
for flag in HaloQuality:
    if flag != HaloQuality.NONE:
        print(f"{flag.name:20s} {int(flag):4d}  {int(np.sum((q & flag) != 0)):5d} cadences")
```

| Bit | Name | Meaning |
|---|---|---|
| 1 | `GLARE` | Dropped: scattered light rose too fast or too high to be subtracted cleanly (some is always present, and is subtracted with the sky) |
| 2 | `COSMIC_RAY_CADENCE` | Dropped: a cosmic ray dominated the whole stamp |
| 4 | `SIGCLIP_OUTLIER` | Kept, but left out of the weight fit and the normalisation (`sigclip=True`) |
| 8 | `PIXEL_REPAIRED` | Kept: a halo pixel was interpolated across a cosmic-ray hit |
| 16 | `INPUT_EXCLUDED` | Dropped before masking: non-finite time or an excluded *TESS* `QUALITY` bit |
| 32 | `MASK_DROPPED` | Dropped by the masking stage without a stated cause |
| 64 | `PIXEL_GLITCH` | Dropped: a halo pixel was non-finite or below `minflux` |
| 128 | `POINTING_OUTLIER` | Dropped: pointing far from the median, or a non-finite `POS_CORR` |
| 256 | `SUPERPIXEL_INVALID` | Dropped: an offered superpixel's outer rows left its validity envelope (contained-column mode only) |

## Technical details

### Checks recorded in the file

Each name below, except `WEIGHTMAP_ERR`, is a primary-header card of the saved file. In memory, `HALOEXIT` and `HALOCONV` are in `lc.meta`; all the others are in the dictionary `lc.meta["ELIGIBILITY"]`.

- **Solver:** `HALOEXIT` and `HALOCONV`. `converged=False` is common and is not a measure of accuracy; see [Solvers and diagnostics](solvers.md#the-default-solver-and-its-convergence-flag).
- **Weights:** `ELWSTRAP` (share on strap columns) and `ELWSPIKE` (share on the diffraction spikes).
- **Eligible pixels:** `ELNELIG`, and the `ELR…` cards for why the others were removed.
- **Sky and halo model:** `HALOSKY`, `ELSKYN` (how many cadences the sky came from; 0 means your `sky_level` argument), `HALORH` (the eligibility radius) and `HALOFRAC`. A wrong `sky_level` moves the eligibility radius.
- **Contamination, if a catalogue was used:** `ELDIL`, `ELCONT`, `ELNFALLB` and `CATFROMW` (1 means the catalogue could not be registered to the image).
- **Pointing:** `ELPCORR1` and `ELPCORR2`. A large correlation with `POS_CORR` means that pointing jitter is still in the light curve.
- **Weight stability:** `compute_uncertainty=True` computes a block-jackknife uncertainty on the pixel weights (`lc.meta["WEIGHTMAP_ERR"]`; in the saved file it is an image extension, read with `halophot.read_weightmap_err`). It tells you how stable the weights are, not the photometric error, which is `flux_err`. It cannot be used with `solver="lp"`.

`halophot.write_fits(lc, path)` is the lower-level writer behind `lc.to_fits`: it writes the same file except the `HALO_QUALITY` column and the solver `HALO*` header cards.

### `lc.meta`

| Key | Meaning |
|---|---|
| `WEIGHTMAP` | `(ny, nx)` pixel weights (`(n_segments, ny, nx)` when the light curve was split with `split_times`); zero for pixels that were not offered |
| `WEIGHTMAP_ERR` | The weight uncertainty from the orbit block jackknife, with `compute_uncertainty=True` |
| `ELIGIBILITY` | Dictionary of the pixel-eligibility cards, see [Pixel eligibility](eligibility.md#what-is-reported) |
| `SUPERPIXEL_REPORT` | A `SuperpixelReport`, in contained-column mode |
| `HALOCONV`, `HALOEXIT`, `HALONIT`, `HALOKKT`, `HALOKTOL`, `HALOLINI`, `HALOLFIN`, `HALONPAS` | Solver outcome of the pass that produced the weights |
| `HALO_OBJ`, `HALO_LAG`, `BKGSUB` | Objective, lag, and whether the input was background-subtracted |

```python
for key in ("HALOCONV", "HALOEXIT", "HALONIT", "HALOKKT", "HALOKTOL", "HALONPAS"):
    print(f"{key:9s}", lc.meta[key])
```

### FITS file layout

`lc.to_fits(path)` writes a `HALOCVER = 1` file: a primary header, a `LIGHTCURVE` table (`TIME`, `FLUX`, `FLUX_ERR`, `INLIER_MASK`, `HALO_QUALITY`, and `POS_CORR1`/`POS_CORR2` and `FLUX_ERR_EMP` when present), a `WEIGHTMAP` image, and, when they exist, `WEIGHTMAP_ERR`, `SPLIT_TIMES`, `SEGMENT_SCALES` and `SUPERPIXELS` extensions. `halophot.read_weightmap(path)` and `halophot.read_weightmap_err(path)` read the weight maps back from a light curve or a file.

The primary header cards `halophot` adds:

| Cards | Meaning |
|---|---|
| `HALOCVER` | Contract version (1) |
| `HALO_OBJ`, `HALO_LAG` | Objective and lag |
| `HALOCONV` | `True` if the solver met its KKT tolerance. **Not a measure of accuracy**; see [Solvers and diagnostics](solvers.md) |
| `HALOEXIT` | Why the solver stopped: `kkt`, `stagnation`, `line_search`, `maxiter`, `failed`, or `lp_optimal` for the exact solver |
| `HALONIT`, `HALOKKT`, `HALOKTOL` | Steps taken (HiGHS iterations for the exact solver), final KKT gap and its tolerance |
| `HALOLINI`, `HALOLFIN` | Objective at the start and end of the final pass (smoothed for the default solver, exact for `solver="lp"`) |
| `HALONPAS` | Solver passes: 2 means a refit after sigma clipping |
| `HALO1CNV`, `HALO1EXT`, `HALO1NIT`, `HALO1KKT`, `HALO1LIN`, `HALO1LFN` | The same, for pass 1 of a sigma-clipped fit |
| `HALONSEG` | Segments fitted; for a split light curve the solver cards describe the worst segment |
| `NCRPIX` | Halo pixel samples repaired for cosmic rays |
| `EL…`, `HALORH`, `HALOAMP`, `HALOALPH`, `HALOC0`, `HALOSKY`, `HALOFRAC`, `CAT…`, `DILLIM`, `VARLIM`, `SIGPHOT`, … | Pixel eligibility; see [Pixel eligibility](eligibility.md#what-is-reported) |
| `SP…` | Contained-column mode; see [Contained-column superpixel mode](superpixels.md#what-is-added-to-the-output) |

Cards whose value is not finite are skipped, because FITS headers cannot hold them.
