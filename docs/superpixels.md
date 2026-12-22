# Contained-column superpixel mode

Most of the light of a very bright star falls in saturated columns, which `halophot` leaves out by default. This mode adds up each saturated column that fits inside the stamp and uses these totals too; this page gives the rules.

This is an opt-in mode for *TESS* 20-second and 2-minute data of very bright stars. It is off by default (`superpixels="none"`).

## What it does

In the default mode, saturated pixels (the star's core and its bleed columns) are not used at all. For a very bright star the saturated columns carry most of the photons. In contained-column mode, each saturated column whose bleed trail ends well inside the stamp and well clear of the CCD edges is summed (after background subtraction) into one fixed **column superpixel**. These superpixels are offered to the optimiser alongside the eligible unsaturated halo pixels of the remaining columns, and the optimiser weights them like any other pixel.

A column is offered only if all of these hold:

- its bleed envelope (the fixed rule-E1 row envelope) ends before the outer 10 rows of the stamp, in the full sector and in both chronological half-sectors, and stays clear of CCD rows 1 and 2048;
- it has a single contiguous saturated run: columns with several disconnected saturated runs are skipped with a warning, while unresolved binaries that share one contiguous saturated run form one blended unit;
- it is not at the CCD edge.

Columns whose envelope reaches the stamp boundary are reported as `EDGE`, and are not offered in this mode (but see [below](#columns-that-lose-charge-at-the-edge) for `superpixels="all"`). If no column qualifies, no unit is offered, and the light curve and weights are bit-for-bit identical to the default mode.

Per-cadence checks on the outer five rows of each offered column's envelope drop the affected cadences (setting `HALO_QUALITY` bit 256, `HaloQuality.SUPERPIXEL_INVALID`); a column that would need more than 5 % of its cadences dropped is rejected.

## Using it

It needs a real *TESS* target pixel file (it uses the saturation, pixel-quality and CCD-position information in it), so there is no synthetic runnable example here.

<!-- notest -->
```python
import lightkurve as lk
import halophot

tpf = lk.read("tess...-s_tp.fits")      # a 20-s or 2-min TESS target pixel file
lc = halophot.extract_halo_lightcurve(tpf, superpixels="contained", sigclip=True)

report = lc.meta["SUPERPIXEL_REPORT"]
print(report.to_table())                # one row per candidate column
```

On the command line it is available only in `--hlsp-fits` mode:

```bash
halo tess...-s_tp.fits --hlsp-fits --superpixels contained
```

`MaskConfig(full_well_rate=...)` (in e⁻/s; Python only) overrides the CCD full-well electron rate used in the saturation logic.

## Columns that lose charge at the edge

For the very brightest stars, the columns with much of the light can run off the stamp or the CCD, and `superpixels="contained"` leaves them out. `superpixels="all"` (command line `--superpixels all`) sums those too:

<!-- notest -->
```python
lc = halophot.extract_halo_lightcurve(tpf, superpixels="all")
```

**The amplitudes you then measure are lower limits.** The sum of such a column still follows the star, but some of its charge is lost, so it follows only part of each change in brightness. You do not know how much is missing: the solver looks for the smoothest light curve, a column that has lost charge looks smoother, and so it can take most of the weight. The amplitudes can then be much smaller than the true ones. halophot warns when such a column is used.

Try it if the other light curves show no clear oscillations, and `report.to_table()` shows bright columns left out with `DROP_REASON` `edge` or `ccd_edge`. Use it to find frequencies, not to measure amplitudes.

The columns concerned are those with `CLASS` = `EDGE` in the table (this includes a column that saturates in only one half of the light curve). For them:

- no cadence is dropped for charge at the ends of the sum, so every finite cadence is used;
- a column that is full from top to bottom carries no signal, and is dropped as `pinned`: every row saturated in most cadences, or less scatter from one cadence to the next than the photon noise.

Everything else is as in `"contained"` mode, and if no column is `EDGE` the two give the same result. The header has `SPMODE = "all"`. If an `EDGE` column is used, its gain is below 1 by an unknown amount, so there is no `SPGAIN` card and `SPGAINM` is `"lower_limit"`.

## Constraints

- *TESS* 20-s and 2-min cadences only. Other missions and cadences are refused.
- Requires background-subtracted flux (`BKGSUB = True`; use `tessbkgd`, or the SPOC background).
- **It does not work with the exact solver.** `superpixels="contained"` (or `"all"`) together with `solver="lp"` raises a `ValueError` (the command line `--superpixels contained --solver lp` exits with a usage error, code 2). The default L-BFGS solver is therefore the only option in this mode (see [Solvers and diagnostics](solvers.md)).
- The signal gain of a contained column is assumed to be 1 (`SPGAIN = 1.0`, `SPGAINM = "assumed_contained_1"`); it is an assumption, not an independently calibrated detector property. No gain is given when `"all"` uses an `EDGE` column ([above](#columns-that-lose-charge-at-the-edge)).

## Solver accuracy in this mode

At full-sector length (about 15,000 cadences) the default solver in this mode, with the default 500 steps, can stop short of the exact optimum of the same problem, by as much as the amplitude of solar-like oscillations. The non-convergence flag (`HALOCONV = False`, usually with `HALOEXIT = "stagnation"` or `"maxiter"`) is expected here and does not tell you how far away you are. The step limit can matter in this mode, so compare with a run at a larger `maxiter`: see [what to do](solvers.md#the-default-solver-and-its-convergence-flag) and the [measured accuracy](solvers.md#measured-accuracy).

## What is added to the output

When the mode is active:

- `lc["flux_err_empirical"]` (FITS column `FLUX_ERR_EMP`): an empirically scaled uncertainty, alongside the detector-model `flux_err`.
- Primary-header `SP*` cards (each card's comment in the file gives the same description):

    | Cards | Meaning |
    |---|---|
    | `SPMODE` | Superpixel mode (`none`, `contained` or `all`) |
    | `SPFW`, `SPFWSRC` | Full-well rate (e⁻/s) used, and where it came from |
    | `SPNSAT`, `SPNCONT`, `SPNDROP`, `SPNEDGE`, `SPNCCDE` | Saturated columns inspected; contained units offered; contained units dropped by the quality gates; `EDGE` columns (with `"all"`, whether used or not); columns reaching CCD row 1 or 2048. The first equals the sum of the next three |
    | `SPNHALO`, `SPNINV` | Unsaturated halo pixels offered; cadences dropped for an envelope excursion |
    | `SPFCONT`, `SPFEDGE`, `SPFHALO` | Fraction of the stamp flux in offered units, in excluded edge columns, and in eligible halo pixels |
    | `SPWCONT`, `SPWHALO` | Share of the light-curve flux from superpixels and from halo pixels |
    | `SPSIGHF`, `SPSIGPH`, `SPSCATF` | Measured lag-1 scatter; median detector-model relative `flux_err`; their ratio |
    | `SPOOS12`, `SPOOS21` | Out-of-sample relative scatter, first half to second half and back |
    | `SPPC1R`, `SPPC2R`, `SPPC1HP`, `SPPC2HP` | Correlation of the raw and the high-pass light curve with `POS_CORR1` and `POS_CORR2` |
    | `SPGAIN`, `SPGAINM` | Assumed signal gain (1.0, uncalibrated) and how it was determined. If `"all"` uses an `EDGE` column: no `SPGAIN`, and `SPGAINM` is `lower_limit` |
    | `SPERRMOD` | The model used for the `FLUX_ERR` column |

- A `SUPERPIXELS` binary-table extension with per-column envelopes, leak fractions and coherent error budgets (with a `SEGMENT` column when the light curve was split).
- `lc.meta["SUPERPIXEL_REPORT"]`, a `SuperpixelReport` whose `.to_table()` gives the same per-column table.

## Should I use it?

See [Which options should I use?](choosing-options.md#contained-column-mode). The tests for this mode use synthetic data only.
