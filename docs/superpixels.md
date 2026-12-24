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

A column that runs off one end is summed only from the star's row to the end that is still on the stamp. halophot warns when it does this, and says which columns and how large the extra error on amplitudes is (one sigma); the header gives it as `SPGAINER` (0.02 means 2 %).

A column runs off an end if its trail has not ended when the stamp does. A trail that ends within 10 rows of the edge has all its charge on the stamp: `"contained"` leaves its column out, to be safe, but `"all"` sums the whole of it.

Try it if the other light curves show no clear oscillations, and `report.to_table()` shows bright columns left out with `DROP_REASON` `edge` or `ccd_edge`. Compare with `"contained"`: where both show a signal, the amplitudes should agree.

### Why only part of the column

A saturated pixel holds one full well, and the surplus charge moves away from the star's row, up and down the column. A brighter star makes a longer trail, while the rows in its middle stay very nearly at one full well (they take about 3 % of a change). So a change in the star's light shows almost only at the two ends of the trail. If one end is off the stamp, the rows between the star's row and that edge hardly change. They would add a constant to the sum, and the signal would then be too small. A trail that reaches CCD row 1 or 2048 runs off that end.

- **The star's row** is a reference row: the median of the middles of the three shortest saturated runs among the columns that run off neither end. (The middle of a long trail drifts away from the star.) Nothing has to divide exactly there: the factor below is measured from that same row.
- **The rows summed** run from there to the end that is on the stamp. `ROW_LO` and `ROW_HI` in the table show them.
- **A factor close to 1.** The two halves of a trail do not respond exactly alike: when a column gets 1 % brighter, one half may get 0.95 % brighter and the other 1.05 %. Each half responds by a nearly fixed fraction `r` of the column's own change, whatever its length, because the split of the charge between the halves changes only slowly with brightness (a split that stayed the same would need no correction). So amplitudes from one half need the factor `1/r`.
- **How the factor is applied.** halophot moves the start of the sum by `1 - r` times the number of rows from the star's row to the end of the saturated rows. Those rows are full, so leaving them out (`r < 1`) lowers the mean by the factor `r`, and the same change becomes `1/r` times larger. The sum stays a plain sum of whole rows.
- **Where `r` comes from.** It is measured on the columns that run off neither end and have at least 45 saturated rows (allowing for the star's motion, `POS_CORR2`). With no such column, a lower half that is kept is given `r` = 0.95, a typical value, and an upper half that is kept is not corrected. `r` is kept between 0.85 and 1.15. It is measured on each target, not fixed, because in TESS data it changes with the star's position on the CCD, and near the bottom it reverses (the upper half then responds less than its column, not more), for reasons that are not known.
- A column that runs off both ends is left out, with `DROP_REASON` `both_ends`. If no column that runs off neither end gives the star's row, a column that runs off is left out as `no_star_row`.

A column of `CLASS` = `EDGE` need not run off an end: its trail may end near the edge, or it may saturate in only one half of the light curve. All its rows are then summed. For every `EDGE` column no cadence is dropped for charge at the ends of the sum, and one with no signal (less scatter from one cadence to the next than the photon noise) is left out as `pinned`.

Everything else is as in `"contained"` mode, and if no column is `EDGE` the two give the same result. The header has `SPMODE = "all"`. If a column summed from the star's row is used, `SPGAIN` is 1.0, `SPGAINM` is `"assumed_star_row"`, and `SPGAINER` is 0.05 times the share of the light curve from those columns: a typical (one sigma) error of the amplitudes.

## Constraints

- *TESS* 20-s and 2-min cadences only. Other missions and cadences are refused.
- Requires background-subtracted flux (`BKGSUB = True`; use `tessbkgd`, or the SPOC background).
- **It does not work with the exact solver.** `superpixels="contained"` (or `"all"`) together with `solver="lp"` raises a `ValueError` (the command line `--superpixels contained --solver lp` exits with a usage error, code 2). The default L-BFGS solver is therefore the only option in this mode (see [Solvers and diagnostics](solvers.md)).
- The signal gain of a contained column is assumed to be 1 (`SPGAIN = 1.0`, `SPGAINM = "assumed_contained_1"`); it is an assumption, not an independently calibrated detector property. With `"all"`, `SPGAINER` adds its approximate (one sigma) error when a column is summed from the star's row ([above](#columns-that-lose-charge-at-the-edge)).
- **Treat amplitudes from saturated columns as good to about 10 %.** On two eclipsing binaries, the saturated columns changed by 4–10 % less than unsaturated pixels away from the trail. The cause is not known, and halophot does not correct for it. It applies to `"contained"` and `"all"` alike.
- **Other stars' light makes amplitudes too small.** If another star is on the stamp, use `remove_contaminants=True`. This applies to every reduction that uses halo pixels, the default included.

## Solver accuracy in this mode

At full-sector length (about 15,000 cadences) the default solver in this mode, with 500 steps (the default before 2.1.0's release), could stop short of the exact optimum of the same problem, by as much as the amplitude of solar-like oscillations. The non-convergence flag (`HALOCONV = False`, usually with `HALOEXIT = "stagnation"` or `"maxiter"`) is expected here and does not tell you how far away you are. The step limit can matter in this mode, so compare with a run at a larger `maxiter`: see [what to do](solvers.md#the-default-solver-and-its-convergence-flag) and the [measured accuracy](solvers.md#measured-accuracy).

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
    | `SPGAIN`, `SPGAINM` | Assumed signal gain (1.0, uncalibrated) and how it was determined. If `"all"` sums a column from the star's row, `SPGAINM` is `assumed_star_row` |
    | `SPGAINER` | Approximate (one sigma) error of `SPGAIN`; only when `"all"` sums a column from the star's row |
    | `SPERRMOD` | The model used for the `FLUX_ERR` column |

- A `SUPERPIXELS` binary-table extension with per-column envelopes, leak fractions and coherent error budgets (with a `SEGMENT` column when the light curve was split).
- `lc.meta["SUPERPIXEL_REPORT"]`, a `SuperpixelReport` whose `.to_table()` gives the same per-column table.

## Should I use it?

See [Which options should I use?](choosing-options.md#contained-column-mode). The tests for this mode use synthetic data only.
