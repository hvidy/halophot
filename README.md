# halophot
[![CI](https://github.com/hvidy/halophot/actions/workflows/github-workflow.yml/badge.svg)](https://github.com/hvidy/halophot/actions/workflows/github-workflow.yml)
[![Licence](https://img.shields.io/badge/license-GPLv3-blue.svg?style=flat)](https://www.gnu.org/licenses/gpl-3.0.html)
[![arXiv](https://img.shields.io/badge/arXiv-1708.07462-blue.svg?style=flat)](https://arxiv.org/abs/1708.07462)
[![arXiv](https://img.shields.io/badge/arXiv-1908.06981-blue.svg?style=flat)](https://arxiv.org/abs/1908.06981)
[![arXiv](https://img.shields.io/badge/arXiv-2602.22472-blue.svg?style=flat)](https://arxiv.org/abs/2602.22472)
[![PyPI version](https://badge.fury.io/py/halophot.svg)](https://badge.fury.io/py/halophot)

## Contributors

Tim White, Benjamin Pope, Jonatan Rudrasingam

## Installation

**`pip install halophot` installs the old v1 package from PyPI** (last release 0.7.6.1), which does not have the API documented here. Install from GitHub; the `dev` branch has everything described in these docs (the `stable` branch is the v2.0.1 release):

```bash
pip install "git+https://github.com/hvidy/halophot.git@dev"
```

or clone this repository, check out `dev`, and run

```bash
pip install -e ".[dev]"
```

Use **Python 3.12 or newer**. Python 3.11 is declared supported, but JAX 0.11 and later need 3.12; on 3.11 pip installs JAX 0.10.x, where a thread pool of 2 or 3 workers running halophot in one process can deadlock in JAX's CPU runtime. Run one extraction per process instead.

For very bright *TESS* stars, prepare the target pixel files with the companion packages [`mundey`](https://github.com/hvidy/mundey) (smear and bleed recalibration) and [`tessbkgd`](https://github.com/hvidy/tessbkgd) (background subtraction), installed from their `dev` branches:

```bash
pip install "mundey[hpc] @ git+https://github.com/hvidy/mundey.git@dev"
pip install "git+https://github.com/hvidy/tessbkgd.git@dev"
```

`sippy` is a separate package, kept in a private repository; it is not needed for anything described here. Details: [docs/install.md](docs/install.md).

## K2 and TESS Halo Photometry

This package implements Total Variation (TV) halo photometry for *Kepler*/*K2* and *TESS* observations of very bright, saturated stars in JAX.

We minimize an objective (by default 1st-order smooth Charbonnier total variation) of a normalized light curve formed as a non-negative weighted sum of unsaturated halo pixels, $w \in \Delta^{M-1}$ ($w_i \ge 0$, $\sum_i w_i = 1$), parameterized directly via symmetric zero-mean softmax logits. This removes pointing-jitter and scattered-light systematics cleanly for *Kepler* targets brighter than $K_p \sim 6$ and saturated *TESS* targets brighter than $T \sim 4$.

## Quickstart

`halophot.extract_halo_lightcurve` accepts a `lightkurve.TargetPixelFile`, a FITS path, or a raw 3D `(N_cad, ny, nx)` array, and returns a `HaloLightCurve` (a `lightkurve.LightCurve` subclass) whose `.to_fits()` writes a `HALOCVER = 1` file with the weight map and solver diagnostics. The example below uses a small synthetic stamp, so it runs without any data:

```python
import numpy as np
import halophot

rng = np.random.default_rng(1)
n_cad, ny, nx = 600, 15, 15
times = 2000.0 + np.arange(n_cad) * 2.0 / 1440.0          # days, 2-minute cadence
yy, xx = np.mgrid[:ny, :nx]
halo = 4.0e4 / (np.hypot(yy - 7, xx - 7) + 1.5) ** 2        # e-/s, falls with radius
star = 1.0 + 2e-3 * np.sin(2 * np.pi * times / 0.1)         # the signal we want back
cube = halo[None] * star[:, None, None]
cube = cube + rng.normal(size=cube.shape) * np.sqrt(cube / 120.0 + 1.0)

lc = halophot.extract_halo_lightcurve(cube, times=times, sky_level=20.0)
print(len(lc), lc.colnames)
print("solver:", lc.meta["HALOEXIT"], "| converged:", lc.meta["HALOCONV"])
```

A raw array needs `times=` and either `sky_level=` (e⁻/s per pixel) or `halo_fraction=None`; a target pixel file supplies the sky itself. The `RuntimeWarning` you will see on this example (the default solver reached its iteration limit) is explained in [Solvers and diagnostics](docs/solvers.md): `converged=False` is common and is not a measure of how accurate the light curve is.

With real data:

<!-- notest -->
```python
import lightkurve as lk
import halophot

tpf = lk.read("tess...-s_tp.fits")
lc = halophot.extract_halo_lightcurve(tpf, sigclip=True)
fig = halophot.plot_diagnostics(lc, tpf)
lc.to_fits("target_halo_lc.fits", overwrite=True)
```

For array-only workflows, call `halophot.optimise_halo(pixels, times)` directly on a 2D `(M, N)` pixel array.

## Which options should I use?

Start with the defaults. Then:

- **Contained-column superpixel mode** (`superpixels="contained"`, *TESS* 20-s and 2-min only) sums saturated bleed columns that stay inside the stamp into extra pixels the optimiser can weight. It is opt-in. Consider it for very bright stars whose halo alone is faint; compare it with the default rather than assuming it is better. It cannot be combined with the exact solver.
- **Exact solver** (`solver="lp"`, CLI `--solver lp`) solves the lag-1 total-variation problem exactly instead of by L-BFGS. It is opt-in, and refuses `sigclip=True`, `lag != 1`, non-`"tv"` objectives, `compute_uncertainty=True` and contained-column mode. Use it as a check on the default.
- **Convergence flag.** With the default solver, `HALOCONV = False` is expected on real, full-length light curves and is not informative. At full-sector length (about 15,000 cadences) the default solver in contained-column mode is 48 to 103 ppm rms from the exact optimum (measured on two real full-sector *TESS* light curves), the same order as solar-like oscillation signals: inspect the power spectrum, and compare options, before drawing conclusions.
- **Before trusting a light curve** check the weight map, the number of eligible pixels and why the others were removed, the sky and halo-model cards, the contamination cards, the dropped cadences and the pointing correlations. The full checklist is in [docs/choosing-options.md](docs/choosing-options.md).

## Documentation

- [Installation](docs/install.md)
- [Tutorial](docs/notebooks/aldebaran.ipynb): a light curve of Aldebaran from public *K2* data
- [A very bright TESS star](docs/bright-tess-star.md): `mundey`, then `tessbkgd`, then `halophot`
- [Which options should I use?](docs/choosing-options.md)
- [Solvers and diagnostics](docs/solvers.md): default and exact solvers, exit reasons, measured accuracy
- [Contained-column superpixel mode](docs/superpixels.md)
- [Pixel eligibility and masking](docs/eligibility.md)
- [Outputs](docs/outputs.md): columns, `halo_quality` bits, FITS header cards
- [Command line](docs/cli.md) (`halo`)
- [Custom JAX objective functions](docs/objectives.md)
- [HPC (Swinburne NT / OzSTAR)](docs/hpc.md)
- [Migrating from v1](docs/migrating.md)
- [How halophot works inside](docs/how-it-works.md)
- [API reference](docs/api.md)

## Licence

We invite anyone interested to use and modify this code under a GPL v3 licence.

## Citation

We request that anyone using this code for photometry of stars observed under the bright star GO programmes in *K2* include White and Pope as coauthors on any publications.

If you use our code, please cite

    White et al. (2017), MNRAS, 471, 2882-2901, arXiv:1708.07462

    Pope et al. (2019), ApJS, 245, 8, arXiv:1908.06981

and

    Rudrasingam et al. (2026), MNRAS, 547, stag413, arXiv:2602.22472

Or use these BibTeX entries:

    @ARTICLE{White2017,
       author = {{White}, T.~R. and {Pope}, B.~J.~S. and {Antoci}, V. and {P{\'a}pics}, P.~I. and
      {Aerts}, C. and {Gies}, D.~R. and {Gordon}, K. and {Huber}, D. and
      {Schaefer}, G.~H. and {Aigrain}, S. and {Albrecht}, S. and {Barclay}, T. and
      {Barentsen}, G. and {Beck}, P.~G. and {Bedding}, T.~R. and {Fredslund Andersen}, M. and
      {Grundahl}, F. and {Howell}, S.~B. and {Ireland}, M.~J. and
      {Murphy}, S.~J. and {Nielsen}, M.~B. and {Silva Aguirre}, V. and
      {Tuthill}, P.~G.},
        title = "{Beyond the Kepler/K2 bright limit: variability in the seven brightest members of the Pleiades}",
      journal = {\mnras},
    archivePrefix = "arXiv",
       eprint = {1708.07462},
     primaryClass = "astro-ph.SR",
     keywords = {asteroseismology, techniques: photometric, stars: early type, stars: variables: general, open clusters and associations: individual: Pleiades},
         year = 2017,
        month = nov,
       volume = 471,
        pages = {2882-2901},
          doi = {10.1093/mnras/stx1050},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2017MNRAS.471.2882W},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
    }

    @ARTICLE{Pope2019,
       author = {{Pope}, Benjamin J.~S. and {White}, Timothy R. and {Farr}, Will M. and {Yu}, Jie and {Greklek-McKeon}, Michael and {Huber}, Daniel and {Aerts}, Conny and {Aigrain}, Suzanne and {Bedding}, Timothy R. and {Boyajian}, Tabetha and {Creevey}, Orlagh L. and {Hogg}, David W.},
        title = "{The K2 Bright Star Survey. I. Methodology and Data Release}",
      journal = {\apjs},
     keywords = {Asteroseismology, Photometry, Astronomical techniques, Eclipsing binary stars, Red giant stars, Variable stars, Astrophysics - Solar and Stellar Astrophysics, Astrophysics - Instrumentation and Methods for Astrophysics},
         year = 2019,
        month = nov,
       volume = {245},
       number = {1},
          eid = {8},
        pages = {8},
          doi = {10.3847/1538-4365/ab3d29},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2019ApJS..245....8P},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
    }

    @ARTICLE{Rudrasingam2026,
       author = {{Rudrasingam}, Jonatan and {Bedding}, Timothy R. and {Pope}, Benjamin J.~S. and {Pedersen}, May Gade and {Lund}, Mikkel N. and {White}, Timothy R. and {Hey}, Daniel},
        title = "{Halo Photometry and Asteroseismology for 98 of the Brightest Stars Observed by TESS}",
      journal = {\mnras},
    archivePrefix = "arXiv",
       eprint = {2602.22472},
     primaryClass = "astro-ph.SR",
         year = 2026,
       volume = {547},
          eid = {stag413},
        pages = {stag413},
          doi = {10.1093/mnras/stag413},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2026MNRAS.547..413R},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
    }
