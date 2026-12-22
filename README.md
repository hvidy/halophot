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

**`pip install halophot` installs the old v1 package from PyPI** (last release 0.7.6.1), which does not have the functions described here. Install this version from GitHub:

```bash
pip install "git+https://github.com/hvidy/halophot.git@v2.1.0"
```

Use **Python 3.12 or newer**. For Python 3.11, a development install, and the companion packages [`mundey`](https://github.com/hvidy/mundey) and [`tessbkgd`](https://github.com/hvidy/tessbkgd) that prepare *TESS* files of very bright stars, see [docs/install.md](docs/install.md).

## What it does

A very bright star saturates the detector: its central pixels overflow and cannot be used. The faint halo of light around them can. `halophot` adds up the halo pixels, giving each one a weight. The weights are never negative and add up to one, and they are chosen to make the light curve as smooth as possible from one image to the next. This works because the star's own changes appear in every pixel and cannot be weighted away, while the effects of the telescope moving and of scattered light differ from pixel to pixel and can.

It is meant for *Kepler* and *K2* stars brighter than about $K_p = 6$, and *TESS* stars brighter than about $T = 4$. The mathematics is in [Solvers and diagnostics](docs/solvers.md).

## Quickstart

Load a target pixel file, extract the light curve, look at the result and save it:

<!-- notest -->
```python
import lightkurve as lk
import halophot

tpf = lk.read("tess...-s_tp.fits")
lc = halophot.extract_halo_lightcurve(tpf, sigclip=True)
fig = halophot.plot_diagnostics(lc, tpf)
lc.to_fits("target_halo_lc.fits", overwrite=True)
```

`lc` is a `lightkurve` light curve, so everything in `lightkurve` works on it. The [tutorial](docs/notebooks/aldebaran.ipynb) does this for Aldebaran, with public *K2* data.

Without any data at hand, try a small made-up star. An array has no times and no sky level of its own, so you give both:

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
```

You will see a warning that the solver "did not converge". That is common and is not an error: [Solvers and diagnostics](docs/solvers.md#the-default-solver-and-its-convergence-flag) says what it means and what to do.

Start with the default options. [Which options should I use?](docs/choosing-options.md) explains the others, and lists what to check before you trust a light curve.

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
