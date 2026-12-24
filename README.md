# halophot

[![CI](https://github.com/hvidy/halophot/actions/workflows/github-workflow.yml/badge.svg)](https://github.com/hvidy/halophot/actions/workflows/github-workflow.yml)
[![Licence](https://img.shields.io/badge/license-GPLv3-blue.svg?style=flat)](https://www.gnu.org/licenses/gpl-3.0.html)
[![arXiv](https://img.shields.io/badge/arXiv-1708.07462-blue.svg?style=flat)](https://arxiv.org/abs/1708.07462)
[![arXiv](https://img.shields.io/badge/arXiv-1908.06981-blue.svg?style=flat)](https://arxiv.org/abs/1908.06981)
[![arXiv](https://img.shields.io/badge/arXiv-2602.22472-blue.svg?style=flat)](https://arxiv.org/abs/2602.22472)
[![PyPI version](https://badge.fury.io/py/halophot.svg)](https://badge.fury.io/py/halophot)

`halophot` makes light curves of stars so bright that they saturate the *Kepler*, *K2* or *TESS* detector. The saturated pixels at the centre are useless, so it adds up the faint halo of light around them. It chooses how much each pixel counts so that the light curve is as smooth as possible: the star's own changes survive, and the effects of the telescope moving are suppressed.

![Three panels for Aldebaran: the saturated pixels, the weight halophot gives each pixel, and the resulting light curve](docs/images/aldebaran-halo.png)

*Aldebaran in K2, from the [tutorial](docs/notebooks/aldebaran.ipynb): the pixels (saturated columns in pale yellow), the weight of each pixel (grey: not used; yellow: most), and the light curve.*

## Do you need it?

It is step 3 of four: [`mundey`](https://github.com/hvidy/mundey) (calibrate the pixels), then [`tessbkgd`](https://github.com/hvidy/tessbkgd) (subtract the sky), then **`halophot`** (light curve), then [`sippy`](https://github.com/benjaminpope/sippy) (power spectrum).

- *Kepler* and *K2* stars brighter than about *Kp* = 6, and *TESS* stars brighter than about *T* = 4: yes.
- *K2* data: `halophot` is the only one of the first three steps that you need.
- The brightest *TESS* stars: also run `mundey` and `tessbkgd` first ([guide](docs/bright-tess-star.md)).
- Fainter stars: start with the ordinary light curves that `lightkurve` downloads. You probably do not need `halophot`.

## Install

Use Python 3.12, and install from GitHub:

```bash
pip install "git+https://github.com/hvidy/halophot.git@v2.1.0"
```

Do **not** run `pip install halophot`: that gets the old version 1 from PyPI (last release 0.7.6.1), which does not have the function below. [Installation](docs/install.md) covers all four packages.

## Your first light curve

This uses public *K2* data of Aldebaran. It downloads the pixels, makes the light curve, plots it and saves it. It takes about two minutes.

<!-- notest -->
```python
import lightkurve as lk
import matplotlib.pyplot as plt
import halophot

search = lk.search_targetpixelfile("EPIC 200173843", mission="K2", campaign=13)
tpf = search.download()
lc = halophot.extract_halo_lightcurve(tpf, sigclip=True)   # ignore outliers
halophot.plot_diagnostics(lc, tpf)
plt.show()
lc.to_fits("aldebaran_halo_lc.fits", overwrite=True)
```

`lc` is a `lightkurve` light curve, so everything in `lightkurve` works on it. The [five-step tutorial](docs/notebooks/aldebaran.ipynb) goes through this slowly, with every figure explained.

For a *TESS* star bright enough to saturate several columns, start with `superpixels="contained"` and follow [the bright-star guide](docs/bright-tess-star.md). No data yet? Try [a made-up star in a plain array](docs/choosing-options.md#your-own-array).

## Is the result good?

Look at the figure from `plot_diagnostics` before you use a light curve.

| | Good | Bad |
|---|---|---|
| Map of weights | Spread over many pixels around an empty centre | Piled on a few pixels, often at the edge |
| Light curve | Varies smoothly, or like the star should | Jumps, ramps or a sawtooth that follows the spacecraft |
| Power spectrum | Peaks that survive a change of options | Peaks at the telescope's own frequencies (47 µHz and its multiples in *K2*) |
| Warnings | Read and understood | A warning that the solver "failed": do not use the light curve |

`maxiter` is the limit on solver steps, 2000 by default. If a light curve gives a warning that the solver reached it, run again with `maxiter=5000` and compare the two. There is a longer [checklist](docs/choosing-options.md#what-to-check-before-you-trust-a-light-curve).

## More

- [Tutorial](docs/notebooks/aldebaran.ipynb): a light curve of Aldebaran from public *K2* data
- [A very bright TESS star](docs/bright-tess-star.md): `mundey`, then `tessbkgd`, then `halophot`, then `sippy`
- [Which options should I use?](docs/choosing-options.md)
- [Installation](docs/install.md), [command line](docs/cli.md) (`halo`), [migrating from v1](docs/migrating.md)

API and technical reference:

- [API reference](docs/api.md)
- [Solvers and diagnostics](docs/solvers.md)
- [Saturated columns (superpixels)](docs/superpixels.md)
- [Pixel selection (eligibility)](docs/eligibility.md)
- [Outputs](docs/outputs.md)
- [Custom objectives](docs/objectives.md)
- [HPC](docs/hpc.md)
- [How halophot works inside](docs/how-it-works.md)

Using an AI assistant? Point it to [AGENTS.md](AGENTS.md).

## Contributors

Tim White, Benjamin Pope, Jonatan Rudrasingam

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
