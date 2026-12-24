# halophot

`halophot` makes light curves of stars so bright that they saturate the *Kepler*, *K2* or *TESS* detector. The saturated pixels at the centre are useless, so it adds up the faint halo of light around them. It chooses how much each pixel counts so that the light curve is as smooth as possible: the star's own changes survive, and the effects of the telescope moving are suppressed.

![Three panels for Aldebaran: the saturated pixels, the weight halophot gives each pixel, and the resulting light curve](images/aldebaran-halo.png)

*Aldebaran in K2, from the [tutorial](notebooks/aldebaran.ipynb): the pixels (saturated columns in pale yellow), the weight of each pixel (grey: not used; yellow: most), and the light curve.*

## Do you need it?

It is step 3 of four: [`mundey`](https://github.com/hvidy/mundey) (calibrate the pixels), then [`tessbkgd`](https://github.com/hvidy/tessbkgd) (subtract the sky), then **`halophot`** (light curve), then [`sippy`](https://github.com/benjaminpope/sippy) (power spectrum).

- *Kepler* and *K2* stars brighter than about *Kp* = 6, and *TESS* stars brighter than about *T* = 4: yes.
- *K2* data: `halophot` is the only one of the first three steps that you need.
- The brightest *TESS* stars: also run `mundey` and `tessbkgd` first ([guide](bright-tess-star.md)).
- Fainter stars: start with the ordinary light curves that `lightkurve` downloads. You probably do not need `halophot`.

## Install

Use Python 3.12, and install from GitHub:

```bash
pip install "git+https://github.com/hvidy/halophot.git@v2.1.0"
```

Do **not** run `pip install halophot`: that gets the old version 1 from PyPI (last release 0.7.6.1), which does not have the function below. [Installation](install.md) covers all four packages.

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

`lc` is a `lightkurve` light curve, so everything in `lightkurve` works on it. The [five-step tutorial](notebooks/aldebaran.ipynb) goes through this slowly, with every figure explained.

For a *TESS* star bright enough to saturate several columns, start with `superpixels="contained"` and follow [the bright-star guide](bright-tess-star.md). No data yet? Try [a made-up star in a plain array](choosing-options.md#your-own-array).

## Is the result good?

Look at the figure from `plot_diagnostics` before you use a light curve.

| | Good | Bad |
|---|---|---|
| Map of weights | Spread over many pixels around an empty centre | Piled on a few pixels, often at the edge |
| Light curve | Varies smoothly, or like the star should | Jumps, ramps or a sawtooth that follows the spacecraft |
| Power spectrum | Peaks that survive a change of options | Peaks at the telescope's own frequencies (47 µHz and its multiples in *K2*) |
| Warnings | Read and understood | A warning that the solver "failed": do not use the light curve |

`maxiter` is the limit on solver steps, 2000 by default. If a light curve gives a warning that the solver reached it, run again with `maxiter=5000` and compare the two. There is a longer [checklist](choosing-options.md#what-to-check-before-you-trust-a-light-curve).

## Where to go next

<div class="grid cards" markdown>

-   :material-school:{ .lg .middle } **[Tutorial](notebooks/aldebaran.ipynb)**

    ---

    A light curve of Aldebaran from public *K2* data, in five steps.

-   :material-white-balance-sunny:{ .lg .middle } **[Very bright TESS stars](bright-tess-star.md)**

    ---

    From the target pixel file to the power spectrum, in four steps.

-   :material-tune:{ .lg .middle } **[Which options?](choosing-options.md)**

    ---

    What to change, and what to check before you trust a light curve.

-   :material-download:{ .lg .middle } **[Installation](install.md)**

    ---

    One command installs all four packages.

</div>

Also: the [command line](cli.md), [migrating from v1](migrating.md), and the technical reference, starting from the [API reference](api.md).

## Contributors

[Tim White](https://github.com/hvidy), [Benjamin Pope](https://github.com/benjaminpope), Jonatan Rudrasingam

## Licence and citation

We invite anyone interested to use and modify this code under a GPL v3 licence. We request that anyone using this code for photometry of stars observed under the bright star GO programmes in *K2* include White and Pope as coauthors on any publications. If you use our code, please cite

- White et al. (2017), MNRAS, 471, 2882, [arXiv:1708.07462](https://arxiv.org/abs/1708.07462)
- Pope et al. (2019), ApJS, 245, 8, [arXiv:1908.06981](https://arxiv.org/abs/1908.06981)
- Rudrasingam et al. (2026), MNRAS, 547, stag413, [arXiv:2602.22472](https://arxiv.org/abs/2602.22472)

The BibTeX entries are in the [README](https://github.com/hvidy/halophot#citation).
