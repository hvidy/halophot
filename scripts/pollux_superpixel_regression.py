"""Pollux (TIC 423088367) sector 20 contained-column superpixel diagnostic.

This is a diagnostic to be inspected by eye, not a test: it has no pass/fail gates.

Runs ``extract_halo_lightcurve`` on Pollux S20 with ``superpixels="none"`` and
``superpixels="contained"``, prints the offered/EDGE column split, high-frequency
lag-1 scatter, the oscillation-band excess RMS and peak frequency of each light
curve, and the solver convergence cards, and saves both power spectra to
``pollux_s20_spectra.npz`` (``--out`` to change) for plotting. Judge the spectra
yourself: the peak frequency is a raw smoothed maximum on top of a red-noise
background, so it is only a rough guide.

At full-sector length the default L-BFGS solver does not converge (``HALOCONV`` is
False); see the README note on the contained mode.

Pass ``--data-dir`` pointing either to a directory containing ``sub_flux.npy``,
``cal_flux.npy``, and ``meta.npz`` (or a single ``*.fits`` TPF), or directly to
a *TESS* TPF FITS file:

    python scripts/pollux_superpixel_regression.py --data-dir /path/to/pollux_s20
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import lightkurve as lk
import numpy as np
from astropy.io import fits
from astropy.timeseries import LombScargle
from lightkurve.targetpixelfile import TessTargetPixelFile

from halophot.lightcurve import extract_halo_lightcurve

EXPECTED_CONTAINED_COLS: list[int] = [9, 10, 11, 12, 15, 16]
EXPECTED_EDGE_COLS: list[int] = [13, 14]
DAY_TO_MUHZ: float = 1e6 / 86400.0


def load_pollux_s20_tpf(data_path: str | Path) -> TessTargetPixelFile:
    """Load Pollux S20 from a FITS TPF file or a directory with ``sub_flux.npy``/``cal_flux.npy``/``meta.npz``."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Pollux S20 data path does not exist: {path}")

    if path.is_file():
        tpf = lk.read(path)
        if not isinstance(tpf, TessTargetPixelFile):
            raise TypeError(f"Expected TessTargetPixelFile, got {type(tpf).__name__}.")
        return tpf

    sub_path = path / "sub_flux.npy"
    cal_path = path / "cal_flux.npy"
    meta_path = path / "meta.npz"
    if sub_path.is_file() and cal_path.is_file() and meta_path.is_file():
        sub_flux = np.asarray(np.load(sub_path), dtype=np.float32)
        cal_flux = np.asarray(np.load(cal_path), dtype=np.float32)
        bkg_flux = (cal_flux - sub_flux).astype(np.float32)
        n_cad, ny, nx = sub_flux.shape
        meta = np.load(meta_path, allow_pickle=True)

        def _pick(keys: tuple[str, ...]) -> np.ndarray | None:
            for k in keys:
                if k in meta.files:
                    return np.asarray(meta[k])
            return None

        times_raw = _pick(("time", "times", "times_btjd", "btjd", "t"))
        if times_raw is None:
            times = 1842.0 + np.arange(n_cad, dtype=np.float64) * (120.0 / 86400.0)
        else:
            times = np.asarray(times_raw, dtype=np.float64)

        flux_err_raw = _pick(("flux_err", "FLUX_ERR"))
        if flux_err_raw is not None and flux_err_raw.shape == sub_flux.shape:
            flux_err = np.asarray(flux_err_raw, dtype=np.float32)
        else:
            dt_sec = 120.0
            pos_diffs = np.diff(times[np.isfinite(times)])
            pos_diffs = pos_diffs[pos_diffs > 0.0]
            if pos_diffs.size > 0:
                dt_sec = float(np.median(pos_diffs)) * 86400.0
            flux_err = np.sqrt(np.maximum(cal_flux, 0.0) / max(dt_sec, 1.0)).astype(np.float32)

        pc1 = _pick(("pos_corr1", "POS_CORR1", "pc1"))
        pc2 = _pick(("pos_corr2", "POS_CORR2", "pc2"))
        qual = _pick(("quality", "QUALITY", "Q"))
        cadno = _pick(("cadenceno", "CADENCENO"))

        dim_str = f"({nx},{ny})"
        cols = [
            fits.Column("TIME", "D", unit="BJD - 2457000, days", array=times),
            fits.Column(
                "CADENCENO",
                "J",
                array=np.asarray(cadno, dtype=np.int32)
                if cadno is not None
                else np.arange(1, n_cad + 1, dtype=np.int32),
            ),
            fits.Column("FLUX", f"{ny * nx}E", unit="e-/s", dim=dim_str, array=sub_flux),
            fits.Column("FLUX_ERR", f"{ny * nx}E", unit="e-/s", dim=dim_str, array=flux_err),
            fits.Column("FLUX_BKG", f"{ny * nx}E", unit="e-/s", dim=dim_str, array=bkg_flux),
            fits.Column(
                "QUALITY",
                "J",
                array=np.asarray(qual, dtype=np.int32)
                if qual is not None
                else np.zeros(n_cad, dtype=np.int32),
            ),
            fits.Column(
                "POS_CORR1",
                "E",
                unit="pixel",
                array=np.asarray(pc1, dtype=np.float32)
                if pc1 is not None
                else np.zeros(n_cad, dtype=np.float32),
            ),
            fits.Column(
                "POS_CORR2",
                "E",
                unit="pixel",
                array=np.asarray(pc2, dtype=np.float32)
                if pc2 is not None
                else np.zeros(n_cad, dtype=np.float32),
            ),
        ]
        prim = fits.PrimaryHDU()
        prim.header["MISSION"] = "TESS"
        prim.header["TELESCOP"] = "TESS"
        prim.header["INSTRUME"] = "TESS Photometer"
        prim.header["OBJECT"] = "TIC 423088367"
        prim.header["TICID"] = 423088367
        prim.header["SECTOR"] = 20
        prim.header["HALOCVER"] = 1
        prim.header["BKGSUB"] = True

        tbl_hdu = fits.BinTableHDU.from_columns(cols, name="PIXELS")
        tbl_hdu.header["BJDREFI"] = 2457000
        tbl_hdu.header["BJDREFF"] = 0.0
        tbl_hdu.header["TIMEDEL"] = 120.0 / 86400.0
        tbl_hdu.header["HALOCVER"] = 1
        tbl_hdu.header["BKGSUB"] = True

        ap_hdu = fits.ImageHDU(data=np.ones((ny, nx), dtype=np.int32), name="APERTURE")
        return TessTargetPixelFile(fits.HDUList([prim, tbl_hdu, ap_hdu]))

    fits_files = sorted(path.glob("*.fits"))
    if len(fits_files) == 1:
        tpf = lk.read(fits_files[0])
        if not isinstance(tpf, TessTargetPixelFile):
            raise TypeError(f"Expected TessTargetPixelFile, got {type(tpf).__name__}.")
        return tpf

    raise FileNotFoundError(
        f"Expected sub_flux.npy + cal_flux.npy + meta.npz or a single .fits TPF in {path}."
    )


def _sigma_hf(times: np.ndarray, flux: np.ndarray) -> float:
    ok = np.isfinite(times) & np.isfinite(flux)
    t = times[ok]
    f = flux[ok]
    f = f / float(np.median(f))
    dt = np.diff(t)
    dt_med = float(np.median(dt[dt > 0.0]))
    step_ok = (dt > 0.0) & (dt <= 1.25 * dt_med)
    dy = np.diff(f)[step_ok]
    med = float(np.median(dy))
    return float(1.482602218505602 * np.median(np.abs(dy - med)) / math.sqrt(2.0))


def _oscillation_metrics(
    times: np.ndarray,
    flux: np.ndarray,
    *,
    df_day: float | None = None,
) -> tuple[float, float, np.ndarray, float]:
    """Return ``(nu_max_uhz, excess_rms_ppm, excess_band_psd, df_uhz)`` from a Lomb-Scargle PSD.

    The PSD is normalized by Parseval's theorem over the *full* one-sided band
    ``(0, f_Nyquist]`` so that it integrates to the time-domain variance; only the
    ``[20, 450]`` uHz part is then used. ``df_day`` fixes the frequency grid so that two
    light curves can be compared bin by bin.
    """
    ok = np.isfinite(times) & np.isfinite(flux)
    t = times[ok]
    y = flux[ok]
    y = (y / float(np.median(y)) - 1.0) * 1e6

    if df_day is None:
        df_day = 1.0 / (4.0 * max(float(t[-1] - t[0]), 1.0))
    dt_med_day = float(np.median(np.diff(t)))
    f_nyq_day = 0.5 / dt_med_day
    freqs_full = np.arange(df_day, f_nyq_day, df_day)
    df_uhz = float(df_day * DAY_TO_MUHZ)

    ls = LombScargle(t, y, normalization="psd")
    power_full = ls.power(freqs_full, method="fast")
    psd_full = power_full * (float(np.var(y)) / max(float(np.sum(power_full) * df_uhz), 1e-30))
    band = (freqs_full * DAY_TO_MUHZ >= 20.0) & (freqs_full * DAY_TO_MUHZ < 450.0)
    freqs_uhz = freqs_full[band] * DAY_TO_MUHZ
    psd = psd_full[band]

    bg_mask = (freqs_uhz >= 250.0) & (freqs_uhz <= 400.0)
    white_bg = float(np.median(psd[bg_mask]))

    nu_mask = (freqs_uhz >= 40.0) & (freqs_uhz <= 160.0)
    f_nu = freqs_uhz[nu_mask]
    ex_nu = np.maximum(psd[nu_mask] - white_bg, 0.0)
    # Gaussian smoothing (sigma = 8 uHz) for robust peak centroid.
    dist2 = np.square(f_nu[:, None] - f_nu[None, :])
    kern = np.exp(-0.5 * dist2 / (8.0**2))
    kern /= np.sum(kern, axis=1, keepdims=True)
    smooth_ex = kern @ ex_nu
    nu_max = float(f_nu[int(np.argmax(smooth_ex))])

    amp_mask = (freqs_uhz >= 60.0) & (freqs_uhz <= 120.0)
    ex_band = psd[amp_mask] - white_bg
    excess_var = max(float(np.sum(ex_band) * df_uhz), 0.0)
    excess_rms = math.sqrt(excess_var)

    return nu_max, excess_rms, ex_band, df_uhz


def _paired_bootstrap_sigma(
    ex_a: np.ndarray, ex_b: np.ndarray, df_uhz: float, *, n_boot: int = 500, seed: int = 20261220
) -> float:
    """Std of ``rms_a - rms_b`` over frequency-block resamples shared by both spectra.

    Both light curves are extractions of the same stellar signal, so their excess power is
    strongly correlated; resampling the same blocks for each keeps that covariance.
    """
    blk = 4  # 4 oversampled bins = 1 independent resolution element
    n = min(ex_a.size, ex_b.size)
    n_blocks = max(1, n // blk)
    ba = ex_a[: n_blocks * blk].reshape(n_blocks, blk)
    bb = ex_b[: n_blocks * blk].reshape(n_blocks, blk)
    rng = np.random.default_rng(seed)
    diff = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        draw = rng.integers(0, n_blocks, size=n_blocks)
        ra = math.sqrt(max(float(np.sum(ba[draw]) * df_uhz), 0.0))
        rb = math.sqrt(max(float(np.sum(bb[draw]) * df_uhz), 0.0))
        diff[k] = ra - rb
    return float(np.std(diff))


def run_pollux_regression(data_path: str | Path) -> dict[str, Any]:
    """Run the Pollux S20 diagnostic and return all measured metrics."""
    tpf = load_pollux_s20_tpf(data_path)
    lc_halo = extract_halo_lightcurve(tpf, superpixels="none")
    lc_sp = extract_halo_lightcurve(tpf, superpixels="contained")

    report = lc_sp.meta["SUPERPIXEL_REPORT"]
    offered_cols = [u.col for u in report.units if u.offered]
    edge_cols = [u.col for u in report.units if u.classification == "EDGE"]

    t_h = np.asarray(lc_halo.time.value, dtype=np.float64)
    f_h = np.asarray(getattr(lc_halo.flux, "value", lc_halo.flux), dtype=np.float64)
    inl_h = np.asarray(lc_halo["inlier_mask"], dtype=bool)

    t_s = np.asarray(lc_sp.time.value, dtype=np.float64)
    f_s = np.asarray(getattr(lc_sp.flux, "value", lc_sp.flux), dtype=np.float64)
    inl_s = np.asarray(lc_sp["inlier_mask"], dtype=bool)

    sig_halo = _sigma_hf(t_h[inl_h], f_h[inl_h])
    sig_sp = _sigma_hf(t_s[inl_s], f_s[inl_s])

    span = max(float(t_h[inl_h][-1] - t_h[inl_h][0]), float(t_s[inl_s][-1] - t_s[inl_s][0]))
    df_day = 1.0 / (4.0 * max(span, 1.0))
    nu_halo, amp_halo, ex_halo, df_uhz = _oscillation_metrics(t_h[inl_h], f_h[inl_h], df_day=df_day)
    nu_sp, amp_sp, ex_sp, _ = _oscillation_metrics(t_s[inl_s], f_s[inl_s], df_day=df_day)
    sigma_boot = _paired_bootstrap_sigma(ex_sp, ex_halo, df_uhz)

    return {
        "offered_cols": offered_cols,
        "edge_cols": edge_cols,
        "spncont": int(lc_sp.meta["SPNCONT"]),
        "spnedge": int(lc_sp.meta["SPNEDGE"]),
        "sigma_hf_halo_ppm": sig_halo * 1e6,
        "sigma_hf_sp_ppm": sig_sp * 1e6,
        "nu_max_halo_uhz": nu_halo,
        "nu_max_sp_uhz": nu_sp,
        "amp_halo_ppm": amp_halo,
        "amp_sp_ppm": amp_sp,
        "sigma_boot_ppm": sigma_boot,
        "lc_halo": lc_halo,
        "lc_sp": lc_sp,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data-dir",
        required=True,
        help="Path to the Pollux S20 data directory or TPF FITS file.",
    )
    ap.add_argument("--out", default="pollux_s20_spectra.npz", help="Output .npz for the spectra.")
    args = ap.parse_args()
    res = run_pollux_regression(args.data_dir)

    print(f"Offered contained columns ({res['spncont']}): {res['offered_cols']}")
    print(f"Excluded EDGE columns ({res['spnedge']}): {res['edge_cols']}")
    print(
        f"sigma_HF: contained = {res['sigma_hf_sp_ppm']:.1f} ppm, "
        f"halo-only = {res['sigma_hf_halo_ppm']:.1f} ppm"
    )
    print(
        f"nu_max: contained = {res['nu_max_sp_uhz']:.1f} uHz, "
        f"halo-only = {res['nu_max_halo_uhz']:.1f} uHz"
    )
    print(
        f"Excess RMS [60, 120] uHz: contained = {res['amp_sp_ppm']:.1f} ppm, "
        f"halo-only = {res['amp_halo_ppm']:.1f} ppm "
        f"(paired sigma_boot = {res['sigma_boot_ppm']:.1f} ppm)"
    )

    for tag, key in (("halo-only", "lc_halo"), ("contained", "lc_sp")):
        m = res[key].meta
        print(
            f"Solver ({tag}): n_cad={len(res[key])}, HALOCONV={m.get('HALOCONV')}, "
            f"HALOEXIT={m.get('HALOEXIT')}, HALONIT={m.get('HALONIT')}, "
            f"HALOKKT={m.get('HALOKKT')}, HALOKTOL={m.get('HALOKTOL')}"
        )

    if res["offered_cols"] != EXPECTED_CONTAINED_COLS or res["edge_cols"] != EXPECTED_EDGE_COLS:
        print(
            f"NOTE: expected contained {EXPECTED_CONTAINED_COLS} and EDGE "
            f"{EXPECTED_EDGE_COLS}; check the column split above."
        )

    out: dict[str, np.ndarray] = {}
    for tag, key in (("halo", "lc_halo"), ("contained", "lc_sp")):
        lc = res[key]
        t = np.asarray(lc.time.value, dtype=np.float64)
        f = np.asarray(getattr(lc.flux, "value", lc.flux), dtype=np.float64)
        ok = np.asarray(lc["inlier_mask"], dtype=bool) & np.isfinite(t) & np.isfinite(f)
        y = (f[ok] / float(np.median(f[ok])) - 1.0) * 1e6
        df_day = 1.0 / (4.0 * max(float(t[ok][-1] - t[ok][0]), 1.0))
        freq = np.arange(df_day, 0.5 / float(np.median(np.diff(t[ok]))), df_day)
        pw = LombScargle(t[ok], y, normalization="psd").power(freq, method="fast")
        df_uhz = df_day * DAY_TO_MUHZ
        out[f"time_{tag}"] = t[ok]
        out[f"flux_ppm_{tag}"] = y
        out[f"freq_uhz_{tag}"] = freq * DAY_TO_MUHZ
        out[f"psd_ppm2_per_uhz_{tag}"] = pw * (
            float(np.var(y)) / max(float(np.sum(pw) * df_uhz), 1e-30)
        )
    np.savez(args.out, **out)
    print(f"Saved light curves and power spectra to {args.out}; inspect them by eye.")


if __name__ == "__main__":
    main()
