"""Flag cadences that stand out from their neighbours in time."""

from __future__ import annotations

import numpy as np
from astropy.stats import mad_std, sigma_clip


def cadence_scaled_sigclip_mask(
    flux: np.ndarray,
    times: np.ndarray | None = None,
    *,
    dt_days: float | None = None,
    window_days: float = 0.02,
    sigma_lower: float = 10.0,
    sigma_upper: float = 3.0,
    gap_factor: float = 3.0,
) -> np.ndarray:
    """Return a boolean inlier mask using a gap-aware local leave-one-out median detector.

    Scales the local half-width to ``window_days`` via
    ``half_width = clamp(round(0.5 * window_days / dt_days), 3, 15)`` so a
    default ``window_days = 0.02`` (~29 min) yields ``half_width = 15`` at 20 s
    (catching 5-cadence 100 s bursts cleanly) and ``half_width = 7`` at 2 min,
    while preserving multi-hour eclipses and never bridging downlink gaps.
    """
    y = np.asarray(flux, dtype=np.float64)
    n_cad = y.shape[0]
    t_arr = np.asarray(times, dtype=np.float64) if times is not None else None
    fin_mask = np.isfinite(y) if t_arr is None else (np.isfinite(y) & np.isfinite(t_arr))

    if n_cad < 3:
        return fin_mask.copy()

    fin_idx = np.flatnonzero(fin_mask)
    if fin_idx.size == 0:
        return np.zeros(n_cad, dtype=bool)

    if dt_days is None:
        if t_arr is not None:
            diffs = np.diff(t_arr[fin_idx])
            pos = diffs[diffs > 0.0]
            dt_val = float(np.median(pos)) if pos.size > 0 else (1.0 / 48.0)
        else:
            dt_val = 1.0 / 48.0
    else:
        dt_val = float(dt_days)

    if not np.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f"dt_days must be finite and > 0, got {dt_val!r}.")
    if not np.isfinite(window_days) or window_days <= 0.0:
        raise ValueError(f"window_days must be finite and > 0, got {window_days!r}.")

    hw = max(3, min(15, int(round(0.5 * float(window_days) / dt_val))))
    nbr_offsets = np.concatenate(
        [np.arange(-hw, 0, dtype=np.intp), np.arange(1, hw + 1, dtype=np.intp)]
    )

    if t_arr is not None:
        breaks = np.flatnonzero(np.diff(t_arr[fin_idx]) > gap_factor * dt_val) + 1
    else:
        breaks = np.flatnonzero(np.diff(fin_idx) > 1) + 1
    segments = np.split(fin_idx, breaks)

    baseline = np.full(n_cad, np.nan, dtype=np.float64)
    for seg in segments:
        seg_len = seg.size
        if seg_len == 0:
            continue
        ys = y[seg]
        if seg_len < 5:
            baseline[seg] = float(np.median(ys))
            continue

        b_seg = np.empty(seg_len, dtype=np.float64)
        hw_seg = min(hw, (seg_len - 1) // 2)
        offsets_seg = (
            nbr_offsets
            if hw_seg == hw
            else np.concatenate(
                [np.arange(-hw_seg, 0, dtype=np.intp), np.arange(1, hw_seg + 1, dtype=np.intp)]
            )
        )
        centres = np.arange(hw_seg, seg_len - hw_seg, dtype=np.intp)
        if centres.size > 0:
            b_seg[centres] = np.median(ys[centres[:, None] + offsets_seg[None, :]], axis=1)

        # Robust local Theil-Sen linear prediction near segment boundaries.
        ts = t_arr[seg] if t_arr is not None else np.arange(seg_len, dtype=np.float64)
        edge_win = min(seg_len, max(7, 2 * hw_seg + 1))
        edge_indices = list(range(hw_seg)) + list(range(seg_len - hw_seg, seg_len))
        for j in edge_indices:
            lo = max(0, min(j - edge_win // 2, seg_len - edge_win))
            hi = lo + edge_win
            others = np.array([k for k in range(lo, hi) if k != j], dtype=np.intp)
            to = ts[others]
            yo = ys[others]
            dt_mat = to[:, None] - to[None, :]
            dy_mat = yo[:, None] - yo[None, :]
            upper = np.triu(np.abs(dt_mat) > 0.0, k=1)
            slope = float(np.median(dy_mat[upper] / dt_mat[upper])) if np.any(upper) else 0.0
            b_seg[j] = float(np.median(yo + slope * (ts[j] - to)))

        baseline[seg] = b_seg

    inliers = np.zeros(n_cad, dtype=bool)
    fin_all = fin_mask & np.isfinite(baseline)
    if np.any(fin_all):
        clipped = sigma_clip(
            y[fin_all] - baseline[fin_all],
            sigma_lower=sigma_lower,
            sigma_upper=sigma_upper,
            stdfunc=mad_std,
        )
        inliers[fin_all] = ~np.ma.getmaskarray(clipped)
    return inliers
