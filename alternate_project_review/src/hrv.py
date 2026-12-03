"""
hrv.py - Thin wrappers over neurokit2 for HRV metrics.
Compatible with neurokit2 >= 0.2.x API.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import neurokit2 as nk

_HRV_FREQ_METHOD = "welch"


def _rr_to_ms(rr_s: np.ndarray) -> np.ndarray:
    return (np.asarray(rr_s, dtype=float) * 1000.0).clip(100, 3000)


def compute_hrv(rr_s: np.ndarray) -> dict:
    """
    Compute HRV from RR series in seconds.
    Returns dict with nan on failure.
    """
    nan_dict = {k: np.nan for k in
                ["mean_hr","sdnn","rmssd","pnn50",
                 "lf","hf","lf_hf","sd1","sd2","samplen"]}

    rr_ms = _rr_to_ms(rr_s)
    if len(rr_ms) < 20:
        return nan_dict

    try:
        # neurokit2 accepts a Series or DataFrame column named "RRI"
        rri_df = pd.DataFrame({"RRI": rr_ms})

        td = nk.hrv_time(rri_df, sampling_rate=1000)

        try:
            fd = nk.hrv_frequency(rri_df, sampling_rate=1000,
                                   psd_method=_HRV_FREQ_METHOD)
        except Exception as e:
            print(f"[hrv] frequency-domain failed: {e}")
            fd = None

        try:
            nl = nk.hrv_nonlinear(rri_df, sampling_rate=1000)
        except Exception as e:
            print(f"[hrv] nonlinear failed: {e}")
            nl = None

        def _get(df, *cols):
            if df is None:
                return np.nan
            for c in cols:
                if c in df.columns:
                    v = float(df[c].iloc[0])
                    return v if np.isfinite(v) else np.nan
            return np.nan

        return {
            "mean_hr": 60000.0 / _get(td, "HRV_MeanNN"),
            "sdnn"   : _get(td, "HRV_SDNN"),
            "rmssd"  : _get(td, "HRV_RMSSD"),
            "pnn50"  : _get(td, "HRV_pNN50"),
            "lf"     : _get(fd, "HRV_LF"),
            "hf"     : _get(fd, "HRV_HF"),
            "lf_hf"  : _get(fd, "HRV_LFHF"),
            "sd1"    : _get(nl, "HRV_SD1"),
            "sd2"    : _get(nl, "HRV_SD2"),
            "samplen": _get(nl, "HRV_SampEn"),
        }
    except Exception as e:
        print(f"[hrv] compute_hrv error: {e}")
        return nan_dict


HRV_METRICS = ["mean_hr","sdnn","rmssd","pnn50","lf","hf","lf_hf","sd1","sd2","samplen"]


def hrv_per_patient(true_rr_list, pred_rr_list, pids=None) -> pd.DataFrame:
    """One row per (patient, metric): true value vs value from predicted series."""
    rows = []
    for k, (t_rr, p_rr) in enumerate(zip(true_rr_list, pred_rr_list)):
        t_hrv, p_hrv = compute_hrv(t_rr), compute_hrv(p_rr)
        for m in HRV_METRICS:
            rows.append({"pid": pids[k] if pids is not None else k, "metric": m,
                         "true": t_hrv[m], "pred": p_hrv[m]})
    return pd.DataFrame(rows)


def hrv_error_table(true_rr_list, pred_rr_list, pids=None) -> pd.DataFrame:
    """Per-metric abs error, relative error (%) and Pearson r across patients."""
    per = hrv_per_patient(true_rr_list, pred_rr_list, pids)
    rows = []
    for m in HRV_METRICS:
        d  = per[per.metric == m]
        tv, pv = d["true"].to_numpy(float), d["pred"].to_numpy(float)
        ok = np.isfinite(tv) & np.isfinite(pv)
        if ok.sum() < 2:
            rows.append({"metric": m, "true_mean": np.nan, "pred_mean": np.nan,
                         "abs_error": np.nan, "rel_error_pct": np.nan, "pearson_r": np.nan})
            continue
        err = np.abs(tv[ok] - pv[ok])
        r = float(np.corrcoef(tv[ok], pv[ok])[0, 1]) if ok.sum() >= 3 else np.nan
        rows.append({"metric": m, "true_mean": tv[ok].mean(), "pred_mean": pv[ok].mean(),
                     "abs_error": err.mean(),
                     "rel_error_pct": (err / (np.abs(tv[ok]) + 1e-6)).mean() * 100,
                     "pearson_r": r})
    return pd.DataFrame(rows)


def differentiable_sdnn_rmssd(rr_batch):
    """rr_batch: (B, H) torch tensor → (sdnn, rmssd) both (B,)"""
    import torch
    sdnn  = rr_batch.std(dim=-1)
    diff  = rr_batch[:, 1:] - rr_batch[:, :-1]
    rmssd = (diff ** 2).mean(dim=-1).sqrt()
    return sdnn, rmssd


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rr  = rng.normal(0.85, 0.05, 200).clip(0.5, 1.5)
    h   = compute_hrv(rr)
    print("HRV test:", {k: f"{v:.3f}" for k, v in h.items() if np.isfinite(v)})
