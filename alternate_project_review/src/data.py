"""
data.py - BIDMC data pipeline: download, RR extraction, cleaning, respiration alignment,
windowing, and patient-wise train/val/test split.
"""

from __future__ import annotations
import os, math, argparse
import numpy as np
import pandas as pd
import wfdb
import neurokit2 as nk
from scipy import signal as sp_signal
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

# ── constants ────────────────────────────────────────────────────────────────
DATA_DIR     = os.environ.get("BIDMC_DATA_DIR", "./data/bidmc")
OUTPUT_DIR   = os.environ.get("OUTPUT_DIR", "./outputs")
FS           = 125      # Hz
RR_MIN       = 0.3      # s
RR_MAX       = 2.0      # s
ECTOPIC_TH   = 0.20     # 20% jump from local median → ectopic
MEDIAN_K     = 5        # half-window for local-median ectopic check
RESP_LO      = 0.1      # Hz
RESP_HI      = 0.5      # Hz
NUM_PATIENTS = 53
SEED         = 42


# ── 1. Download ───────────────────────────────────────────────────────────────
def download_dataset(data_dir: str = DATA_DIR):
    os.makedirs(data_dir, exist_ok=True)
    wfdb.dl_database("bidmc", dl_dir=data_dir)
    print(f"[data] dataset in {data_dir}")


# ── 2. Inspect ────────────────────────────────────────────────────────────────
def inspect_database(data_dir: str = DATA_DIR) -> dict:
    hdr = wfdb.rdheader(os.path.join(data_dir, "bidmc01"))
    ann_files = [f for f in os.listdir(data_dir)
                 if f.startswith("bidmc01") and f.endswith((".atr", ".qrs", ".beat"))]
    num_files  = [f for f in os.listdir(data_dir) if f.endswith("n.hea")]
    info = {
        "signals"          : hdr.sig_name,
        "fs"               : hdr.fs,
        "n_samp"           : hdr.sig_len,
        "annotation_files" : ann_files,
        "numeric_records"  : num_files[:3],
    }
    print("[data] database inspection:", info)
    return info


# ── 3. Load one patient ───────────────────────────────────────────────────────
def _load_patient(pid: int, data_dir: str = DATA_DIR):
    rec = wfdb.rdrecord(os.path.join(data_dir, f"bidmc{pid:02d}"))
    names = [s.lower() for s in rec.sig_name]

    def _pick(keywords):
        for kw in keywords:
            for i, s in enumerate(names):
                if kw in s:
                    return rec.p_signal[:, i]
        return None

    ecg  = _pick(["ii", "ecg", "ekg", "i"])
    ppg  = _pick(["pleth", "ppg", "photo"])
    resp = _pick(["resp", "thorax", "abdom"])
    return ecg, ppg, resp, rec.fs


# ── 4. R-peak / PPG-peak detection ───────────────────────────────────────────
def _detect_peaks(ecg, ppg, fs, pid, data_dir=DATA_DIR):
    """Try annotation file first; fall back to nk.ecg_peaks."""
    ann_path    = os.path.join(data_dir, f"bidmc{pid:02d}")
    r_times     = None
    ppg_times   = None
    method_used = "neurokit2"

    for ext in ["atr", "qrs", "beat"]:
        try:
            ann = wfdb.rdann(ann_path, ext)
            if len(ann.sample) > 10:
                r_times     = ann.sample / fs
                method_used = f"annotation (.{ext})"
                break
        except Exception:
            pass

    if r_times is None and ecg is not None:
        try:
            _, rpeaks = nk.ecg_peaks(ecg, sampling_rate=int(fs))
            r_times   = rpeaks["ECG_R_Peaks"] / fs
            method_used = "neurokit2 ecg_peaks"
        except Exception as e:
            print(f"[data] ecg_peaks failed: {e}")

    if ppg is not None:
        try:
            _, ppgp    = nk.ppg_peaks(ppg, sampling_rate=int(fs))
            ppg_times  = ppgp["PPG_Peaks"] / fs
        except Exception:
            ppg_times = None

    return r_times, ppg_times, method_used


# ── 5. Clean RR intervals ─────────────────────────────────────────────────────
def _clean_rr(r_times: np.ndarray):
    if len(r_times) < 4:
        return r_times, np.diff(r_times), 0

    rr = np.diff(r_times)
    t  = r_times[1:]

    ok = (rr >= RR_MIN) & (rr <= RR_MAX)
    local_med = (pd.Series(rr)
                   .rolling(2*MEDIAN_K+1, center=True, min_periods=1)
                   .median().values)
    ok &= np.abs(rr - local_med) / (local_med + 1e-6) < ECTOPIC_TH

    n_removed = int((~ok).sum())
    rr_clean  = rr.copy()
    if n_removed > 0 and ok.sum() >= 2:
        f = interp1d(t[ok], rr[ok], kind="linear", bounds_error=False,
                     fill_value=(rr[ok][0], rr[ok][-1]))
        rr_clean[~ok] = f(t[~ok])

    t_clean = np.concatenate([[r_times[0]], r_times[0] + np.cumsum(rr_clean)])
    return t_clean, rr_clean, n_removed


# ── 6. Respiration feature ────────────────────────────────────────────────────
def _extract_resp_feature(resp_sig: np.ndarray, fs: float,
                           rr_times: np.ndarray) -> np.ndarray:
    nyq = fs / 2.0
    b, a = sp_signal.butter(3, [RESP_LO / nyq, RESP_HI / nyq], btype="band")
    resp_filt = sp_signal.filtfilt(b, a, resp_sig)
    t_sig     = np.arange(len(resp_sig)) / fs
    f_interp  = interp1d(t_sig, resp_filt, kind="linear",
                         bounds_error=False, fill_value="extrapolate")
    return f_interp(rr_times[:-1])


# ── 7. Build per-patient data ─────────────────────────────────────────────────
def build_patient_data(pid: int, data_dir: str = DATA_DIR) -> dict | None:
    try:
        ecg, ppg, resp, fs = _load_patient(pid, data_dir)
        r_times, ppg_times, method = _detect_peaks(ecg, ppg, fs, pid, data_dir)

        if r_times is None or len(r_times) < 20:
            print(f"[data] patient {pid:02d}: not enough peaks, skipping")
            return None

        t_clean, rr_clean, n_removed = _clean_rr(r_times)

        resp_feat = None
        if resp is not None and len(t_clean) > 1:
            try:
                resp_feat = _extract_resp_feature(resp, fs, t_clean)
                resp_feat = (resp_feat - resp_feat.mean()) / (resp_feat.std() + 1e-8)
            except Exception:
                resp_feat = None

        ppg_rr = (np.diff(ppg_times)
                  if ppg_times is not None and len(ppg_times) > 2
                  else None)

        print(f"[data] patient {pid:02d}: {len(rr_clean)} beats, "
              f"{n_removed} removed "
              f"({100*n_removed/max(1,len(rr_clean)+n_removed):.1f}%), "
              f"method={method}")

        return {
            "pid"      : pid,
            "rr"       : rr_clean.astype(np.float32),
            "times"    : t_clean[1:].astype(np.float32),
            "resp_feat": resp_feat.astype(np.float32) if resp_feat is not None else None,
            "ppg_rr"   : ppg_rr.astype(np.float32)   if ppg_rr   is not None else None,
            "n_removed": n_removed,
            "method"   : method,
        }
    except Exception as e:
        print(f"[data] patient {pid:02d}: ERROR {e}")
        return None


# ── 8. Sliding-window dataset ─────────────────────────────────────────────────
class RRDataset(Dataset):
    """
    input  shape: (W, C)   C=1 (RR only) or C=2 (RR + resp)
    target shape: (H,)
    """
    def __init__(self, patients: list[dict], window: int, horizon: int,
                 use_resp: bool, scaler: StandardScaler | None = None):
        self.samples: list[tuple] = []

        for p in patients:
            rr   = p["rr"].copy()
            resp = (p["resp_feat"]
                    if use_resp and p["resp_feat"] is not None
                    else None)

            if scaler is not None:
                rr = scaler.transform(rr.reshape(-1, 1)).ravel().astype(np.float32)

            n = len(rr)
            for i in range(n - window - horizon + 1):
                x_rr = rr[i : i + window]
                y    = rr[i + window : i + window + horizon]

                if resp is not None and len(resp) >= i + window:
                    x_r = resp[i : i + window]
                    x   = np.stack([x_rr, x_r], axis=-1)
                else:
                    x = x_rr[:, None]

                self.samples.append((
                    torch.tensor(x, dtype=torch.float32),
                    torch.tensor(y, dtype=torch.float32),
                ))

    def __len__(self):              return len(self.samples)
    def __getitem__(self, idx):     return self.samples[idx]


# ── 9. Patient-wise split + DataLoaders ──────────────────────────────────────
def get_dataloaders(
    data_dir   : str        = DATA_DIR,
    window     : int        = 30,
    horizon    : int        = 1,
    use_resp   : bool       = False,
    batch_size : int        = 128,
    num_workers: int        = 0,
    pids       : list[int] | None = None,
):
    """Returns train_loader, val_loader, test_loader, scaler, test_patients, all_patients."""
    if pids is None:
        pids = list(range(1, NUM_PATIENTS + 1))

    all_patients = []
    for pid in pids:
        d = build_patient_data(pid, data_dir)
        if d is not None:
            all_patients.append(d)

    if len(all_patients) == 0:
        raise RuntimeError("No patients loaded — check DATA_DIR and dataset files.")

    rng_local = np.random.default_rng(SEED)
    idx     = rng_local.permutation(len(all_patients))
    n_train = max(1, math.ceil(0.70 * len(idx)))
    n_val   = max(1, math.ceil(0.15 * len(idx)))

    train_p = [all_patients[i] for i in idx[:n_train]]
    val_p   = [all_patients[i] for i in idx[n_train : n_train + n_val]]
    test_p  = [all_patients[i] for i in idx[n_train + n_val :]] or [all_patients[-1]]

    all_train_rr = np.concatenate([p["rr"] for p in train_p]).reshape(-1, 1)
    scaler = StandardScaler().fit(all_train_rr)

    kw = dict(window=window, horizon=horizon, use_resp=use_resp, scaler=scaler)
    train_ds = RRDataset(train_p, **kw)
    val_ds   = RRDataset(val_p,   **kw)
    test_ds  = RRDataset(test_p,  **kw)

    # pin_memory only helps with CUDA
    pin = torch.cuda.is_available()
    loader_kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,  shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds, shuffle=False, **loader_kw)

    print(f"[data] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} | "
          f"patients: train={len(train_p)} val={len(val_p)} test={len(test_p)}")

    return train_loader, val_loader, test_loader, scaler, test_p, all_patients


# ── 10. 5-fold patient CV helper ─────────────────────────────────────────────
def kfold_patient_splits(all_patients: list[dict], k: int = 5):
    n         = len(all_patients)
    rng_local = np.random.default_rng(SEED)
    idx       = rng_local.permutation(n)
    fold_size = math.ceil(n / k)
    for fold in range(k):
        val_idx   = idx[fold * fold_size : (fold + 1) * fold_size]
        train_idx = np.concatenate([idx[:fold * fold_size],
                                    idx[(fold + 1) * fold_size:]])
        yield ([all_patients[i] for i in train_idx],
               [all_patients[i] for i in val_idx])


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default=DATA_DIR)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--pids",   nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--window",     type=int, default=30)
    parser.add_argument("--horizon",    type=int, default=1)
    parser.add_argument("--use_resp",   type=int, default=0)
    parser.add_argument("--download",   type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.download:
        download_dataset(args.data_dir)

    inspect_database(args.data_dir)

    tr, va, te, sc, test_p, all_p = get_dataloaders(
        data_dir   = args.data_dir,
        window     = args.window,
        horizon    = args.horizon,
        use_resp   = bool(args.use_resp),
        batch_size = 64,
        pids       = args.pids,
    )
    xb, yb = next(iter(tr))
    print(f"[smoke] batch x={xb.shape} y={yb.shape}")

    rows = [{"pid": p["pid"], "n_beats": len(p["rr"]),
             "n_removed": p["n_removed"], "method": p["method"]} for p in all_p]
    df   = pd.DataFrame(rows)
    path = os.path.join(args.output_dir, "beat_removal_stats.csv")
    df.to_csv(path, index=False)
    print(f"[data] removal stats → {path}\n{df.to_string(index=False)}")
