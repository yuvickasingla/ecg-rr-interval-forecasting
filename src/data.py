"""BIDMC download, beat extraction, patient splits, and window loaders."""
from pathlib import Path
import argparse, random
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import train_test_split, KFold
from torch.utils.data import DataLoader, TensorDataset

SEED, WINDOW, HORIZON, OUTPUT_DIR = 42, 30, 1, Path("outputs")
DATA_DIR = Path("data/bidmc")

def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def download(data_dir=DATA_DIR, records=None):
    import wfdb
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    # Download waveforms/numerics first. PhysioNet lists two breath annotators;
    # fetching all generic WFDB annotation extensions can fail independently.
    wfdb.dl_database("bidmc", str(data_dir), records=records or "all", annotators=None)
    ids=range(1,54) if records is None else [int(r[-2:]) for r in records]
    extras=[name for i in ids for name in (f"bidmc{i:02d}.breath",f"bidmc{i:02d}n.hea",f"bidmc{i:02d}n.dat")]
    wfdb.dl_files("bidmc", str(data_dir), extras)
    return data_dir

def inspect_files(data_dir=DATA_DIR):
    """Return counts and names of the actual downloaded WFDB file types."""
    root = Path(data_dir)
    return {"records": len(list(root.glob("bidmc[0-9][0-9].hea"))),
            "signals": len(list(root.glob("bidmc[0-9][0-9].dat"))),
            "numerics": len(list(root.glob("bidmc[0-9][0-9]n.dat"))),
            "breath_annotations": len(list(root.glob("bidmc*.breath"))),
            "r_peak_annotations": 0, "files": sorted(p.name for p in root.iterdir()) if root.exists() else []}

def clean_rr(rr):
    rr = np.asarray(rr, dtype=float)
    good = np.isfinite(rr) & (rr >= .3) & (rr <= 2.0)
    med = pd.Series(rr).rolling(11, center=True, min_periods=1).median().to_numpy()
    good &= np.abs(rr - med) <= .20 * med
    cleaned = rr.copy()
    cleaned[~good] = np.nan
    cleaned = pd.Series(cleaned).interpolate(limit_direction="both").to_numpy()
    return cleaned, int((~good).sum())

def read_patient(record, use_resp=False, rr_source="ecg"):
    """No beat annotations are supplied: derive peaks from ECG with NeuroKit2."""
    import wfdb, neurokit2 as nk
    sig, fields = wfdb.rdsamp(str(record))
    names = [s.lower().strip().rstrip(',') for s in fields["sig_name"]]
    fs = float(fields["fs"])
    ecg_i = next((i for i,n in enumerate(names) if "ecg" in n or "ekg" in n or n in ("ii","ecg ii","lead ii")), None)
    ppg_i = next((i for i,n in enumerate(names) if "pleth" in n or "ppg" in n), None)
    resp_i = next((i for i,n in enumerate(names) if "resp" in n), None)
    if ecg_i is None: raise ValueError(f"No ECG lead in {record}: {names}")
    _, info = nk.ecg_peaks(sig[:,ecg_i], sampling_rate=fs)
    rpeaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    t = rpeaks/fs
    rr, removed = clean_rr(np.diff(t))
    mid_t = (t[:-1]+t[1:])/2
    resp = None
    if use_resp and resp_i is not None:
        sos = butter(3, [.1,.5], btype="bandpass", fs=fs, output="sos")
        filt = sosfiltfilt(sos, sig[:,resp_i])
        resp = np.interp(mid_t, np.arange(len(filt))/fs, filt)[:len(rr)]
        resp = (resp-np.mean(resp))/(np.std(resp)+1e-8)
    ppg_t = None
    if ppg_i is not None:
        _, pinfo = nk.ppg_peaks(sig[:,ppg_i], sampling_rate=fs)
        ppg_t = np.asarray(pinfo["PPG_Peaks"], dtype=int)/fs
    if rr_source == "ppg":
        if ppg_t is None: raise ValueError(f"No PPG channel in {record}")
        rr, removed = clean_rr(np.diff(ppg_t)); mid_t=(ppg_t[:-1]+ppg_t[1:])/2
    return {"patient": Path(record).stem, "rr":rr, "times":mid_t[:len(rr)],
            "rpeaks":t, "resp":resp, "removed":removed, "ppg_times":ppg_t,
            "signal":sig, "fs":fs, "names":names}

def load_patients(data_dir=DATA_DIR, use_resp=False, limit=None, rr_source="ecg"):
    root=Path(data_dir)
    if not list(root.glob("bidmc*.hea")): download(root)
    records=sorted(p for p in root.glob("bidmc[0-9][0-9].hea") if p.with_suffix(".dat").exists())
    if limit: records=records[:limit]
    return [read_patient(p.with_suffix(""),use_resp,rr_source) for p in records]

def split_patients(patients, seed=SEED):
    ids=np.random.default_rng(seed).permutation(len(patients))
    n_test=max(1,round(.15*len(ids))); n_val=max(1,round(.15*len(ids)))
    n_test=min(n_test,len(ids)-2); n_val=min(n_val,len(ids)-n_test-1)
    return {"train":ids[:len(ids)-n_val-n_test],"val":ids[len(ids)-n_val-n_test:len(ids)-n_test],"test":ids[len(ids)-n_test:]}

def patient_folds(patients, n_splits=5, seed=SEED):
    return list(KFold(n_splits=n_splits,shuffle=True,random_state=seed).split(np.arange(len(patients))))

def make_windows(patients, indices, window=WINDOW, horizon=HORIZON, use_resp=False, mean=None, std=None):
    if mean is None:
        vals=np.concatenate([patients[i]["rr"] for i in indices]); mean=float(vals.mean()); std=float(vals.std()+1e-8)
    xs,ys,meta=[],[],[]
    for i in indices:
        p=patients[i]; rr=(p["rr"]-mean)/std
        channels=[rr]
        if use_resp:
            r=p["resp"]
            if r is None: r=np.zeros_like(rr)
            channels.append(r[:len(rr)])
        a=np.stack(channels,axis=-1)
        for j in range(window,len(rr)-horizon+1):
            xs.append(a[j-window:j]); ys.append(rr[j:j+horizon]); meta.append((i,j))
    x=torch.tensor(np.asarray(xs),dtype=torch.float32); y=torch.tensor(np.asarray(ys),dtype=torch.float32)
    return x,y,meta,mean,std

def get_loaders(patients, window=WINDOW, horizon=HORIZON, use_resp=False, batch_size=128, seed=SEED, limit_patients=None, split_indices=None):
    if limit_patients: patients=patients[:limit_patients]
    splits=split_indices or split_patients(patients,seed)
    sets={}; scaler=None
    for name,ids in splits.items():
        x,y,meta,mean,std=make_windows(patients,ids,window,horizon,use_resp,*(scaler or (None,None)))
        if scaler is None: scaler=(mean,std)
        ds=TensorDataset(x,y)
        sets[name]=DataLoader(ds,batch_size=batch_size,shuffle=name=="train")
    raw={patients[i]["patient"]:patients[i]["rr"] for i in splits["test"]}
    return sets, scaler, raw, splits

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data_dir",default=str(DATA_DIR)); ap.add_argument("--output_dir",default=str(OUTPUT_DIR)); ap.add_argument("--download",action="store_true"); ap.add_argument("--download_limit",type=int,default=0); ap.add_argument("--prepare",action="store_true"); ap.add_argument("--use_resp",type=int,default=0); ap.add_argument("--limit",type=int,default=3)
    a=ap.parse_args()
    if a.download: download(a.data_dir,[f"bidmc{i:02d}" for i in range(1,a.download_limit+1)] if a.download_limit else None)
    print(inspect_files(a.data_dir))
    if a.prepare:
        import matplotlib.pyplot as plt
        pts=load_patients(a.data_dir,bool(a.use_resp),a.limit or None); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame([{"patient":p["patient"],"beats":len(p["rr"]),"removed_beats":p["removed"],"mean_rr_s":p["rr"].mean()} for p in pts]).to_csv(out/"patient_summary.csv",index=False)
        fig,ax=plt.subplots(); ax.plot(pts[0]["times"],pts[0]["rr"]); ax.set(xlabel="Time (s)",ylabel="RR interval (s)",title=f"{pts[0]['patient']} ECG-derived RR intervals"); fig.tight_layout(); fig.savefig(out/"rr_sample.png"); plt.close(fig)
        print(f"Prepared {len(pts)} patients. Saved {out/'patient_summary.csv'} and {out/'rr_sample.png'}")
