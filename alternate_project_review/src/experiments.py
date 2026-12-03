"""
experiments.py - Ablations and extra studies.

Every experiment trains models IN MEMORY (main checkpoints are never touched)
and reports, on held-out test patients:
  * MAE in ms (mean of per-patient MAEs) next to persistence / moving-average baselines
  * relative HRV error (%) for SDNN, RMSSD, pNN50, HF  (HRV from stitched predictions)

Usage:
  python src/experiments.py --exp respiration   --data_dir $d --output_dir .\\outputs
  python src/experiments.py --exp loss_ablation --data_dir $d --output_dir .\\outputs
  python src/experiments.py --exp window | horizon | ecg_vs_ppg | seeds | crossval | all
Quick test: add  --n_patients 12 --epochs 3
"""

import os, sys, math, time, pickle, argparse, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from data     import (build_patient_data, RRDataset, kfold_patient_splits, _clean_rr,
                      DATA_DIR, OUTPUT_DIR, NUM_PATIENTS, SEED)
from models   import build_model
from losses   import get_loss_fn
from hrv      import hrv_error_table
from evaluate import (DEVICE, model_predict_loader, persistence_predict,
                      moving_avg_predict, stitch_predictions)

warnings.filterwarnings("ignore")
HRV_SHOW = ["sdnn", "rmssd", "pnn50", "hf"]      # LF/HF omitted: unstable ratio with 7 patients
MODELS   = ["lstm", "gru", "transformer"]


# ── data helpers ──────────────────────────────────────────────────────────────
def load_patients(data_dir, out_dir, n_patients=NUM_PATIENTS):
    """Load all patients once and cache them (peak detection is the slow part)."""
    cache = os.path.join(out_dir, f"patients_cache_{n_patients}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    pats = [p for p in (build_patient_data(i, data_dir) for i in range(1, n_patients + 1)) if p]
    pickle.dump(pats, open(cache, "wb"))
    return pats


def split_patients(pats):
    """Same 70/15/15 patient-wise split as data.get_dataloaders (same seed -> same test set)."""
    idx = np.random.default_rng(SEED).permutation(len(pats))
    n_tr, n_va = math.ceil(0.70 * len(idx)), math.ceil(0.15 * len(idx))
    pick = lambda ii: [pats[i] for i in ii]
    return pick(idx[:n_tr]), pick(idx[n_tr:n_tr + n_va]), pick(idx[n_tr + n_va:])


# ── evaluation on held-out patients ───────────────────────────────────────────
def evaluate_patients(net, sc, test_p, horizon, window, use_resp):
    """Per-patient MAE (ms) for model/persistence/moving-avg + HRV relative errors."""
    inv = lambda a: sc.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)  # = *std + mean
    mae, mae_p, mae_m, T, P, B, pids = {}, {}, {}, [], [], [], []
    for pt in test_p:
        ds = RRDataset([pt], window, horizon, bool(use_resp), sc)
        if len(ds) == 0:
            continue
        pr, tg = model_predict_loader(net, DataLoader(ds, batch_size=256))
        pr, tg = inv(pr), inv(tg)                                   # seconds
        rr   = pt["rr"].astype(float)
        pers = persistence_predict(rr, window, horizon)[:len(pr)]
        ma   = moving_avg_predict(rr, window, horizon)[:len(pr)]
        k = pt["pid"]
        mae[k], mae_p[k], mae_m[k] = (np.abs(x - tg).mean() * 1000 for x in (pr, pers, ma))
        T.append(stitch_predictions(tg, horizon)); P.append(stitch_predictions(pr, horizon))
        B.append(stitch_predictions(pers, horizon)); pids.append(k)
    hrv_m = hrv_error_table(T, P, pids).set_index("metric").rel_error_pct
    hrv_p = hrv_error_table(T, B, pids).set_index("metric").rel_error_pct
    return dict(per_patient=mae, per_patient_pers=mae_p, per_patient_ma=mae_m,
                MAE_ms=np.mean(list(mae.values())),
                persistence_MAE_ms=np.mean(list(mae_p.values())),
                ma5_MAE_ms=np.mean(list(mae_m.values())),
                hrv={m: float(hrv_m[m]) for m in HRV_SHOW},
                hrv_pers={m: float(hrv_p[m]) for m in HRV_SHOW})


def fit_and_eval(train_p, val_p, test_p, model="lstm", horizon=1, window=30, use_resp=0,
                 loss="mse", lam=0.1, epochs=30, patience=8, lr=1e-3, seed=SEED, batch=128):
    """Train one model (early stopping on val loss, best weights restored), then evaluate."""
    torch.manual_seed(seed); np.random.seed(seed)
    sc = StandardScaler().fit(np.concatenate([p["rr"] for p in train_p]).reshape(-1, 1))
    ds = lambda ps: RRDataset(ps, window, horizon, bool(use_resp), sc)
    tr_l = DataLoader(ds(train_p), batch_size=batch, shuffle=True)
    va_l = DataLoader(ds(val_p),   batch_size=batch)

    net     = build_model(model, 2 if use_resp else 1, horizon).to(DEVICE)
    loss_fn = get_loss_fn(loss, lam=lam, horizon=horizon)
    opt     = torch.optim.Adam(net.parameters(), lr=lr)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    best, best_state, bad, t0 = float("inf"), None, 0, time.time()

    for ep in range(1, epochs + 1):
        net.train()
        for xb, yb in tr_l:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss_fn(net(xb), yb).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval(); v = 0.0
        with torch.no_grad():
            for xb, yb in va_l:
                v += loss_fn(net(xb.to(DEVICE)), yb.to(DEVICE)).item() * len(xb)
        v /= len(va_l.dataset); sched.step(v)
        if v < best:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state); net.eval()
    res = evaluate_patients(net, sc, test_p, horizon, window, use_resp)
    res.update(train_s=time.time() - t0, epochs_run=ep)
    return res


def row(res, **tags):
    """One results-table row from an evaluation dict."""
    r = dict(tags, MAE_ms=res["MAE_ms"], persistence_MAE_ms=res["persistence_MAE_ms"],
             ma5_MAE_ms=res["ma5_MAE_ms"])
    r.update({f"{m}_err%": res["hrv"][m] for m in HRV_SHOW})
    r.update(train_s=res["train_s"], epochs_run=res["epochs_run"])
    return r


def save(df, out, name, title, cols=("MAE_ms",), x=None, hue=None, baseline=None):
    """Write CSV (+ a simple grouped bar chart PNG) with matching names (the app reads them)."""
    df.round(3).to_csv(os.path.join(out, f"{name}.csv"), index=False)
    print(f"\n{title}\n{df.round(2).to_string(index=False)}")
    cols = [c for c in cols if c in df and df[c].notna().any()]      # skip all-NaN columns
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 3.6), squeeze=False)
    for ax, c in zip(axes[0], cols):
        piv = df.pivot_table(index=x, columns=hue, values=c, sort=False) if hue else df.set_index(x)[[c]]
        piv.plot.bar(ax=ax, rot=0); ax.set_title(f"{title}\n{c}"); ax.grid(True, alpha=0.3, axis="y")
        if baseline is not None and c == "MAE_ms":
            ax.axhline(baseline, color="k", ls="--", lw=1, label="persistence"); ax.legend(fontsize=7)
    plt.tight_layout(); fig.savefig(os.path.join(out, f"{name}.png"), dpi=100); plt.close(fig)


def pers_row(res, **tags):
    r = dict(tags, MAE_ms=res["persistence_MAE_ms"], persistence_MAE_ms=res["persistence_MAE_ms"],
             ma5_MAE_ms=res["ma5_MAE_ms"])
    r.update({f"{m}_err%": res["hrv_pers"][m] for m in HRV_SHOW})
    return r


# ── 1. RESPIRATION ABLATION ───────────────────────────────────────────────────
# Respiratory sinus arrhythmia (RSA): heart rate rises on inhalation and falls on
# exhalation, so respiration is a physical driver of the HF component of HRV.
def exp_respiration(pats, out, epochs, models, horizon=1, **_):
    tr, va, te = split_patients(pats); rows = []
    for m in models:
        for use_resp in (0, 1):
            print(f"[exp] respiration  {m}  use_resp={use_resp}")
            res = fit_and_eval(tr, va, te, model=m, horizon=horizon, use_resp=use_resp, epochs=epochs)
            rows.append(row(res, model=m, use_resp=use_resp))
    rows.append(pers_row(res, model="persistence", use_resp="-"))
    df = pd.DataFrame(rows)
    save(df, out, "resp_ablation", f"Respiration ablation (H={horizon})",
         cols=("MAE_ms", "hf_err%", "rmssd_err%"), x="model", hue="use_resp",
         baseline=res["persistence_MAE_ms"])


# ── 2. LOSS ABLATION ──────────────────────────────────────────────────────────
# Losses are in standardised units where MSE is ~0.1, so lambda=0.1 barely matters;
# we sweep larger lambdas. The HRV term only exists for H>=5 (see losses.py).
def exp_loss_ablation(pats, out, epochs, models, horizon=10, lams=(0.1, 1.0, 3.0), **_):
    tr, va, te = split_patients(pats); rows = []
    for m in models:
        for loss, lam in [("mse", 0.0)] + [("hrv", l) for l in lams]:
            print(f"[exp] loss  {m}  {loss} lambda={lam}")
            res = fit_and_eval(tr, va, te, model=m, horizon=horizon, loss=loss, lam=lam, epochs=epochs)
            rows.append(row(res, model=m, loss=loss, lam=lam))
    rows.append(pers_row(res, model="persistence", loss="-", lam="-"))
    df = pd.DataFrame(rows); df["setting"] = df["loss"].astype(str) + "_" + df["lam"].astype(str)
    save(df, out, "loss_ablation", f"Loss ablation (H={horizon})",
         cols=("MAE_ms", "sdnn_err%", "rmssd_err%"), x="model", hue="setting",
         baseline=res["persistence_MAE_ms"])


# ── 3. WINDOW-LENGTH ABLATION ─────────────────────────────────────────────────
def exp_window(pats, out, epochs, models, **_):
    tr, va, te = split_patients(pats); rows = []
    for w in (10, 20, 30, 60):
        print(f"[exp] window  W={w}")
        res = fit_and_eval(tr, va, te, model="lstm", window=w, epochs=epochs)
        rows.append(row(res, window=w))
    df = pd.DataFrame(rows)
    save(df, out, "window_ablation", "Window-length ablation (LSTM, H=1)",
         cols=("MAE_ms", "rmssd_err%"), x="window")


# ── 4. HORIZON STUDY (aggregates evaluate.py outputs; no retraining) ──────────
def exp_horizon(pats, out, epochs, models, **_):
    rows = []
    for h in (1, 5, 10):
        p = os.path.join(out, f"results_h{h}.csv")
        if not os.path.exists(p):
            print(f"[exp] missing {p}: run evaluate.py --horizon {h} first"); continue
        res = pd.read_csv(p)
        if "MAE_per_patient_ms" not in res:
            print("[exp] results CSV is from an older evaluate.py: rerun evaluate.py for each horizon"); return
        for _, r in res.iterrows():
            hp = os.path.join(out, f"{r['run']}_hrv_errors.csv" if r["model"] in MODELS
                              else f"{r['model']}_h{h}_hrv_errors.csv")
            hrv = (pd.read_csv(hp).set_index("metric").rel_error_pct if os.path.exists(hp) else {})
            rows.append(dict(horizon=h, model=r["model"], MAE_ms=r["MAE_per_patient_ms"],
                             **{f"{m}_err%": hrv.get(m, np.nan) for m in HRV_SHOW}))
    df = pd.DataFrame(rows)
    save(df, out, "horizon_study", "Horizon study (per-patient MAE, HRV error)",
         cols=("MAE_ms", "sdnn_err%", "rmssd_err%"), x="horizon", hue="model")


# ── 5. ECG vs PPG (pulse-rate variability) ────────────────────────────────────
def exp_ecg_vs_ppg(pats, out, epochs, models, **_):
    def ppg_view(p):
        if p["ppg_rr"] is None or len(p["ppg_rr"]) < 100:
            return None
        _, rr, _ = _clean_rr(np.concatenate([[0.0], np.cumsum(p["ppg_rr"].astype(float))]))
        return {**p, "rr": rr.astype(np.float32), "resp_feat": None}
    ppg = [v for v in (ppg_view(p) for p in pats) if v is not None]
    keep = {p["pid"] for p in ppg}
    ecg = [{**p, "resp_feat": None} for p in pats if p["pid"] in keep]     # same patients for both
    print(f"[exp] ECG vs PPG on {len(keep)} patients")
    rows = []
    for name, data in (("ECG", ecg), ("PPG", ppg)):
        tr, va, te = split_patients(data)
        res = fit_and_eval(tr, va, te, model="lstm", epochs=epochs)
        rows.append(row(res, source=name)); rows.append(pers_row(res, source=f"{name} persistence"))
    df = pd.DataFrame(rows)
    save(df, out, "ecg_vs_ppg", "ECG vs PPG (LSTM, H=1)", cols=("MAE_ms", "rmssd_err%"), x="source")


# ── 6. SEEDS (training variability) ───────────────────────────────────────────
def exp_seeds(pats, out, epochs, models, n_seeds=3, **_):
    tr, va, te = split_patients(pats); rows = []
    for m in models:
        for s in range(n_seeds):
            print(f"[exp] seeds  {m}  seed={s}")
            rows.append(row(fit_and_eval(tr, va, te, model=m, seed=s, epochs=epochs), model=m, seed=s))
    raw = pd.DataFrame(rows)
    df = raw.groupby("model", sort=False).agg(["mean", "std"]).drop(columns="seed")
    df.columns = [f"{a}_{b}" for a, b in df.columns]
    df = df.reset_index()
    save(df, out, "seeds", f"Seed variability ({n_seeds} seeds, H=1)", cols=("MAE_ms_mean",), x="model")


# ── 7. 5-FOLD LEAVE-PATIENTS-OUT CROSS-VALIDATION ─────────────────────────────
# Every patient is held out exactly once, so we get one MAE per patient (n=53) for
# each model and baseline -> paired Wilcoxon tests with real statistical power.
def exp_crossval(pats, out, epochs, models, **_):
    per = {k: {} for k in models + ["persistence", "moving_avg5"]}
    for fold, (tr, te) in enumerate(kfold_patient_splits(pats, k=5)):
        n_val = max(1, len(tr) // 7)
        tr_fit, tr_val = tr[:-n_val], tr[-n_val:]
        for m in models:
            print(f"[exp] crossval fold {fold + 1}/5  {m}")
            res = fit_and_eval(tr_fit, tr_val, te, model=m, epochs=epochs)
            per[m].update(res["per_patient"])
            per["persistence"].update(res["per_patient_pers"]); per["moving_avg5"].update(res["per_patient_ma"])
    pp = pd.DataFrame(per); pp.index.name = "pid"
    pp.round(3).to_csv(os.path.join(out, "crossval_per_patient.csv"))
    summ = pd.DataFrame({"model": pp.columns, "n_patients": pp.count().values,
                         "MAE_mean_ms": pp.mean().values, "MAE_std_ms": pp.std().values,
                         "MAE_median_ms": pp.median().values})
    pv = []
    cols = list(pp.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = pp[cols[i]].dropna(), pp[cols[j]].dropna(); common = a.index.intersection(b.index)
            p = wilcoxon(a[common], b[common])[1] if len(common) >= 5 else np.nan
            pv.append(dict(a=cols[i], b=cols[j], n=len(common), p_value=p,
                           mean_diff_ms=float((a[common] - b[common]).mean())))
    pv = pd.DataFrame(pv); pv["p_bonferroni"] = (pv["p_value"] * len(pv)).clip(upper=1)
    pv.round(4).to_csv(os.path.join(out, "crossval_pvalues.csv"), index=False)
    print("\nPairwise Wilcoxon (mean_diff_ms = a - b; negative means a is better):")
    print(pv.round(4).to_string(index=False))
    summ.round(3).to_csv(os.path.join(out, "crossval.csv"), index=False)
    print("\n5-fold patient CV\n", summ.round(2).to_string(index=False))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(summ["model"], summ["MAE_mean_ms"], yerr=summ["MAE_std_ms"] / np.sqrt(summ["n_patients"]), capsize=4)
    ax.set_ylabel("per-patient MAE (ms), mean ± s.e.m."); ax.set_title("5-fold patient CV (H=1)")
    ax.grid(True, alpha=0.3, axis="y"); plt.tight_layout()
    fig.savefig(os.path.join(out, "crossval.png"), dpi=100); plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────
EXPS = dict(respiration=exp_respiration, loss_ablation=exp_loss_ablation, window=exp_window,
            horizon=exp_horizon, ecg_vs_ppg=exp_ecg_vs_ppg, seeds=exp_seeds, crossval=exp_crossval)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPS) + ["all"])
    ap.add_argument("--output_dir", default=OUTPUT_DIR)
    ap.add_argument("--data_dir",   default=DATA_DIR)
    ap.add_argument("--epochs",     type=int, default=30)
    ap.add_argument("--models",     nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--n_patients", type=int, default=NUM_PATIENTS, help="use fewer patients for a quick test")
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    pats = load_patients(a.data_dir, a.output_dir, a.n_patients)
    print(f"[exp] {len(pats)} patients loaded, device={DEVICE}")
    for name in (EXPS if a.exp == "all" else [a.exp]):
        EXPS[name](pats, a.output_dir, a.epochs, a.models)
