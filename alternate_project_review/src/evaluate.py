"""
evaluate.py - Prediction metrics, HRV comparison, significance tests,
              uncertainty evaluation, anomaly flagging, and plots.

Usage:
  python src/evaluate.py --output_dir ./outputs --horizon 1
"""

from __future__ import annotations
import os, argparse, json, glob, warnings
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, pearsonr
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

import sys; sys.path.insert(0, os.path.dirname(__file__))
from data   import get_dataloaders, RRDataset, DATA_DIR, OUTPUT_DIR
from torch.utils.data import DataLoader
from models import build_model, mc_dropout_predict
from hrv    import compute_hrv, hrv_error_table, hrv_per_patient

warnings.filterwarnings("ignore")

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED    = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# ── Load a checkpoint ─────────────────────────────────────────────────────────
def load_checkpoint(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    args = ckpt["args"]
    in_channels = 2 if args.get("use_resp") else 1
    horizon     = args["horizon"]
    is_q        = args.get("loss") == "quantile"
    cap_attn    = args["model"] == "transformer"

    model = build_model(args["model"], in_channels, horizon,
                        quantile=is_q, capture_attn=cap_attn)
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE).eval()

    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    sc.mean_  = np.array(ckpt["scaler_mean"])
    sc.scale_ = np.array(ckpt["scaler_std"])
    return model, sc, args


# ── Baselines ─────────────────────────────────────────────────────────────────
def persistence_predict(rr: np.ndarray, window: int, horizon: int) -> np.ndarray:
    """Next RR = last RR in window (naive)."""
    n = len(rr) - window - horizon + 1
    preds = []
    for i in range(max(0, n)):
        preds.append(np.full(horizon, rr[i + window - 1]))
    return np.array(preds)   # (N, H)


def moving_avg_predict(rr: np.ndarray, window: int, horizon: int, k: int = 5) -> np.ndarray:
    """Next RR = mean of last k beats."""
    n = len(rr) - window - horizon + 1
    preds = []
    for i in range(max(0, n)):
        preds.append(np.full(horizon, rr[max(0, i+window-k) : i+window].mean()))
    return np.array(preds)


def arima_predict(rr: np.ndarray, window: int, horizon: int,
                  order=(2,0,2), max_samples=200) -> np.ndarray:
    """ARIMA forecast for the first max_samples windows (slow; limit for speed)."""
    n = min(len(rr) - window - horizon + 1, max_samples)
    preds = []
    for i in range(max(0, n)):
        segment = rr[i : i + window]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ARIMA(segment, order=order).fit()
                fc  = res.forecast(steps=horizon)
        except Exception:
            fc = np.full(horizon, segment[-1])
        preds.append(np.asarray(fc))
    return np.array(preds)


# ── Model predictions on test DataLoader ─────────────────────────────────────
@torch.no_grad()
def model_predict_loader(model, loader) -> tuple[np.ndarray, np.ndarray]:
    """Returns (all_preds, all_targets) arrays of shape (N, H)."""
    preds, targets = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        out = model(xb)
        # for quantile models, take the median (q50, index 1)
        if out.dim() == 3:
            out = out[:, :, 1]
        preds.append(out.cpu().numpy())
        targets.append(yb.numpy())
    return np.vstack(preds), np.vstack(targets)


# ── Prediction metrics ────────────────────────────────────────────────────────
def prediction_metrics(pred: np.ndarray, target: np.ndarray,
                        scaler_std: float = 1.0) -> dict:
    """
    Compute MAE/RMSE in ms, R2.
    pred, target are in STANDARDISED units; scaler_std converts back to seconds.
    """
    p = pred.ravel() * scaler_std * 1000   # → ms
    t = target.ravel() * scaler_std * 1000
    return {
        "MAE_ms" : float(mean_absolute_error(t, p)),
        "RMSE_ms": float(mean_squared_error(t, p) ** 0.5),
        "R2"     : float(r2_score(t, p)),
    }


# ── Stitch predictions back into a continuous RR series ──────────────────────
def stitch_predictions(pred: np.ndarray, horizon: int) -> np.ndarray:
    """
    Non-overlapping stitching: take every horizon-th prediction row.
    This avoids double-counting and is stated clearly in the paper.
    """
    n_steps = pred.shape[0] // horizon
    return pred[:n_steps * horizon : horizon].ravel()   # one value per H block


# ── Uncertainty evaluation ────────────────────────────────────────────────────
def uncertainty_evaluation(model, loader, n_passes: int = 30) -> dict:
    """MC-dropout coverage and interval width."""
    all_means, all_stds, all_targets = [], [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        m, s = mc_dropout_predict(model, xb, n_passes)
        all_means.append(m.cpu().numpy())
        all_stds.append(s.cpu().numpy())
        all_targets.append(yb.numpy())

    means   = np.vstack(all_means).ravel()
    stds    = np.vstack(all_stds).ravel()
    targets = np.vstack(all_targets).ravel()

    for width_z, label in [(1.28, "80"), (1.645, "90")]:
        lo, hi = means - width_z * stds, means + width_z * stds
        cov = float(((targets >= lo) & (targets <= hi)).mean()) * 100
        avg_w = float((hi - lo).mean())
        print(f"  PI-{label}%: coverage={cov:.1f}%  avg_width={avg_w:.4f}")

    return {"means": means, "stds": stds, "targets": targets}


# ── Anomaly flagging ──────────────────────────────────────────────────────────
def flag_anomalies(pred: np.ndarray, target: np.ndarray,
                   stds: np.ndarray | None = None, k: float = 3.0) -> np.ndarray:
    """
    Score = |error| / (std + eps) if stds available, else |error|.
    Returns boolean mask.  NOTE: demonstration only, not a clinical detector.
    """
    err = np.abs(pred.ravel() - target.ravel())
    if stds is not None and stds.ravel().mean() > 0:
        score = err / (stds.ravel() + 1e-6)
    else:
        score = err
    threshold = score.mean() + k * score.std()
    return score > threshold


# ── Plots ─────────────────────────────────────────────────────────────────────
def _save(fig, path):
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def plot_pred_vs_actual(pred, target, title, out_path, n=200):
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(target[:n], label="Actual", alpha=0.7)
    ax.plot(pred[:n],   label="Predicted", alpha=0.7)
    ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); _save(fig, out_path)


def plot_uncertainty_bands(means, stds, targets, title, out_path, n=200):
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(x, targets[:n], label="Actual", color="steelblue")
    ax.plot(x, means[:n],   label="Predicted", color="orange")
    ax.fill_between(x, means[:n]-1.645*stds[:n], means[:n]+1.645*stds[:n],
                    alpha=0.25, color="orange", label="90% PI")
    ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); _save(fig, out_path)


def plot_anomalies(rr_series, anomaly_mask, title, out_path):
    fig, ax = plt.subplots(figsize=(10, 3))
    t = np.arange(len(rr_series))
    ax.plot(t, rr_series, alpha=0.6, label="RR")
    anom = anomaly_mask[:len(rr_series)]
    ax.scatter(t[anom], rr_series[anom], color="red", s=20,
               zorder=5, label="Flagged (demo)")
    ax.set_title(title + "\n[NOTE: demonstration only, not a clinical detector]")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); _save(fig, out_path)


def plot_hrv_scatter(true_vals, pred_vals, metric, out_path):
    ok = np.isfinite(true_vals) & np.isfinite(pred_vals)
    if ok.sum() < 2: return
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(true_vals[ok], pred_vals[ok], alpha=0.7)
    lims = [min(true_vals[ok].min(), pred_vals[ok].min()),
            max(true_vals[ok].max(), pred_vals[ok].max())]
    ax.plot(lims, lims, "k--", alpha=0.4)
    ax.set_xlabel(f"True {metric}"); ax.set_ylabel(f"Pred {metric}")
    ax.set_title(metric); ax.grid(True, alpha=0.3)
    plt.tight_layout(); _save(fig, out_path)


def plot_attention(attn: np.ndarray, out_path: str):
    """attn: (W, W) mean attention map."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(attn, aspect="auto", cmap="viridis")
    plt.colorbar(im, ax=ax)
    ax.set_title("Transformer Attention Heatmap")
    ax.set_xlabel("Key position"); ax.set_ylabel("Query position")
    plt.tight_layout(); _save(fig, out_path)


# ── Main evaluation pipeline ─────────────────────────────────────────────────
def evaluate(args):
    out = args.output_dir
    os.makedirs(out, exist_ok=True)

    # find checkpoints matching horizon
    pattern  = os.path.join(out, f"*_h{args.horizon}_*_best.pt")
    ckpts    = glob.glob(pattern)
    if not ckpts:
        print(f"[eval] no checkpoints found matching {pattern}")
        return

    all_results = []
    significance_data = {}   # model → per-patient errors

    for ckpt_path in sorted(ckpts):
        run = os.path.basename(ckpt_path).replace("_best.pt", "")
        print(f"\n[eval] ── {run} ──")
        model, sc, args_ck = load_checkpoint(ckpt_path)
        horizon   = args_ck["horizon"]
        window    = args_ck["window"]
        use_resp  = bool(args_ck.get("use_resp", 0))
        sc_std    = float(sc.scale_[0])

        _, _, test_loader, _, test_patients, _ = get_dataloaders(
            data_dir  = args.data_dir,
            window    = window,
            horizon   = horizon,
            use_resp  = use_resp,
            batch_size= 256,
        )

        # -- prediction metrics (all test windows, standardised units -> ms) --
        preds, targets = model_predict_loader(model, test_loader)
        m = prediction_metrics(preds, targets, sc_std)
        print(f"  MAE={m['MAE_ms']:.2f}ms  RMSE={m['RMSE_ms']:.2f}ms  R2={m['R2']:.4f}")

        # -- per-patient predictions in SECONDS (inverse_transform = *std + mean) --
        # Bug fixed: the old code did preds*std and forgot "+ mean", so the
        # "RR series" was ~0 s, got clipped to 100 ms, and every HRV metric was NaN.
        inv = lambda a: sc.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)
        true_list, pred_list, pers_list, pids, mae_model, mae_pers, mae_ma = [], [], [], [], {}, {}, {}
        for pt in test_patients:
            ds = RRDataset([pt], window, horizon, use_resp, sc)
            if len(ds) == 0: continue
            pr, tg = model_predict_loader(model, DataLoader(ds, batch_size=256, shuffle=False))
            pr_s, tg_s = inv(pr), inv(tg)                      # (N, H) seconds
            rr = pt["rr"].astype(float)
            pers = persistence_predict(rr, window, horizon)[:len(pr_s)]
            ma   = moving_avg_predict(rr, window, horizon)[:len(pr_s)]
            mae_model[pt["pid"]] = np.abs(pr_s - tg_s).mean() * 1000
            mae_pers[pt["pid"]]  = np.abs(pers - tg_s).mean() * 1000
            mae_ma[pt["pid"]]    = np.abs(ma   - tg_s).mean() * 1000
            true_list.append(stitch_predictions(tg_s, horizon))
            pred_list.append(stitch_predictions(pr_s, horizon))
            pers_list.append(stitch_predictions(pers, horizon))
            pids.append(pt["pid"])
        significance_data[run] = mae_model
        if "persistence" not in significance_data:
            significance_data["persistence"] = mae_pers
            significance_data["moving_avg5"] = mae_ma
        print(f"  per-patient MAE(ms): model={np.mean(list(mae_model.values())):.2f}  "
              f"persistence={np.mean(list(mae_pers.values())):.2f}  "
              f"moving_avg5={np.mean(list(mae_ma.values())):.2f}")

        # -- HRV comparison: one stitched series per test patient --
        print(f"  HRV inputs: {len(true_list)} patients, lengths {[len(a) for a in true_list]}")
        hrv_tbl  = hrv_error_table(true_list, pred_list, pids)
        hrv_path = os.path.join(out, f"{run}_hrv_errors.csv")
        hrv_tbl.to_csv(hrv_path, index=False)
        hrv_per_patient(true_list, pred_list, pids).to_csv(
            os.path.join(out, f"{run}_hrv_per_patient.csv"), index=False)
        print(f"  HRV saved → {hrv_path}")
        if "persistence_hrv" not in significance_data:      # baseline HRV, once
            significance_data["persistence_hrv"] = None
            hrv_error_table(true_list, pers_list, pids).to_csv(
                os.path.join(out, f"persistence_h{horizon}_hrv_errors.csv"), index=False)

        # -- uncertainty (MC-dropout; not defined for quantile heads) --
        if args_ck.get("loss") == "quantile":
            unc = None
        else:
            print("  MC-dropout uncertainty:")
            unc = uncertainty_evaluation(model, test_loader)

        # -- plots --
        tgt_s_all = inv(targets)
        plot_pred_vs_actual(inv(preds).ravel() * 1000, tgt_s_all.ravel() * 1000, run,
                            os.path.join(out, f"{run}_pred_vs_actual.png"))
        if unc is not None:
            plot_uncertainty_bands(unc["means"], unc["stds"], unc["targets"], run,
                                   os.path.join(out, f"{run}_uncertainty.png"))
            anm = flag_anomalies(preds.ravel(), targets.ravel(), unc["stds"])
            plot_anomalies(tgt_s_all.ravel() * 1000, anm, run,
                           os.path.join(out, f"{run}_anomalies.png"))

        # -- attention heatmap (Transformer only) --
        if args_ck["model"] == "transformer":
            xb, _ = next(iter(test_loader))
            with torch.no_grad():
                model(xb[:1].to(DEVICE))
            attn = model.get_attention()
            if attn is not None:
                plot_attention(attn[0].cpu().numpy(),
                               os.path.join(out, f"{run}_attention.png"))

        meta_path = os.path.join(out, f"{run}_meta.json")
        training_time = json.load(open(meta_path))["training_time_s"] if os.path.exists(meta_path) else -1
        n_params      = json.load(open(meta_path))["n_params"]          if os.path.exists(meta_path) else -1

        all_results.append({
            "run": run, "model": args_ck["model"],
            "horizon": horizon, "window": window,
            "loss": args_ck.get("loss","?"), "use_resp": use_resp,
            **m,
            "MAE_per_patient_ms": float(np.mean(list(mae_model.values()))),
            "training_time_s": training_time, "n_params": n_params,
        })

    # ── significance tests (Wilcoxon) ─────────────────────────────────────────
    significance_data.pop("persistence_hrv", None)
    runs = list(significance_data.keys())
    pval_rows = []
    for i in range(len(runs)):
        for j in range(i+1, len(runs)):
            da, db = significance_data[runs[i]], significance_data[runs[j]]
            common = sorted(set(da) & set(db))          # same patients, paired
            a = [da[k] for k in common]; b = [db[k] for k in common]
            n = len(common)
            if n < 4:
                pv = np.nan
            else:
                try:
                    _, pv = wilcoxon(a, b)
                except Exception:
                    pv = np.nan
            pval_rows.append({"run_a": runs[i], "run_b": runs[j], "p_value": pv})
    pval_df = pd.DataFrame(pval_rows)
    pval_path = os.path.join(out, f"pvalues_h{args.horizon}.csv")
    pval_df.to_csv(pval_path, index=False)
    print(f"\n[eval] p-values → {pval_path}")

    # ── results CSV ───────────────────────────────────────────────────────────
    # baseline rows (mean of per-patient MAE) so models can be judged against persistence
    for name in ("persistence", "moving_avg5"):
        if name in significance_data:
            all_results.append({"run": name, "model": name, "horizon": args.horizon,
                                "MAE_ms": float(np.mean(list(significance_data[name].values()))),
                                "MAE_per_patient_ms": float(np.mean(list(significance_data[name].values())))})
    results_df = pd.DataFrame(all_results)
    res_path   = os.path.join(out, f"results_h{args.horizon}.csv")
    results_df.to_csv(res_path, index=False)
    print(f"[eval] results   → {res_path}")
    print(results_df[["run","MAE_ms","RMSE_ms","R2","training_time_s","n_params"]].to_string(index=False))

    # ── bar chart comparison ──────────────────────────────────────────────────
    if len(results_df) >= 2:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(results_df["run"], results_df["MAE_ms"])
        ax.set_ylabel("MAE (ms)"); ax.set_title(f"MAE comparison (H={args.horizon})")
        plt.xticks(rotation=15, ha="right"); ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        _save(fig, os.path.join(out, f"bar_mae_h{args.horizon}.png"))

    return results_df, pval_df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default=OUTPUT_DIR)
    p.add_argument("--data_dir",   default=DATA_DIR)
    p.add_argument("--horizon",    type=int, default=1)
    args = p.parse_args()
    evaluate(args)
