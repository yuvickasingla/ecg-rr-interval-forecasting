"""
train.py - Train one model (LSTM / GRU / Transformer) with CLI flags.
Saves best checkpoint, loss curves, and training time.

Usage:
  python src/train.py --model lstm --horizon 1 --window 30 \
                      --use_resp 0 --loss mse --epochs 100
"""

import os, time, argparse, json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys; sys.path.insert(0, os.path.dirname(__file__))
from data   import get_dataloaders, DATA_DIR, OUTPUT_DIR
from models import build_model, print_param_table
from losses import get_loss_fn

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULTS = dict(
    model      = "lstm",
    horizon    = 1,
    window     = 30,
    use_resp   = 0,
    loss       = "mse",
    epochs     = 100,
    batch_size = 128,
    lr         = 1e-3,
    patience   = 15,
    clip_grad  = 1.0,
    hrv_lambda = 0.1,
    seed       = 42,
    data_dir   = DATA_DIR,
    output_dir = OUTPUT_DIR,
    pids       = None,   # None = all 53 patients; list = subset
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_name(args) -> str:
    resp = "resp" if args.use_resp else "noresp"
    return f"{args.model}_h{args.horizon}_w{args.window}_{resp}_{args.loss}"


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}  run={run_name(args)}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── data ──────────────────────────────────────────────────────────────────
    pids = getattr(args, "pids", None)   # optional patient subset
    tr_loader, va_loader, _, scaler, _, _ = get_dataloaders(
        data_dir   = args.data_dir,
        window     = args.window,
        horizon    = args.horizon,
        use_resp   = bool(args.use_resp),
        batch_size = args.batch_size,
        pids       = pids,
    )

    in_channels = 2 if args.use_resp else 1

    # ── model ─────────────────────────────────────────────────────────────────
    is_quantile = (args.loss == "quantile")
    model = build_model(args.model, in_channels, args.horizon,
                        quantile=is_quantile,
                        capture_attn=(args.model == "transformer")).to(device)
    print_param_table(in_channels, args.horizon)

    # ── loss, optimizer, scheduler ────────────────────────────────────────────
    loss_fn   = get_loss_fn(args.loss, lam=args.hrv_lambda, horizon=args.horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # verbose removed in PyTorch 2.2+
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, patience=5, factor=0.5)

    # mixed precision — use new API (torch.amp) for PyTorch 2.2+
    use_amp = device.type == "cuda"
    try:
        scaler_amp = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:
        scaler_amp = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ── training loop ─────────────────────────────────────────────────────────
    best_val_loss  = float("inf")
    patience_count = 0
    train_losses, val_losses = [], []
    ckpt_path = os.path.join(args.output_dir, f"{run_name(args)}_best.pt")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        # -- train --
        model.train()
        ep_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = model(xb)
                loss = loss_fn(pred, yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler_amp.step(optimizer)
            scaler_amp.update()
            ep_loss += loss.item() * xb.size(0)
        ep_loss /= max(1, len(tr_loader.dataset))

        # -- validate --
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    pred  = model(xb)
                    v_loss += loss_fn(pred, yb).item() * xb.size(0)
        v_loss /= max(1, len(va_loader.dataset))

        scheduler.step(v_loss)
        train_losses.append(ep_loss)
        val_losses.append(v_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}/{args.epochs}  "
                  f"train={ep_loss:.5f}  val={v_loss:.5f}")

        # -- save best --
        if v_loss < best_val_loss:
            best_val_loss  = v_loss
            patience_count = 0
            torch.save({"model_state": model.state_dict(),
                        "args"       : vars(args),
                        "scaler_mean": scaler.mean_.tolist(),
                        "scaler_std" : scaler.scale_.tolist()},
                       ckpt_path)
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"[train] early stopping at epoch {epoch}")
                break

    elapsed = time.time() - t0
    print(f"[train] done in {elapsed:.1f}s  best_val={best_val_loss:.5f}")

    # ── loss curves ───────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_losses, label="train")
    ax.plot(val_losses,   label="val")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(f"Loss curves – {run_name(args)}")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    curve_path = os.path.join(args.output_dir, f"{run_name(args)}_loss_curve.png")
    fig.savefig(curve_path, dpi=100)
    plt.close()

    # ── metadata ──────────────────────────────────────────────────────────────
    meta = {**vars(args),
            "best_val_loss"  : best_val_loss,
            "training_time_s": elapsed,
            "n_params" : sum(p.numel() for p in model.parameters() if p.requires_grad),
            "checkpoint": ckpt_path,
            "loss_curve": curve_path}
    # pids may not be JSON-serialisable if it's a list; ensure it is
    if meta.get("pids") is not None:
        meta["pids"] = list(meta["pids"])
    meta_path = os.path.join(args.output_dir, f"{run_name(args)}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[train] checkpoint → {ckpt_path}")
    print(f"[train] loss curve  → {curve_path}")
    print(f"[train] metadata    → {meta_path}")
    return model, scaler, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",      default=DEFAULTS["model"],
                   choices=["lstm", "gru", "transformer"])
    p.add_argument("--horizon",    type=int,   default=DEFAULTS["horizon"])
    p.add_argument("--window",     type=int,   default=DEFAULTS["window"])
    p.add_argument("--use_resp",   type=int,   default=DEFAULTS["use_resp"])
    p.add_argument("--loss",       default=DEFAULTS["loss"],
                   choices=["mse", "huber", "hrv", "quantile"])
    p.add_argument("--epochs",     type=int,   default=DEFAULTS["epochs"])
    p.add_argument("--batch_size", type=int,   default=DEFAULTS["batch_size"])
    p.add_argument("--lr",         type=float, default=DEFAULTS["lr"])
    p.add_argument("--patience",   type=int,   default=DEFAULTS["patience"])
    p.add_argument("--hrv_lambda", type=float, default=DEFAULTS["hrv_lambda"])
    p.add_argument("--seed",       type=int,   default=DEFAULTS["seed"])
    p.add_argument("--data_dir",   default=DEFAULTS["data_dir"])
    p.add_argument("--clip_grad", type=float, default=1.0)
    p.add_argument("--output_dir", default=DEFAULTS["output_dir"])
    p.add_argument("--pids", nargs="+", type=int, default=None,
                   help="Patient IDs to use (default: all 53)")
    args = p.parse_args()
    train(args)
