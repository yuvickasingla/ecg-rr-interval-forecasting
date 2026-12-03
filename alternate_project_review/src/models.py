"""
models.py - LSTM, GRU, and Transformer models for RR-interval forecasting.
All models accept input (batch, W, C) and output (batch, H).
Uncertainty: MC-dropout (always) + optional quantile head (3 outputs per step).
"""

import math
import torch
import torch.nn as nn


# ── Sinusoidal positional encoding ───────────────────────────────────────────
class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):  # x: (B, T, d_model)
        return self.drop(x + self.pe[:, :x.size(1)])


# ── Transformer with retrievable attention ───────────────────────────────────
class _AttentionCapture(nn.TransformerEncoderLayer):
    """TransformerEncoderLayer that stores self-attention weights on request."""
    def __init__(self, *args, capture_attn=False, **kwargs):
        super().__init__(*args, **kwargs, batch_first=True)
        self.capture_attn = capture_attn
        self._last_attn = None

    def forward(self, src, src_mask=None, src_key_padding_mask=None, **kwargs):
        # Manually run self-attention to capture weights when requested
        if self.capture_attn:
            x = src
            attn_out, attn_w = self.self_attn(x, x, x, need_weights=True,
                                               average_attn_weights=True)
            self._last_attn = attn_w.detach()
            # rest of the layer: add+norm, ffn, add+norm
            x = self.norm1(src + self.dropout(attn_out))
            x = self.norm2(x + self.dropout(self.linear2(
                    self.dropout(self.activation(self.linear1(x))))))
            return x
        return super().forward(src, src_mask, src_key_padding_mask, **kwargs)


# ── LSTM ─────────────────────────────────────────────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, in_channels=1, hidden=64, n_layers=2,
                 dropout=0.2, horizon=1, quantile=False):
        super().__init__()
        self.quantile = quantile
        out_dim = horizon * 3 if quantile else horizon

        self.rnn = nn.LSTM(in_channels, hidden, n_layers,
                           batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, out_dim)
        self.horizon = horizon

    def forward(self, x):   # x: (B, W, C)
        out, _ = self.rnn(x)
        h = self.drop(out[:, -1, :])  # last timestep
        y = self.head(h)              # (B, H) or (B, H*3)
        if self.quantile:
            # reshape to (B, H, 3) → q10, q50, q90 along last dim
            return y.view(y.size(0), self.horizon, 3)
        return y


# ── GRU ──────────────────────────────────────────────────────────────────────
class GRUModel(nn.Module):
    def __init__(self, in_channels=1, hidden=64, n_layers=2,
                 dropout=0.2, horizon=1, quantile=False):
        super().__init__()
        self.quantile = quantile
        out_dim = horizon * 3 if quantile else horizon

        self.rnn = nn.GRU(in_channels, hidden, n_layers,
                          batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, out_dim)
        self.horizon = horizon

    def forward(self, x):
        out, _ = self.rnn(x)
        h = self.drop(out[:, -1, :])
        y = self.head(h)
        if self.quantile:
            return y.view(y.size(0), self.horizon, 3)
        return y


# ── Transformer ───────────────────────────────────────────────────────────────
class TransformerModel(nn.Module):
    def __init__(self, in_channels=1, d_model=64, n_heads=4, n_layers=2,
                 dim_ff=128, dropout=0.1, horizon=1, quantile=False,
                 capture_attn=False):
        super().__init__()
        self.quantile = quantile
        self.capture_attn = capture_attn
        out_dim = horizon * 3 if quantile else horizon

        self.proj   = nn.Linear(in_channels, d_model)
        self.pe     = SinusoidalPE(d_model, dropout=dropout)

        # Build encoder layers; last layer captures attention if requested
        layers = []
        for i in range(n_layers):
            cap = (capture_attn and i == n_layers - 1)
            layers.append(_AttentionCapture(
                d_model, n_heads, dim_ff, dropout, capture_attn=cap))
        self.encoder = nn.ModuleList(layers)
        self.norm    = nn.LayerNorm(d_model)

        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, out_dim)
        self.horizon = horizon

    def forward(self, x):   # x: (B, W, C)
        x = self.pe(self.proj(x))   # (B, W, d_model)
        for layer in self.encoder:
            x = layer(x)
        x = self.norm(x)
        h = self.drop(x.mean(dim=1))  # mean pooling over time
        y = self.head(h)
        if self.quantile:
            return y.view(y.size(0), self.horizon, 3)
        return y

    def get_attention(self):
        """Return attention weights from last encoder layer, or None."""
        last = self.encoder[-1]
        if isinstance(last, _AttentionCapture):
            return last._last_attn   # (B, W, W)
        return None


# ── MC-dropout inference ──────────────────────────────────────────────────────
@torch.no_grad()
def mc_dropout_predict(model: nn.Module, x: torch.Tensor,
                       n_passes: int = 30) -> tuple:
    """
    Run n_passes forward passes with dropout active.
    Returns (mean, std) both shape (B, H).
    Works for non-quantile models only.
    """
    model.train()   # keep dropout active
    preds = torch.stack([model(x) for _ in range(n_passes)], dim=0)  # (P, B, H)
    model.eval()
    return preds.mean(0), preds.std(0)


# ── Parameter count table ─────────────────────────────────────────────────────
def print_param_table(in_channels: int = 1, horizon: int = 1):
    models = {
        "LSTM"       : LSTMModel(in_channels, horizon=horizon),
        "GRU"        : GRUModel(in_channels, horizon=horizon),
        "Transformer": TransformerModel(in_channels, horizon=horizon),
    }
    print(f"\n{'Model':<15} {'Parameters':>12}")
    print("-" * 28)
    for name, m in models.items():
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"{name:<15} {n:>12,}")
    print()


# ── Factory ───────────────────────────────────────────────────────────────────
def build_model(name: str, in_channels: int, horizon: int,
                quantile: bool = False, capture_attn: bool = False) -> nn.Module:
    name = name.lower()
    if name == "lstm":
        return LSTMModel(in_channels, horizon=horizon, quantile=quantile)
    if name == "gru":
        return GRUModel(in_channels, horizon=horizon, quantile=quantile)
    if name == "transformer":
        return TransformerModel(in_channels, horizon=horizon,
                                quantile=quantile, capture_attn=capture_attn)
    raise ValueError(f"Unknown model: {name}")


if __name__ == "__main__":
    print_param_table(in_channels=1, horizon=1)
    print_param_table(in_channels=2, horizon=5)

    # shape smoke test
    x = torch.randn(8, 30, 2)
    for name in ["lstm", "gru", "transformer"]:
        m = build_model(name, 2, 5)
        y = m(x)
        print(f"{name}: input {tuple(x.shape)} → output {tuple(y.shape)}")
