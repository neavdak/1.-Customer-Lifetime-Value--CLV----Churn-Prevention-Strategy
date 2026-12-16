"""Ready-to-use inference API & CLI for the trained Blackwell Multi-Task CLV + Churn model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hw_profile import OUT_DIR, ROOT_DIR, configure_blackwell_runtime

DEFAULT_CKPT = ROOT_DIR / "results" / "blackwell_training" / "clv_multitask_blackwell.pt"
LIVE_CKPT = OUT_DIR / "clv_multitask_blackwell.pt"


class _ResBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.norm1(self.fc1(x))))
        h = self.drop(self.norm2(self.fc2(h)))
        return F.silu(h + self.proj(x))


class HybridBlackwellCLVNet(nn.Module):
    """Dual-input Conv1D + BiGRU + 8-Head Self-Attention + Tabular Residual Multi-Task Network."""

    def __init__(self, n_tab: int, n_seq_ch: int = 6) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_seq_ch, 128, kernel_size=3, padding=1)
        self.conv_norm = nn.LayerNorm(128)
        self.bigru = nn.GRU(128, 128, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(embed_dim=256, num_heads=8, dropout=0.15, batch_first=True)
        self.attn_norm = nn.LayerNorm(256)
        self.seq_proj = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.2))
        self.tab_net = nn.Sequential(
            _ResBlock(n_tab, 512, dropout=0.25),
            _ResBlock(512, 256, dropout=0.25),
            _ResBlock(256, 128, dropout=0.20),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.churn_head = nn.Linear(128, 1)
        self.clv_head = nn.Linear(128, 1)

    def forward(self, x_tab: torch.Tensor, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.conv1(x_seq.transpose(1, 2)).transpose(1, 2))
        h = self.conv_norm(h)
        gru_out, _ = self.bigru(h)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out, need_weights=False)
        seq_h = self.attn_norm(gru_out + attn_out)
        seq_pool = torch.cat([seq_h.mean(dim=1), seq_h.max(dim=1).values], dim=-1)
        seq_emb = self.seq_proj(seq_pool)
        tab_emb = self.tab_net(x_tab)
        fused = self.fusion(torch.cat([tab_emb, seq_emb], dim=-1))
        return self.churn_head(fused).squeeze(-1), self.clv_head(fused).squeeze(-1)


def resolve_clv_checkpoint(checkpoint_path: Optional[str] = None) -> Path:
    if checkpoint_path:
        p = Path(checkpoint_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    if LIVE_CKPT.exists():
        return LIVE_CKPT
    if DEFAULT_CKPT.exists():
        return DEFAULT_CKPT
    raise FileNotFoundError(
        "No trained clv_multitask_blackwell.pt found. Run: python run_blackwell.py train-clv"
    )


def _featurize_for_inference(
    df: pd.DataFrame,
    feature_names: List[str],
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    seq_len: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    work = df.copy()
    work["TotalCharges"] = pd.to_numeric(work["TotalCharges"], errors="coerce")
    work["TotalCharges"] = work["TotalCharges"].fillna(
        work["MonthlyCharges"] * work["tenure"].clip(lower=1)
    )
    tenure = work["tenure"].astype(np.float32).to_numpy()
    monthly = work["MonthlyCharges"].astype(np.float32).to_numpy()
    total = work["TotalCharges"].astype(np.float32).to_numpy()
    avg_spend = total / np.maximum(tenure, 1.0)
    spend_ratio = monthly / np.maximum(avg_spend, 1.0)

    is_m2m = (work["Contract"] == "Month-to-month").astype(np.float32).to_numpy()
    is_echeck = (work["PaymentMethod"] == "Electronic check").astype(np.float32).to_numpy()
    is_autopay = (
        work["PaymentMethod"].astype(str).str.contains("automatic", case=False).astype(np.float32).to_numpy()
    )
    is_fiber = (work["InternetService"] == "Fiber optic").astype(np.float32).to_numpy()

    svc_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    svc_count = sum((work[c] == "Yes").astype(np.float32).to_numpy() for c in svc_cols)
    sec_count = sum((work[c] == "Yes").astype(np.float32).to_numpy() for c in svc_cols[:4])

    num_df = pd.DataFrame(
        {
            "tenure": tenure,
            "tenure_log": np.log1p(tenure),
            "monthly_charges": monthly,
            "total_charges": total,
            "avg_monthly_spend": avg_spend,
            "spend_ratio": spend_ratio,
            "service_count": svc_count,
            "security_count": sec_count,
            "charge_per_service": monthly / np.maximum(svc_count + 1.0, 1.0),
            "is_autopay": is_autopay,
            "SeniorCitizen": work["SeniorCitizen"].astype(np.float32).to_numpy(),
        }
    )
    cat_cols = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]
    cat_df = pd.get_dummies(work[cat_cols], drop_first=False, dtype=np.float32)
    full_df = pd.concat([num_df, cat_df], axis=1).reindex(columns=feature_names, fill_value=0.0)
    X_tab = ((full_df.to_numpy(dtype=np.float32) - scaler_mean) / np.maximum(scaler_scale, 1e-6)).astype(
        np.float32
    )

    n = len(work)
    t_steps = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)[None, :]
    seq = np.zeros((n, seq_len, 6), dtype=np.float32)
    bill_trend = 1.0 + (spend_ratio[:, None] - 1.0) * (t_steps - 0.5)
    seq[:, :, 0] = (monthly[:, None] / 120.0) * np.clip(bill_trend, 0.5, 1.6)
    seq[:, :, 1] = np.clip((tenure[:, None] - (seq_len - 1) * (1.0 - t_steps)) / 72.0, 0.0, 1.0)
    seq[:, :, 2] = (svc_count[:, None] / 6.0) * (0.85 + 0.15 * t_steps)
    seq[:, :, 3] = (sec_count[:, None] / 4.0) * np.ones_like(t_steps)
    friction = (0.55 * is_m2m + 0.35 * is_echeck + 0.10 * is_fiber)[:, None]
    seq[:, :, 4] = friction * (0.75 + 0.25 * t_steps)
    seq[:, :, 5] = monthly[:, None] / np.maximum(avg_spend[:, None], 1.0) - 1.0
    return X_tab, seq


def _recommend_action(row: pd.Series) -> str:
    if str(row.get("PaymentMethod", "")) == "Electronic check":
        return "Payment friction fix: Offer auto-pay switch bonus & retry outreach"
    if str(row.get("Contract", "")) == "Month-to-month" and float(row.get("MonthlyCharges", 0)) >= 70.0:
        return "Price relief + lock-in: 15% retention discount tied to annual plan"
    if str(row.get("Contract", "")) == "Month-to-month":
        return "Contract upgrade: Annual bundle + free security/support add-on"
    return "Lifecycle check-in: VIP milestone reward or concierge outreach"


@torch.no_grad()
def score_customers_csv(
    csv_path: str,
    checkpoint_path: Optional[str] = None,
    out_csv: Optional[str] = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Load trained Blackwell Multi-Task CLV + Churn weights and score every customer in csv_path."""
    hw = configure_blackwell_runtime()
    device = torch.device(hw["device"])
    ckpt_file = resolve_clv_checkpoint(checkpoint_path)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)

    model = HybridBlackwellCLVNet(int(ckpt["tab_dim"]), int(ckpt["seq_ch"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    df = pd.read_csv(csv_path)
    X_tab, S_seq = _featurize_for_inference(
        df,
        feature_names=ckpt["feature_names"],
        scaler_mean=np.asarray(ckpt["scaler_mean"], dtype=np.float32),
        scaler_scale=np.asarray(ckpt["scaler_scale"], dtype=np.float32),
    )

    platt_a = float(ckpt["platt_coef"])
    platt_b = float(ckpt["platt_intercept"])

    probs_all: List[np.ndarray] = []
    clv_all: List[np.ndarray] = []
    bs = 1024
    for i in range(0, len(df), bs):
        xb = torch.from_numpy(X_tab[i : i + bs]).to(device)
        sb = torch.from_numpy(S_seq[i : i + bs]).to(device)
        ch_logit, clv_log = model(xb, sb)
        z = platt_a * ch_logit.float().cpu().numpy() + platt_b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        c = np.expm1(np.clip(clv_log.float().cpu().numpy(), 0.0, 12.0))
        probs_all.append(p)
        clv_all.append(c)

    churn_prob = np.concatenate(probs_all)
    pred_clv = np.concatenate(clv_all)
    rev_at_risk = churn_prob * pred_clv

    res = pd.DataFrame(
        {
            "customer_id": df["customerID"].astype(str),
            "churn_prob": np.round(churn_prob, 4),
            "predicted_clv_12m": np.round(pred_clv, 2),
            "expected_revenue_at_risk": np.round(rev_at_risk, 2),
            "recommended_action": [_recommend_action(df.iloc[idx]) for idx in range(len(df))],
        }
    ).sort_values("expected_revenue_at_risk", ascending=False)

    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_csv, index=False)

    print(
        f"[Blackwell CLV Inference] Loaded {ckpt_file.name} on {hw['device_name']} | "
        f"Scored {len(res):,} accounts | Mean 12m CLV = Rs.{res['predicted_clv_12m'].mean():.2f}"
    )
    print(f"\nTop {top_n} Highest Revenue-at-Risk Accounts:")
    print(res.head(top_n).to_string(index=False))
    return res
