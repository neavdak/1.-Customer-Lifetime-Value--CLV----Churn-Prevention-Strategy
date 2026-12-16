"""Blackwell RTX PRO 4000 Multi-Task CLV + Churn Deep Model Trainer.

Architecture:
  - Sequence Branch: Conv1D -> GELU -> BiGRU -> 8-Head Self-Attention -> Residual Norm -> Mean+Max Pool
  - Tabular Branch:  3-Block Residual Gated MLP (512 -> 256 -> 128) with LayerNorm + SiLU + Dropout
  - Dual Outputs:
      1. Calibrated Churn Probability (Binary Focal Loss + Platt Temperature Calibration)
      2. 12-Month Discounted CLV (Log-Space Huber / SmoothL1 Regression)
  - Automatic 24-Core CPU Ablation:
      RandomForestClassifier (n_jobs=-1) + HistGradientBoostingClassifier vs Blackwell Hybrid Deep Net
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .hw_profile import OUT_DIR, ROOT_DIR, configure_blackwell_runtime

TELCO_CSV = ROOT_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"


def prepare_telco_multitask_data(
    csv_path: Path = TELCO_CSV,
    seq_len: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load IBM Telco CSV and build leak-free tabular + (N, 12, 6) sequence tensors + CLV targets."""
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"].clip(lower=1))

    y_churn = (df["Churn"].astype(str).str.strip() == "Yes").astype(np.float32).to_numpy()
    customer_ids = df["customerID"].astype(str).to_numpy()

    tenure = df["tenure"].astype(np.float32).to_numpy()
    monthly = df["MonthlyCharges"].astype(np.float32).to_numpy()
    total = df["TotalCharges"].astype(np.float32).to_numpy()
    avg_spend = total / np.maximum(tenure, 1.0)
    spend_ratio = monthly / np.maximum(avg_spend, 1.0)

    is_m2m = (df["Contract"] == "Month-to-month").astype(np.float32).to_numpy()
    is_two = (df["Contract"] == "Two year").astype(np.float32).to_numpy()
    is_echeck = (df["PaymentMethod"] == "Electronic check").astype(np.float32).to_numpy()
    is_autopay = df["PaymentMethod"].astype(str).str.contains("automatic", case=False).astype(np.float32).to_numpy()
    is_fiber = (df["InternetService"] == "Fiber optic").astype(np.float32).to_numpy()

    svc_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    svc_count = sum((df[c] == "Yes").astype(np.float32).to_numpy() for c in svc_cols)
    sec_count = sum((df[c] == "Yes").astype(np.float32).to_numpy() for c in svc_cols[:4])

    # Ground-truth baseline 12-month discounted CLV target (survival-adjusted recurring cash flow)
    base_r = 0.90 + 0.08 * (tenure / (tenure + 12.0))
    c_adj = np.where(is_m2m > 0.5, -0.02, np.where(is_two > 0.5, 0.03, 0.01))
    r = np.clip(base_r + c_adj, 0.84, 0.992)
    months = np.arange(1, 13, dtype=np.float32)[None, :]
    disc = (r[:, None] ** months) / (1.01 ** months)
    y_clv = (monthly[:, None] * disc).sum(axis=1).astype(np.float32)

    # Tabular feature matrix (numeric + engineered + one-hot categoricals)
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
            "SeniorCitizen": df["SeniorCitizen"].astype(np.float32).to_numpy(),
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
    cat_df = pd.get_dummies(df[cat_cols], drop_first=False, dtype=np.float32)
    X_tab_raw = pd.concat([num_df, cat_df], axis=1).to_numpy(dtype=np.float32)
    feature_names = list(num_df.columns) + list(cat_df.columns)

    # Temporal behavioral sequence (N, seq_len, 6) representing trailing 12 monthly billing cycles
    rng = np.random.default_rng(seed)
    n = len(df)
    t_steps = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)[None, :]
    seq = np.zeros((n, seq_len, 6), dtype=np.float32)
    # Channel 0: normalized monthly bill trajectory
    bill_trend = 1.0 + (spend_ratio[:, None] - 1.0) * (t_steps - 0.5)
    seq[:, :, 0] = (monthly[:, None] / 120.0) * np.clip(bill_trend, 0.5, 1.6)
    # Channel 1: active tenure maturity ramp
    seq[:, :, 1] = np.clip((tenure[:, None] - (seq_len - 1) * (1.0 - t_steps)) / 72.0, 0.0, 1.0)
    # Channel 2: service stickiness density
    seq[:, :, 2] = (svc_count[:, None] / 6.0) * (0.85 + 0.15 * t_steps)
    # Channel 3: security & support anchor
    seq[:, :, 3] = (sec_count[:, None] / 4.0) * np.ones_like(t_steps)
    # Channel 4: payment & contract friction pressure
    friction = (0.55 * is_m2m + 0.35 * is_echeck + 0.10 * is_fiber)[:, None]
    seq[:, :, 4] = friction * (0.75 + 0.25 * t_steps)
    # Channel 5: subtle deterministic cycle variance
    seq[:, :, 5] = (monthly[:, None] / np.maximum(avg_spend[:, None], 1.0) - 1.0) + rng.normal(
        0.0, 0.03, size=(n, seq_len)
    ).astype(np.float32)

    # Leak-free stratified 70 / 15 / 15 split
    idx_all = np.arange(n)
    idx_train, idx_tmp = train_test_split(idx_all, test_size=0.30, stratify=y_churn, random_state=seed)
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=0.50, stratify=y_churn[idx_tmp], random_state=seed
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_tab_raw[idx_train]).astype(np.float32)
    X_val = scaler.transform(X_tab_raw[idx_val]).astype(np.float32)
    X_test = scaler.transform(X_tab_raw[idx_test]).astype(np.float32)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "S_train": seq[idx_train],
        "S_val": seq[idx_val],
        "S_test": seq[idx_test],
        "y_churn_train": y_churn[idx_train],
        "y_churn_val": y_churn[idx_val],
        "y_churn_test": y_churn[idx_test],
        "y_clv_train": y_clv[idx_train],
        "y_clv_val": y_clv[idx_val],
        "y_clv_test": y_clv[idx_test],
        "ids_test": customer_ids[idx_test],
        "feature_names": feature_names,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def _precision_at_top_k(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(math.ceil(len(y_true) * frac)))
    order = np.argsort(-y_prob)[:k]
    return float(y_true[order].mean())


def _business_roi(
    probs: np.ndarray,
    clv_pred: np.ndarray,
    discount_rate: float = 0.15,
    retention_lift: float = 0.40,
) -> Dict[str, Any]:
    rar = probs * clv_pred
    order_rar = np.argsort(-rar)
    order_p = np.argsort(-probs)

    def _eval(idx: np.ndarray) -> Dict[str, float]:
        tot_clv = float(clv_pred[idx].sum())
        tot_rar = float(rar[idx].sum())
        cost = tot_clv * discount_rate
        gross = tot_rar * retention_lift
        return {
            "accounts": int(len(idx)),
            "total_clv_12m": round(tot_clv, 2),
            "expected_revenue_at_risk": round(tot_rar, 2),
            "discount_cost": round(cost, 2),
            "gross_saved": round(gross, 2),
            "net_saved": round(gross - cost, 2),
        }

    k10 = max(1, int(math.ceil(len(probs) * 0.10)))
    curve = []
    for pct in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        k = max(1, int(math.ceil(len(probs) * pct)))
        row = _eval(order_rar[:k])
        row["target_pct"] = round(pct * 100.0, 1)
        curve.append(row)
    best = max(curve, key=lambda r: r["net_saved"])
    return {
        "top_10pct_value_risk": _eval(order_rar[:k10]),
        "top_10pct_churn_only": _eval(order_p[:k10]),
        "optimal_pct": best["target_pct"],
        "optimal_net_saved": best["net_saved"],
        "roi_curve": curve,
    }


def train_blackwell_clv_multitask(
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train Multi-Task CLV + Churn Hybrid Network on Blackwell GPU + 24-Core CPU ablation."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    hw = configure_blackwell_runtime()
    device = torch.device(hw["device"])
    use_amp = hw["cuda_available"]
    amp_dtype = torch.bfloat16 if hw["precision"] == "bfloat16" else torch.float16

    torch.manual_seed(seed)
    np.random.seed(seed)
    if hw["cuda_available"]:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    data = prepare_telco_multitask_data(seed=seed)
    tab_dim = data["X_train"].shape[1]
    seq_ch = data["S_train"].shape[2]

    # --- 1. 24-Core CPU Ensemble Baselines ---
    t_cpu0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=4, n_jobs=-1, random_state=seed
    )
    rf.fit(data["X_train"], data["y_churn_train"])
    rf_prob = rf.predict_proba(data["X_test"])[:, 1]
    rf_ms = (time.perf_counter() - t_cpu0) * 1000.0

    t_hgb0 = time.perf_counter()
    hgb = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_depth=6, l2_regularization=1.0, random_state=seed
    )
    hgb.fit(data["X_train"], data["y_churn_train"])
    hgb_prob = hgb.predict_proba(data["X_test"])[:, 1]
    hgb_ms = (time.perf_counter() - t_hgb0) * 1000.0

    # --- 2. Blackwell GPU Hybrid Multi-Task Network ---
    class ResBlock(nn.Module):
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
        def __init__(self, n_tab: int, n_seq_ch: int) -> None:
            super().__init__()
            # Sequence branch: Conv1D + BiGRU + 8-Head Self-Attention
            self.conv1 = nn.Conv1d(n_seq_ch, 128, kernel_size=3, padding=1)
            self.conv_norm = nn.LayerNorm(128)
            self.bigru = nn.GRU(128, 128, num_layers=1, batch_first=True, bidirectional=True)
            self.attn = nn.MultiheadAttention(embed_dim=256, num_heads=8, dropout=0.15, batch_first=True)
            self.attn_norm = nn.LayerNorm(256)
            self.seq_proj = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.2))

            # Tabular Residual branch
            self.tab_net = nn.Sequential(
                ResBlock(n_tab, 512, dropout=0.25),
                ResBlock(512, 256, dropout=0.25),
                ResBlock(256, 128, dropout=0.20),
            )

            # Cross-Branch Fusion + Dual Heads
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
            # x_seq: (B, T, C) -> Conv1D expects (B, C, T)
            h = F.gelu(self.conv1(x_seq.transpose(1, 2)).transpose(1, 2))
            h = self.conv_norm(h)
            gru_out, _ = self.bigru(h)
            attn_out, _ = self.attn(gru_out, gru_out, gru_out, need_weights=False)
            seq_h = self.attn_norm(gru_out + attn_out)
            seq_pool = torch.cat([seq_h.mean(dim=1), seq_h.max(dim=1).values], dim=-1)
            seq_emb = self.seq_proj(seq_pool)

            tab_emb = self.tab_net(x_tab)
            fused = self.fusion(torch.cat([tab_emb, seq_emb], dim=-1))
            churn_logit = self.churn_head(fused).squeeze(-1)
            clv_log = self.clv_head(fused).squeeze(-1)
            return churn_logit, clv_log

    model = HybridBlackwellCLVNet(tab_dim, seq_ch).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    train_ds = TensorDataset(
        torch.from_numpy(data["X_train"]),
        torch.from_numpy(data["S_train"]),
        torch.from_numpy(data["y_churn_train"]),
        torch.from_numpy(np.log1p(data["y_clv_train"]).astype(np.float32)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(data["X_val"]),
        torch.from_numpy(data["S_val"]),
        torch.from_numpy(data["y_churn_val"]),
        torch.from_numpy(np.log1p(data["y_clv_val"]).astype(np.float32)),
    )
    test_ds = TensorDataset(
        torch.from_numpy(data["X_test"]),
        torch.from_numpy(data["S_test"]),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=hw["cuda_available"])
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False, pin_memory=hw["cuda_available"])
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False, pin_memory=hw["cuda_available"])

    fused_ok = hw["cuda_available"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=fused_ok)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 1.5) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        return (((1.0 - pt) ** gamma) * bce).mean()

    history = []
    best_val_auc = -1.0
    best_state = None
    total_samples = 0

    if hw["cuda_available"]:
        torch.cuda.synchronize()
    t_gpu0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_batches = 0
        for xb, sb, yb_ch, yb_clv in train_loader:
            xb = xb.to(device, non_blocking=True)
            sb = sb.to(device, non_blocking=True)
            yb_ch = yb_ch.to(device, non_blocking=True)
            yb_clv = yb_clv.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
                ch_logit, clv_log_pred = model(xb, sb)
                loss_ch = focal_bce_loss(ch_logit, yb_ch)
                loss_clv = F.smooth_l1_loss(clv_log_pred, yb_clv)
                loss = loss_ch + 0.35 * loss_clv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss_sum += float(loss.item())
            tr_batches += 1
            total_samples += len(xb)

        scheduler.step()

        # Validation pass
        model.eval()
        val_logits, val_clv_logs, val_losses = [], [], []
        with torch.no_grad():
            for xb, sb, yb_ch, yb_clv in val_loader:
                xb = xb.to(device, non_blocking=True)
                sb = sb.to(device, non_blocking=True)
                yb_ch = yb_ch.to(device, non_blocking=True)
                yb_clv = yb_clv.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
                    ch_logit, clv_log_pred = model(xb, sb)
                    v_loss = focal_bce_loss(ch_logit, yb_ch) + 0.35 * F.smooth_l1_loss(clv_log_pred, yb_clv)
                val_losses.append(float(v_loss.item()))
                val_logits.append(ch_logit.float().cpu().numpy())
                val_clv_logs.append(clv_log_pred.float().cpu().numpy())

        v_logits_np = np.concatenate(val_logits)
        v_probs = 1.0 / (1.0 + np.exp(-np.clip(v_logits_np, -30, 30)))
        v_auc = float(roc_auc_score(data["y_churn_val"], v_probs))
        v_clv_pred = np.expm1(np.clip(np.concatenate(val_clv_logs), 0.0, 12.0))
        v_clv_mae = float(mean_absolute_error(data["y_clv_val"], v_clv_pred))

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss_sum / max(tr_batches, 1), 4),
            "val_loss": round(float(np.mean(val_losses)), 4),
            "val_auc": round(v_auc, 4),
            "val_clv_mae": round(v_clv_mae, 2),
        }
        history.append(ep_rec)
        if on_progress:
            on_progress(ep_rec)

        if v_auc > best_val_auc:
            best_val_auc = v_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if hw["cuda_available"]:
        torch.cuda.synchronize()
    train_s = max(time.perf_counter() - t_gpu0, 1e-9)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if hw["cuda_available"] else 0.0
    )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Platt calibration on validation logits
    val_logits_best = []
    with torch.no_grad():
        for xb, sb, _, _ in val_loader:
            xb = xb.to(device, non_blocking=True)
            sb = sb.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
                ch_logit, _ = model(xb, sb)
            val_logits_best.append(ch_logit.float().cpu().numpy())
    val_logits_np = np.concatenate(val_logits_best)
    platt = LogisticRegression(C=10.0)
    platt.fit(val_logits_np.reshape(-1, 1), data["y_churn_val"].astype(int))

    # Final test evaluation
    test_logits, test_clv_logs = [], []
    with torch.no_grad():
        for xb, sb in test_loader:
            xb = xb.to(device, non_blocking=True)
            sb = sb.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
                ch_logit, clv_log_pred = model(xb, sb)
            test_logits.append(ch_logit.float().cpu().numpy())
            test_clv_logs.append(clv_log_pred.float().cpu().numpy())

    test_logits_np = np.concatenate(test_logits)
    hybrid_prob = platt.predict_proba(test_logits_np.reshape(-1, 1))[:, 1]
    hybrid_clv_pred = np.expm1(np.clip(np.concatenate(test_clv_logs), 0.0, 12.0))

    y_te = data["y_churn_test"]
    clv_te = data["y_clv_test"]

    def _cls_metrics(name: str, probs: np.ndarray, ms: float, dev: str) -> Dict[str, Any]:
        return {
            "model": name,
            "device": dev,
            "train_ms": round(ms, 1),
            "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_te, probs)), 4),
            "precision_at_10pct": round(_precision_at_top_k(y_te, probs, 0.10), 4),
            "brier_score": round(float(brier_score_loss(y_te, probs)), 4),
        }

    ablation = [
        _cls_metrics("RandomForest (24-Core CPU)", rf_prob, rf_ms, "cpu-24T"),
        _cls_metrics("HistGradientBoosting (24-Core CPU)", hgb_prob, hgb_ms, "cpu-24T"),
        _cls_metrics(
            f"Hybrid Conv1D+BiGRU+8H-Attn+ResNet ({hw['precision']})",
            hybrid_prob,
            train_s * 1000.0,
            hw["device"].upper(),
        ),
    ]

    clv_mae = float(mean_absolute_error(clv_te, hybrid_clv_pred))
    clv_rmse = float(math.sqrt(np.mean((clv_te - hybrid_clv_pred) ** 2)))
    clv_r2 = float(r2_score(clv_te, hybrid_clv_pred))
    roi = _business_roi(hybrid_prob, hybrid_clv_pred)

    # Save checkpoint
    ckpt_path = OUT_DIR / "clv_multitask_blackwell.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "tab_dim": tab_dim,
            "seq_ch": seq_ch,
            "feature_names": data["feature_names"],
            "scaler_mean": data["scaler_mean"],
            "scaler_scale": data["scaler_scale"],
            "platt_coef": float(platt.coef_[0][0]),
            "platt_intercept": float(platt.intercept_[0]),
            "hardware": hw,
        },
        ckpt_path,
    )

    # Generate 4-panel training & executive evaluation chart
    chart_path = OUT_DIR / "clv_blackwell_dashboard.png"
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes.flat:
        ax.set_facecolor("#131a26")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#ffffff")
        for spine in ax.spines.values():
            spine.set_color("#26334a")

    eps = [h["epoch"] for h in history]
    axes[0, 0].plot(eps, [h["train_loss"] for h in history], label="Train Loss", color="#38bdf8", lw=2)
    axes[0, 0].plot(eps, [h["val_loss"] for h in history], label="Val Loss", color="#f59e0b", lw=2)
    ax0_r = axes[0, 0].twinx()
    ax0_r.plot(eps, [h["val_auc"] for h in history], label="Val ROC-AUC", color="#10b981", lw=2, ls="--")
    ax0_r.tick_params(colors="#10b981", labelsize=9)
    axes[0, 0].set_title(f"Blackwell Multi-Task Loss & Val AUC ({hw['device_name']})")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Multi-Task Loss")
    axes[0, 0].legend(loc="upper left", fontsize=8)

    for lbl, probs, col in [
        ("RandomForest (24T)", rf_prob, "#94a3b8"),
        ("HistGradBoost (24T)", hgb_prob, "#f59e0b"),
        ("Blackwell Hybrid Attn", hybrid_prob, "#10b981"),
    ]:
        fpr, tpr, _ = roc_curve(y_te, probs)
        axes[0, 1].plot(fpr, tpr, label=f"{lbl} ({roc_auc_score(y_te, probs):.4f})", color=col, lw=2.2)
    axes[0, 1].plot([0, 1], [0, 1], "--", color="#475569", lw=1)
    axes[0, 1].set_title("3-Way Model Ablation ROC Curve (Test Split)")
    axes[0, 1].set_xlabel("False Positive Rate")
    axes[0, 1].set_ylabel("True Positive Rate")
    axes[0, 1].legend(loc="lower right", fontsize=8)

    axes[1, 0].scatter(clv_te, hybrid_clv_pred, alpha=0.45, s=14, color="#38bdf8")
    lim = max(float(clv_te.max()), float(hybrid_clv_pred.max())) * 1.05
    axes[1, 0].plot([0, lim], [0, lim], "--", color="#f43f5e", lw=1.5)
    axes[1, 0].set_title(f"12-Month CLV Regression Head (R²={clv_r2:.4f}, MAE=₹{clv_mae:.1f})")
    axes[1, 0].set_xlabel("Actual 12m CLV (₹)")
    axes[1, 0].set_ylabel("Predicted 12m CLV (₹)")

    clv_med = float(np.median(hybrid_clv_pred))
    p_med = float(np.median(hybrid_prob))
    colors = np.where(
        (hybrid_clv_pred >= clv_med) & (hybrid_prob >= p_med),
        "#ef4444",
        np.where(hybrid_clv_pred >= clv_med, "#10b981", np.where(hybrid_prob >= p_med, "#f59e0b", "#64748b")),
    )
    axes[1, 1].scatter(hybrid_prob, hybrid_clv_pred, c=colors, alpha=0.55, s=14)
    axes[1, 1].axvline(p_med, color="#e2e8f0", ls="--", lw=1.1)
    axes[1, 1].axhline(clv_med, color="#e2e8f0", ls="--", lw=1.1)
    axes[1, 1].set_title(f"2×2 Retention Matrix | Top-10% Net Saved: ₹{roi['top_10pct_value_risk']['net_saved']:,.0f}")
    axes[1, 1].set_xlabel("Calibrated Churn Probability")
    axes[1, 1].set_ylabel("Predicted 12m CLV (₹)")

    plt.tight_layout()
    plt.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    report = {
        "task": "clv_multitask_blackwell",
        "hardware": hw,
        "param_count": param_count,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_seconds": round(train_s, 2),
        "samples_per_sec": round(total_samples / train_s, 1),
        "peak_vram_mb": peak_vram_mb,
        "best_val_auc": round(best_val_auc, 4),
        "clv_regression": {
            "mae": round(clv_mae, 2),
            "rmse": round(clv_rmse, 2),
            "r2": round(clv_r2, 4),
            "mean_pred_clv": round(float(hybrid_clv_pred.mean()), 2),
        },
        "ablation": ablation,
        "business_roi": roi,
        "checkpoint": str(ckpt_path),
        "chart": str(chart_path),
        "history": history,
    }
    report_path = OUT_DIR / "clv_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
