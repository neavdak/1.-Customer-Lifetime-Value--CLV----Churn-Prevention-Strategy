"""GPU-accelerated Dual-Input SHAP explainability (Tabular + Behavioral Temporal Heatmap)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from tensorflow import keras

from src.config import get_dataset_dirs
from src.model_tf import configure_gpu


def _recommend_retention_action(top_drivers: list[str]) -> str:
    """Map a customer's top SHAP churn drivers to a concrete retention intervention."""
    joined = " ".join(top_drivers).lower()
    rules = [
        (("failed_payment", "zero_or_failed", "electronic_check", "payment"),
         "Payment friction fix: Offer auto-pay switch bonus & retry outreach"),
        (("auto_renew", "cancel"),
         "Renewal rescue: 1-click re-enable auto-renew with 15% loyalty credit"),
        (("month_to_month", "contract"),
         "Contract upgrade: Offer discounted annual plan lock-in"),
        (("activity_drop", "recent_7d", "active_days", "secs"),
         "Re-engagement campaign: Personalized content & comeback discount"),
        (("techsupport", "onlinesecurity", "backup", "deviceprotection"),
         "Value bundle: Free 3-month support/security add-on trial"),
        (("monthlycharges", "spend", "discount", "price"),
         "Price relief: Targeted 15% retention discount on next billing cycle"),
        (("tenure",),
         "Lifecycle check-in: VIP milestone reward or onboarding concierge"),
    ]
    for keywords, action in rules:
        if any(kw in joined for kw in keywords):
            return action
    return "Proactive retention outreach with tailored 15% renewal offer"


def run_shap_explainability(
    dataset: str,
    background_samples: int = 512,
    explain_samples: int = 4000,
    seed: int = 42,
) -> None:
    """Compute SHAP attributions on GPU for both tabular features and behavioral sequences."""
    configure_gpu(use_mixed_precision=False)
    dirs = get_dataset_dirs(dataset)
    proc_dir = dirs["processed"]
    model_dir = dirs["models"]
    out_dir = dirs["outputs"]

    model_path = model_dir / "churn_hybrid.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run training first.")

    loaded = keras.models.load_model(model_path)
    # Wrap as ordered list inputs [tab_input, seq_input] for reliable SHAP GradientExplainer support
    tab_in = loaded.get_layer("tab_input").output
    seq_in = loaded.get_layer("seq_input").output
    wrapped_model = keras.Model(inputs=[tab_in, seq_in], outputs=loaded.output)

    X_train = np.load(proc_dir / "X_train.npy", mmap_mode="r")
    S_train = np.load(proc_dir / "S_train.npy", mmap_mode="r")
    X_test = np.load(proc_dir / "X_test.npy", mmap_mode="r")
    S_test = np.load(proc_dir / "S_test.npy", mmap_mode="r")
    test_meta = pd.read_parquet(proc_dir / "test_meta.parquet")

    with open(proc_dir / "feature_names.json", "r", encoding="utf-8") as f:
        feature_names = json.load(f)
    with open(proc_dir / "seq_channels.json", "r", encoding="utf-8") as f:
        seq_channels = json.load(f)

    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X_train), size=min(background_samples, len(X_train)), replace=False)

    # Prioritize highest expected-revenue-at-risk accounts so Top 10% targets get exact SHAP drivers
    n_explain = min(explain_samples, len(X_test))
    preds_path = model_dir / "test_predictions.parquet"
    clv_path = out_dir / "clv_predictions.parquet"
    if preds_path.exists() and clv_path.exists():
        preds_df = pd.read_parquet(preds_path)[["customer_id", "churn_prob"]]
        clv_df = pd.read_parquet(clv_path)[["customer_id", "predicted_clv_12m"]]
        ranked = (
            test_meta[["customer_id"]]
            .assign(_pos=np.arange(len(test_meta)))
            .merge(preds_df, on="customer_id", how="left")
            .merge(clv_df, on="customer_id", how="left")
        )
        ranked["_rev_risk"] = ranked["churn_prob"].fillna(0.0) * ranked["predicted_clv_12m"].fillna(0.0)
        ex_idx = ranked.sort_values("_rev_risk", ascending=False)["_pos"].head(n_explain).to_numpy()
    else:
        ex_idx = rng.choice(len(X_test), size=n_explain, replace=False)

    X_bg = np.asarray(X_train[bg_idx], dtype=np.float32)
    S_bg = np.asarray(S_train[bg_idx], dtype=np.float32)
    X_ex = np.asarray(X_test[ex_idx], dtype=np.float32)
    S_ex = np.asarray(S_test[ex_idx], dtype=np.float32)

    explainer = shap.GradientExplainer(wrapped_model, [X_bg, S_bg])
    raw_shap = explainer.shap_values([X_ex, S_ex])

    # Handle shap output shape across SHAP versions: [tab, seq] or [[tab, seq]]
    if isinstance(raw_shap, list) and len(raw_shap) == 1 and isinstance(raw_shap[0], list):
        raw_shap = raw_shap[0]

    tab_shap = np.asarray(raw_shap[0])
    seq_shap = np.asarray(raw_shap[1])
    if tab_shap.ndim == 3:
        tab_shap = tab_shap[:, :, 0]
    if seq_shap.ndim == 4:
        seq_shap = seq_shap[:, :, :, 0]

    # 1. Tabular trigger ranking
    triggers_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.abs(tab_shap).mean(axis=0),
            "mean_signed_shap": tab_shap.mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    csv_path = out_dir / "top_churn_triggers.csv"
    triggers_df.to_csv(csv_path, index=False)

    # Per-customer top 2 churn drivers + recommended CRM retention action
    explained_ids = test_meta["customer_id"].iloc[ex_idx].to_numpy()
    reason_rows = []
    for row_i, cid in enumerate(explained_ids):
        vals = tab_shap[row_i]
        pos_order = [int(idx) for idx in np.argsort(vals)[::-1] if vals[idx] > 0]
        abs_order = [int(idx) for idx in np.argsort(np.abs(vals))[::-1]]
        chosen: list[int] = []
        for idx in pos_order + abs_order:
            if idx not in chosen:
                chosen.append(idx)
            if len(chosen) == 2:
                break
        d1_idx = chosen[0]
        d2_idx = chosen[1] if len(chosen) > 1 else chosen[0]
        d1_name, d2_name = feature_names[d1_idx], feature_names[d2_idx]
        reason_rows.append(
            {
                "customer_id": cid,
                "top_driver_1": d1_name,
                "top_driver_1_shap": float(vals[d1_idx]),
                "top_driver_2": d2_name,
                "top_driver_2_shap": float(vals[d2_idx]),
                "recommended_action": _recommend_retention_action([d1_name, d2_name]),
            }
        )
    reasons_path = out_dir / "customer_shap_reasons.parquet"
    pd.DataFrame(reason_rows).to_parquet(reasons_path, index=False)
    print(f"[{dataset}] Saved per-customer retention playbook for {len(reason_rows)} accounts -> {reasons_path}")

    plt.figure(figsize=(10, 7))
    shap.summary_plot(tab_shap, X_ex, feature_names=feature_names, max_display=15, show=False)
    plt.title(f"Top Tabular Churn Triggers ({dataset.upper()} - Hybrid TensorFlow SHAP)")
    plt.tight_layout()
    plot_path = out_dir / "shap_summary.png"
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Temporal behavioral heatmap (Days before expiry x Channel)
    seq_len = seq_shap.shape[1]
    day_labels = [f"D-{seq_len - 1 - d}" for d in range(seq_len)]
    temporal_importance = np.abs(seq_shap).mean(axis=0).T  # (channels, seq_len)

    plt.figure(figsize=(14, 4.8))
    sns.heatmap(
        temporal_importance,
        xticklabels=day_labels,
        yticklabels=seq_channels,
        cmap="YlOrRd",
    )
    plt.xlabel("Days Relative to Window End (D-0 = Most Recent)")
    plt.ylabel("Behavioral Signal")
    plt.title(f"Temporal Churn Driver Heatmap ({dataset.upper()} - Mean |SHAP|)")
    plt.tight_layout()
    heatmap_path = out_dir / "shap_temporal_heatmap.png"
    plt.savefig(heatmap_path, dpi=200)
    plt.close()

    print(f"[{dataset}] Saved tabular triggers -> {csv_path}")
    print(f"[{dataset}] Saved summary plot -> {plot_path} & temporal heatmap -> {heatmap_path}")
    print(triggers_df.head(10).to_string(index=False))
