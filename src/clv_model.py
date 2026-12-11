"""12-month Customer Lifetime Value (CLV) estimation using BG/NBD + Gamma-Gamma."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import ConvergenceError

from src.config import BusinessConfig, get_dataset_dirs


def _fit_bgf(rfm: pd.DataFrame) -> BetaGeoFitter | None:
    """Fit BG/NBD with progressive penalizers; return None if collinear/degenerate."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for penalizer in (0.01, 0.1, 0.5, 2.0):
            try:
                bgf = BetaGeoFitter(penalizer_coef=penalizer)
                bgf.fit(rfm["frequency"], rfm["recency"], rfm["T"])
                return bgf
            except (ConvergenceError, ValueError, RuntimeError):
                continue
    return None


def _fit_ggf(freq: pd.Series, monetary: pd.Series) -> GammaGammaFitter | None:
    """Fit Gamma-Gamma with progressive penalizers; return None on non-convergence."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for penalizer in (0.01, 0.1, 0.5, 2.0):
            try:
                ggf = GammaGammaFitter(penalizer_coef=penalizer)
                ggf.fit(freq, monetary)
                return ggf
            except (ConvergenceError, ValueError, RuntimeError):
                continue
    return None


def run_clv_model(dataset: str, biz_cfg: BusinessConfig | None = None) -> None:
    """Fit BG/NBD and Gamma-Gamma models on RFM summary and predict 12-month CLV."""
    biz_cfg = biz_cfg or BusinessConfig()
    dirs = get_dataset_dirs(dataset)
    proc_dir = dirs["processed"]
    out_dir = dirs["outputs"]

    rfm = pd.read_parquet(proc_dir / "rfm_summary.parquet")

    bgf = _fit_bgf(rfm)
    if bgf is not None:
        # Expected transactions over the next 12 months (~365 days; recency/T are in days)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rfm["pred_purchases_12m"] = bgf.conditional_expected_number_of_purchases_up_to_time(
                365.0, rfm["frequency"], rfm["recency"], rfm["T"]
            )
    else:
        print(f"[{dataset}] BG/NBD did not converge; falling back to empirical 12-month rate.")
        rfm["pred_purchases_12m"] = ((rfm["frequency"] + 1.0) / rfm["T"].clip(lower=1.0)) * 365.0

    repeat_mask = (rfm["frequency"] > 0) & (rfm["monetary_value"] > 0)
    ggf = (
        _fit_ggf(rfm.loc[repeat_mask, "frequency"], rfm.loc[repeat_mask, "monetary_value"])
        if bgf is not None and repeat_mask.sum() >= 50
        else None
    )

    if bgf is not None and ggf is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            clv_repeat = ggf.customer_lifetime_value(
                bgf,
                rfm.loc[repeat_mask, "frequency"],
                rfm.loc[repeat_mask, "recency"],
                rfm.loc[repeat_mask, "T"],
                rfm.loc[repeat_mask, "monetary_value"],
                time=biz_cfg.clv_horizon_months,
                discount_rate=0.01,
                freq="D",
            )
        rfm["predicted_clv_12m"] = 0.0
        rfm.loc[repeat_mask, "predicted_clv_12m"] = np.asarray(clv_repeat, dtype=np.float64)

        # Fallback for single-purchase customers (frequency == 0)
        non_repeat = ~repeat_mask
        rfm.loc[non_repeat, "predicted_clv_12m"] = (
            rfm.loc[non_repeat, "pred_purchases_12m"] * rfm.loc[non_repeat, "monetary_value"]
        )
    else:
        rfm["predicted_clv_12m"] = rfm["pred_purchases_12m"] * rfm["monetary_value"]

    rfm["predicted_clv_12m"] = (
        rfm["predicted_clv_12m"].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)
        * biz_cfg.currency_multiplier
    )

    out_path = out_dir / "clv_predictions.parquet"
    rfm[["customer_id", "pred_purchases_12m", "predicted_clv_12m"]].to_parquet(
        out_path, index=False
    )
    print(
        f"[{dataset}] Saved 12-month CLV predictions for {len(rfm)} customers to {out_path} "
        f"(mean CLV = {biz_cfg.currency_symbol}{rfm['predicted_clv_12m'].mean():.2f})"
    )
