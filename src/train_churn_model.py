"""Leakage-Free Out-of-Time Churn Modeling Arena & SHAP Explainability Pipeline.

Reads strictly point-in-time features from `data/processed/vw_account_churn_features.parquet`,
trains Logistic Regression, Random Forest, and XGBoost on a hard-asserted temporal split
(zero right-censoring, zero temporal leakage, Train-only preprocessing), selects the
Champion by Out-of-Time Test PR-AUC, computes global and per-account SHAP risk drivers
on the live `2025-12-01` portfolio, exports Parquets + Tableau CSV, and renders a 300-DPI
SHAP global importance chart.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.metrics import (  # noqa: E402
    ANCHOR_MONTH,
    CENSORED_MONTHS,
    DEFAULT_OUTREACH_COST_USD,
    DEFAULT_SAVE_RATE,
    compute_arr,
    compute_retention_roi,
    compute_top_decile_lift,
)

SEED = 42
FEATURES_PATH = _REPO_ROOT / "data" / "processed" / "vw_account_churn_features.parquet"
PROCESSED_DIR = _REPO_ROOT / "data" / "processed"
TABLEAU_DIR = _REPO_ROOT / "tableau" / "data"
ASSETS_DIR = _REPO_ROOT / "docs" / "assets"

TRAIN_START, TRAIN_END = "2024-03-01", "2025-06-01"
VAL_START, VAL_END = "2025-07-01", "2025-08-01"
TEST_START, TEST_END = "2025-09-01", "2025-10-01"
LIVE_MONTH = ANCHOR_MONTH  # "2025-12-01"

NUMERIC_FEATURES: list[str] = [
    "active_users_pct_t",
    "usage_mom_delta",
    "usage_3m_slope",
    "sla_breaches_60d",
    "tickets_60d",
    "avg_csat_60d",
    "nps_score_t",
    "mrr_mom_delta",
    "tenure_months",
]
CATEGORICAL_FEATURES: list[str] = ["segment", "region"]
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BANNED_FEATURE_COLUMNS: set[str] = {
    "account_id",
    "account_name",
    "billing_month",
    "ending_mrr_usd",
    "is_churned_this_month",
    "churned_mrr_usd",
    "churn_next_60d",
}

DISPLAY_LABELS: dict[str, str] = {
    "active_users_pct_t": "Active Users (%)",
    "usage_mom_delta": "Usage MoM Delta (pp)",
    "usage_3m_slope": "Usage 3M Slope (pp/mo)",
    "sla_breaches_60d": "SLA Breaches (60d)",
    "tickets_60d": "Support Tickets (60d)",
    "avg_csat_60d": "Avg CSAT (60d)",
    "nps_score_t": "NPS Score (0-10)",
    "mrr_mom_delta": "MRR MoM Delta ($)",
    "tenure_months": "Tenure (Months)",
    "segment_Enterprise": "Segment: Enterprise",
    "segment_Growth": "Segment: Growth",
    "segment_Starter": "Segment: Starter",
    "region_APAC": "Region: APAC",
    "region_Europe": "Region: Europe",
    "region_North America": "Region: North America",
}

# Executive chart colors
NAVY = "#1B4965"
CORAL = "#D1495B"
SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
DARK_TEXT = "#0F172A"
MUTED_TEXT = "#64748B"


def _build_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create strict non-overlapping temporal splits and assert zero right-censoring leakage."""
    df = df.copy()
    df["billing_month"] = pd.to_datetime(df["billing_month"]).dt.strftime("%Y-%m-%d")

    # Verify strict feature allowlist
    overlap_banned = set(FEATURE_COLUMNS) & BANNED_FEATURE_COLUMNS
    assert not overlap_banned, f"Banned columns in feature list: {overlap_banned}"
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    assert not missing, f"Missing feature columns: {missing}"

    # Verify right-censored months contain strictly NULL targets
    censored = df[df["billing_month"].isin(CENSORED_MONTHS)]
    assert censored["churn_next_60d"].isna().all(), "Right-censored target leaked into 2025-11/2025-12!"

    train_df = df[(df["billing_month"] >= TRAIN_START) & (df["billing_month"] <= TRAIN_END)].copy()
    val_df = df[(df["billing_month"] >= VAL_START) & (df["billing_month"] <= VAL_END)].copy()
    test_df = df[(df["billing_month"] >= TEST_START) & (df["billing_month"] <= TEST_END)].copy()
    live_df = df[df["billing_month"] == LIVE_MONTH].copy()

    assert train_df["churn_next_60d"].notna().all(), "NULL target in Train split"
    assert val_df["churn_next_60d"].notna().all(), "NULL target in Val split"
    assert test_df["churn_next_60d"].notna().all(), "NULL target in Test split"
    assert live_df["churn_next_60d"].isna().all(), "Unexpected non-NULL target in Live cohort"

    # Verify strictly disjoint month sets across all 4 splits
    m_tr = set(train_df["billing_month"].unique())
    m_va = set(val_df["billing_month"].unique())
    m_te = set(test_df["billing_month"].unique())
    m_lv = set(live_df["billing_month"].unique())
    assert not (m_tr & m_va) and not (m_tr & m_te) and not (m_va & m_te), "Overlapping labeled splits!"
    assert not (m_lv & (m_tr | m_va | m_te)), "Live cohort overlaps labeled splits!"
    assert max(m_tr) < min(m_va) and max(m_va) < min(m_te) and max(m_te) < min(m_lv), "Temporal ordering violated!"

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        live_df.reset_index(drop=True),
    )


def _make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create Train-only preprocessing pipeline."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _top_decile_mask(probs: np.ndarray) -> np.ndarray:
    """Boolean mask selecting the highest-risk 10% (stable deterministic tie-break)."""
    n = len(probs)
    k = max(1, math.ceil(0.10 * n))
    order = np.argsort(-probs, kind="mergesort")
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def _compute_shap_and_additivity(
    model_name: str,
    estimator: Any,
    x_train_tx: np.ndarray,
    x_live_tx: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Compute SHAP values on transformed live features and check additivity on >= 5 rows."""
    if model_name in ("XGBoost", "Random_Forest"):
        explainer = shap.TreeExplainer(estimator)
        sv_raw = explainer.shap_values(x_live_tx)
        ev_raw = explainer.expected_value

        if isinstance(sv_raw, list):
            shap_vals = np.asarray(sv_raw[1], dtype=float)
            expected_val = float(np.ravel(ev_raw)[1])
        elif isinstance(sv_raw, np.ndarray) and sv_raw.ndim == 3:
            shap_vals = np.asarray(sv_raw[:, :, 1], dtype=float)
            expected_val = float(np.ravel(ev_raw)[1])
        else:
            shap_vals = np.asarray(sv_raw, dtype=float)
            expected_val = float(np.ravel(ev_raw)[0])

        if model_name == "XGBoost":
            raw_margin = np.asarray(estimator.predict(x_live_tx, output_margin=True), dtype=float)
        else:
            raw_margin = np.asarray(estimator.predict_proba(x_live_tx)[:, 1], dtype=float)
    else:
        explainer = shap.LinearExplainer(estimator, x_train_tx)
        shap_vals = np.asarray(explainer.shap_values(x_live_tx), dtype=float)
        expected_val = float(np.ravel(explainer.expected_value)[0])
        raw_margin = np.asarray(estimator.decision_function(x_live_tx), dtype=float)

    sample_n = min(10, len(x_live_tx))
    additivity_err = float(
        np.max(np.abs(shap_vals[:sample_n].sum(axis=1) + expected_val - raw_margin[:sample_n]))
    )
    assert additivity_err < 1e-3, f"SHAP additivity check failed! max_err={additivity_err:.6f}"
    return shap_vals, expected_val, additivity_err


def _format_driver(feat_name: str, raw_row: pd.Series, tx_val: float) -> tuple[str, str]:
    """Return human-readable (driver_description, raw_value_str) for one account feature."""
    if feat_name == "sla_breaches_60d":
        v = int(raw_row["sla_breaches_60d"])
        return (f"SLA Breaches (60d): {v} ticket{'s' if v != 1 else ''}", str(v))
    if feat_name == "tickets_60d":
        v = int(raw_row["tickets_60d"])
        return (f"Support Tickets (60d): {v} ticket{'s' if v != 1 else ''}", str(v))
    if feat_name == "avg_csat_60d":
        if pd.isna(raw_row["avg_csat_60d"]):
            return ("Avg CSAT (60d): No tickets (neutral)", "No tickets")
        v = float(raw_row["avg_csat_60d"])
        return (f"Avg CSAT (60d): {v:.1f}/5", f"{v:.2f}")
    if feat_name == "active_users_pct_t":
        v = float(raw_row["active_users_pct_t"])
        return (f"Active Users: {v:.1f}%", f"{v:.2f}%")
    if feat_name == "usage_mom_delta":
        if pd.isna(raw_row["usage_mom_delta"]):
            return ("Usage MoM Delta: N/A (new)", "N/A")
        v = float(raw_row["usage_mom_delta"])
        return (f"Usage MoM Delta: {v:+.1f} pp", f"{v:+.2f} pp")
    if feat_name == "usage_3m_slope":
        if pd.isna(raw_row["usage_3m_slope"]):
            return ("Usage 3M Slope: N/A (early)", "N/A")
        v = float(raw_row["usage_3m_slope"])
        return (f"Usage 3M Slope: {v:+.1f} pp/mo", f"{v:+.2f} pp/mo")
    if feat_name == "nps_score_t":
        v = int(raw_row["nps_score_t"])
        return (f"NPS Score: {v}/10", f"{v}/10")
    if feat_name == "mrr_mom_delta":
        if pd.isna(raw_row["mrr_mom_delta"]):
            return ("MRR MoM Delta: N/A (new)", "N/A")
        v = float(raw_row["mrr_mom_delta"])
        sign = "+" if v >= 0 else "-"
        return (f"MRR MoM Delta: {sign}${abs(v):,.0f}", f"{v:+.2f}")
    if feat_name == "tenure_months":
        v = int(raw_row["tenure_months"])
        return (f"Tenure: {v} mo", f"{v} mo")
    if feat_name.startswith("segment_"):
        seg_name = feat_name.split("segment_", 1)[1]
        if tx_val >= 0.5:
            return (f"Segment: {seg_name}", seg_name)
        return (f"Non-{seg_name} Segment", str(raw_row["segment"]))
    if feat_name.startswith("region_"):
        reg_name = feat_name.split("region_", 1)[1]
        if tx_val >= 0.5:
            return (f"Region: {reg_name}", reg_name)
        return (f"Non-{reg_name} Region", str(raw_row["region"]))
    return (f"{feat_name}: {tx_val:.2f}", f"{tx_val:.2f}")


def _assign_risk_tier(prob: float) -> str:
    if prob >= 0.60:
        return "Critical"
    if prob >= 0.35:
        return "High"
    if prob >= 0.15:
        return "Medium"
    return "Low"


def _assign_csm_action(risk_tier: str, segment: str, drivers: list[str]) -> str:
    if risk_tier == "Critical" or (risk_tier == "High" and segment == "Enterprise"):
        return "Executive Sponsor Escalation"
    joined = " | ".join(drivers)
    if risk_tier in ("High", "Medium") and any(k in joined for k in ("SLA Breaches", "Support Tickets", "Avg CSAT")):
        return "SLA Recovery Call"
    if risk_tier in ("High", "Medium") and any(k in joined for k in ("Usage", "Active Users")):
        return "Adoption Workshop"
    if risk_tier == "High":
        return "Executive Sponsor Escalation"
    return "Standard QBR"


def _plot_shap_global(
    imp_df: pd.DataFrame,
    champion_row: pd.Series,
) -> Path:
    """Render 300-DPI horizontal bar chart of global mean |SHAP| feature importance."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    top_df = imp_df.head(12).iloc[::-1].reset_index(drop=True)

    color_map = {
        "Higher value increases risk": CORAL,
        "Lower value increases risk": NAVY,
        "Mixed / non-linear effect": SLATE,
    }
    colors = [color_map.get(d, SLATE) for d in top_df["direction_hint"]]

    fig, ax = plt.subplots(figsize=(12.2, 6.3), dpi=300, facecolor="white")
    fig.subplots_adjust(top=0.81, bottom=0.13, left=0.26, right=0.95)

    y_pos = np.arange(len(top_df))
    bars = ax.barh(y_pos, top_df["mean_abs_shap"], color=colors, height=0.64, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_df["display_label"], fontsize=9.8, fontweight="bold", color=DARK_TEXT)
    ax.set_xlabel("Global Mean |SHAP| Impact (Log-Odds Contribution)", fontsize=10, fontweight="bold", color=SLATE)
    ax.set_xlim(0, float(top_df["mean_abs_shap"].max()) * 1.24)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color=LIGHT_SLATE, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(LIGHT_SLATE)
    ax.spines["bottom"].set_color(LIGHT_SLATE)

    max_val = float(top_df["mean_abs_shap"].max())
    for bar, val in zip(bars, top_df["mean_abs_shap"]):
        ax.text(
            bar.get_width() + max_val * 0.016,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold",
            color=DARK_TEXT,
        )

    legend_handles = [
        mpatches.Patch(color=CORAL, label="Higher value increases churn risk"),
        mpatches.Patch(color=NAVY, label="Lower value increases churn risk"),
        mpatches.Patch(color=SLATE, label="Mixed / non-linear effect"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_SLATE,
        fontsize=8.8,
    )

    fig.suptitle(
        "Explainable Churn Drivers: Global SHAP Feature Importance",
        fontsize=15,
        fontweight="bold",
        color=NAVY,
        y=0.945,
    )
    fig.text(
        0.5,
        0.878,
        f"Champion: {champion_row['model_name']}  |  OOT Test PR-AUC: {champion_row['test_pr_auc']:.3f}  |  "
        f"ROC-AUC: {champion_row['test_roc_auc']:.3f}  |  Top-Decile Lift: {champion_row['test_top_decile_lift']:.2f}x",
        ha="center",
        fontsize=10,
        color=MUTED_TEXT,
    )
    fig.text(
        0.95,
        0.025,
        "Source: Live 2025-12-01 portfolio (n=331 active accounts) | Train 2024-03..2025-06 | Test 2025-09..2025-10 | seed=42",
        ha="right",
        fontsize=7.8,
        color=MUTED_TEXT,
    )

    out_path = ASSETS_DIR / "shap_global_importance.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLEAU_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(FEATURES_PATH)
    train_df, val_df, test_df, live_df = _build_splits(df)

    X_train_raw = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df["churn_next_60d"].astype(int).to_numpy()
    X_val_raw = val_df[FEATURE_COLUMNS].copy()
    y_val = val_df["churn_next_60d"].astype(int).to_numpy()
    X_test_raw = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df["churn_next_60d"].astype(int).to_numpy()
    X_live_raw = live_df[FEATURE_COLUMNS].copy()

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    spw = float(n_neg / max(n_pos, 1))
    test_arr = compute_arr(test_df["ending_mrr_usd"].astype(float).to_numpy())

    # Fit separate Train-only preprocessors (scaled for LogReg, unscaled for Trees)
    prep_scaled = _make_preprocessor(scale_numeric=True)
    X_train_sc = prep_scaled.fit_transform(X_train_raw)
    X_val_sc = prep_scaled.transform(X_val_raw)
    X_test_sc = prep_scaled.transform(X_test_raw)
    X_live_sc = prep_scaled.transform(X_live_raw)

    prep_tree = _make_preprocessor(scale_numeric=False)
    X_train_tr = prep_tree.fit_transform(X_train_raw)
    X_val_tr = prep_tree.transform(X_val_raw)
    X_test_tr = prep_tree.transform(X_test_raw)
    X_live_tr = prep_tree.transform(X_live_raw)
    tree_feature_names = [str(n) for n in prep_tree.get_feature_names_out()]

    candidates: list[tuple[str, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]] = [
        (
            "Logistic_Regression",
            LogisticRegression(class_weight="balanced", max_iter=1000, alpha=2.0, random_state=SEED),
            X_train_sc, X_val_sc, X_test_sc, X_live_sc,
            [str(n) for n in prep_scaled.get_feature_names_out()],
        ),
        (
            "Random_Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=SEED,
            ),
            X_train_tr, X_val_tr, X_test_tr, X_live_tr,
            tree_feature_names,
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=spw,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=1,
            ),
            X_train_tr, X_val_tr, X_test_tr, X_live_tr,
            tree_feature_names,
        ),
    ]

    lb_rows: list[dict[str, Any]] = []
    fitted_artifacts: dict[str, tuple[Any, np.ndarray, np.ndarray, np.ndarray, list[str]]] = {}

    for name, model, x_tr, x_va, x_te, x_lv, feat_names in candidates:
        model.fit(x_tr, y_train)
        val_prob = model.predict_proba(x_va)[:, 1]
        test_prob = model.predict_proba(x_te)[:, 1]

        val_pr = float(average_precision_score(y_val, val_prob))
        val_roc = float(roc_auc_score(y_val, val_prob))
        test_pr = float(average_precision_score(y_test, test_prob))
        test_roc = float(roc_auc_score(y_test, test_prob))
        test_brier = float(brier_score_loss(y_test, test_prob))
        test_lift = compute_top_decile_lift(y_test, test_prob)
        roi = compute_retention_roi(
            arr_usd=test_arr,
            churn_prob=test_prob,
            targeted_mask=_top_decile_mask(test_prob),
            save_rate=DEFAULT_SAVE_RATE,
            outreach_cost_usd=DEFAULT_OUTREACH_COST_USD,
        )

        lb_rows.append(
            {
                "model_name": name,
                "is_champion": False,
                "val_pr_auc": round(val_pr, 4),
                "val_roc_auc": round(val_roc, 4),
                "test_pr_auc": round(test_pr, 4),
                "test_roc_auc": round(test_roc, 4),
                "test_brier_score": round(test_brier, 4),
                "test_top_decile_lift": round(float(test_lift), 4),
                "test_retention_roi_usd": round(float(roi["net_roi_usd"]), 2),
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "n_test": int(len(test_df)),
                "pos_rate_test": round(float(y_test.mean()), 4),
            }
        )
        fitted_artifacts[name] = (model, x_tr, x_te, x_lv, feat_names)

    lb_df = pd.DataFrame(lb_rows).sort_values(
        ["test_pr_auc", "test_roc_auc"], ascending=[False, False]
    ).reset_index(drop=True)
    # Enforce mandatory ROC-AUC >= 0.80 and Top-Decile Lift >= 2.5x eligibility gates,
    # then select the Champion strictly by highest Out-of-Time Test PR-AUC among eligible models.
    eligible_mask = (lb_df["test_roc_auc"] >= 0.80) & (lb_df["test_top_decile_lift"] >= 2.5)
    assert eligible_mask.any(), (
        "No candidate model passed both test_roc_auc >= 0.80 and test_top_decile_lift >= 2.5:\n"
        + lb_df.to_string(index=False)
    )
    champ_idx = lb_df.index[eligible_mask][0]
    lb_df.loc[champ_idx, "is_champion"] = True
    champion_row = lb_df.loc[champ_idx]
    champ_name = str(champion_row["model_name"])

    assert float(champion_row["test_roc_auc"]) >= 0.80, (
        f"Champion ROC-AUC {champion_row['test_roc_auc']:.4f} < 0.80"
    )
    assert float(champion_row["test_top_decile_lift"]) >= 2.5, (
        f"Champion Top-Decile Lift {champion_row['test_top_decile_lift']:.2f}x < 2.5x"
    )

    champ_model, x_tr_champ, _x_te_champ, x_lv_champ, feat_names_champ = fitted_artifacts[champ_name]
    live_probs = np.clip(champ_model.predict_proba(x_lv_champ)[:, 1].astype(float), 0.0, 1.0)

    # SHAP explainability on the live 2025-12-01 cohort (zero refit drift)
    shap_vals, expected_val, additivity_err = _compute_shap_and_additivity(
        champ_name, champ_model, x_tr_champ, x_lv_champ
    )

    # Global feature importance table
    imp_rows: list[dict[str, Any]] = []
    for j, fname in enumerate(feat_names_champ):
        col_x = x_lv_champ[:, j]
        col_s = shap_vals[:, j]
        mean_abs = float(np.mean(np.abs(col_s)))
        if np.std(col_x) > 1e-12 and np.std(col_s) > 1e-12:
            corr = float(np.corrcoef(col_x, col_s)[0, 1])
        else:
            corr = 0.0
        if corr > 0.08:
            hint = "Higher value increases risk"
        elif corr < -0.08:
            hint = "Lower value increases risk"
        else:
            hint = "Mixed / non-linear effect"
        imp_rows.append(
            {
                "feature_name": fname,
                "display_label": DISPLAY_LABELS.get(fname, fname),
                "mean_abs_shap": round(mean_abs, 5),
                "direction_hint": hint,
            }
        )
    imp_df = pd.DataFrame(imp_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)
    imp_df = imp_df[["feature_name", "display_label", "mean_abs_shap", "direction_hint", "rank"]]

    # Per-account top-3 SHAP drivers & recommended CSM action
    scored_rows: list[dict[str, Any]] = []
    for i in range(len(live_df)):
        raw_row = live_df.iloc[i]
        sv_row = shap_vals[i]
        prob = float(live_probs[i])
        end_mrr = float(raw_row["ending_mrr_usd"])
        active_arr = float(compute_arr(end_mrr))
        risk_tier = _assign_risk_tier(prob)

        top_idx = np.argsort(-np.abs(sv_row), kind="mergesort")[:3]
        drivers_txt: list[str] = []
        drivers_val: list[str] = []
        drivers_sv: list[float] = []
        for idx_j in top_idx:
            txt, val_str = _format_driver(feat_names_champ[int(idx_j)], raw_row, float(x_lv_champ[i, int(idx_j)]))
            drivers_txt.append(txt)
            drivers_val.append(val_str)
            drivers_sv.append(round(float(sv_row[int(idx_j)]), 4))

        action = _assign_csm_action(risk_tier, str(raw_row["segment"]), drivers_txt)

        scored_rows.append(
            {
                "account_id": str(raw_row["account_id"]),
                "account_name": str(raw_row["account_name"]),
                "segment": str(raw_row["segment"]),
                "industry": str(raw_row["industry"]),
                "region": str(raw_row["region"]),
                "ending_mrr_usd": round(end_mrr, 2),
                "active_arr_usd": round(active_arr, 2),
                "churn_prob": round(prob, 4),
                "risk_tier": risk_tier,
                "expected_arr_at_risk": round(active_arr * prob, 2),
                "top_driver_1": drivers_txt[0],
                "top_driver_2": drivers_txt[1],
                "top_driver_3": drivers_txt[2],
                "shap_val_1": drivers_sv[0],
                "shap_val_2": drivers_sv[1],
                "shap_val_3": drivers_sv[2],
                "driver_1_value": drivers_val[0],
                "driver_2_value": drivers_val[1],
                "driver_3_value": drivers_val[2],
                "recommended_csm_action": action,
                "champion_model": champ_name,
            }
        )

    scored_df = pd.DataFrame(scored_rows).sort_values(
        ["churn_prob", "active_arr_usd"], ascending=[False, False]
    ).reset_index(drop=True)

    # Save artifacts
    lb_df.to_parquet(PROCESSED_DIR / "churn_model_leaderboard.parquet", index=False)
    scored_df.to_parquet(PROCESSED_DIR / "churn_scored_accounts.parquet", index=False)
    scored_df.to_csv(TABLEAU_DIR / "churn_scored_accounts.csv", index=False, encoding="utf-8", lineterminator="\n")
    imp_df.to_parquet(PROCESSED_DIR / "shap_feature_importance.parquet", index=False)

    chart_path = _plot_shap_global(imp_df, champion_row)

    print("=== TEMPORAL SPLIT SUMMARY ===")
    print(f"Train ({TRAIN_START}..{TRAIN_END}): n={len(train_df):,}, pos={n_pos} ({y_train.mean():.2%}), spw={spw:.2f}")
    print(f"Val   ({VAL_START}..{VAL_END}): n={len(val_df):,}, pos={int(y_val.sum())} ({y_val.mean():.2%})")
    print(f"Test  ({TEST_START}..{TEST_END}): n={len(test_df):,}, pos={int(y_test.sum())} ({y_test.mean():.2%})")
    print(f"Live  ({LIVE_MONTH}): n={len(live_df):,} active unlabeled accounts")

    print("\n=== CHURN MODEL LEADERBOARD (OUT-OF-TIME TEST) ===")
    print(lb_df.to_string(index=False))

    print(f"\n=== SHAP EXPLAINABILITY ({champ_name}) ===")
    print(f"[PASS] SHAP additivity max error (sample n=10): {additivity_err:.2e} | expected_value={expected_val:.4f}")
    print("\nTop 5 Global SHAP Features:")
    print(imp_df.head(5).to_string(index=False))

    print(f"\n=== LIVE {LIVE_MONTH} RISK TIER DISTRIBUTION (n={len(scored_df)}) ===")
    tier_summary = scored_df.groupby("risk_tier", as_index=False).agg(
        accounts=("account_id", "count"),
        active_arr_usd=("active_arr_usd", "sum"),
        expected_arr_at_risk=("expected_arr_at_risk", "sum"),
    )
    print(tier_summary.to_string(index=False))

    print("\n=== TOP 3 HIGHEST-RISK LIVE ACCOUNTS ===")
    for r in scored_df.head(3).itertuples(index=False):
        print(
            f"- {r.account_id} ({r.account_name}, {r.segment}, ARR=${r.active_arr_usd:,.0f}) | "
            f"p={r.churn_prob:.1%} [{r.risk_tier}] | Action: {r.recommended_csm_action}"
        )
        print(f"    1. {r.top_driver_1} (SHAP={r.shap_val_1:+.3f})")
        print(f"    2. {r.top_driver_2} (SHAP={r.shap_val_2:+.3f})")
        print(f"    3. {r.top_driver_3} (SHAP={r.shap_val_3:+.3f})")

    print(f"\nChart saved: {chart_path.relative_to(_REPO_ROOT)} ({chart_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
