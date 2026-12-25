"""Single source of truth for B2B RevOps, SaaS retention, funnel, and ML metrics.

This module intentionally depends ONLY on the Python standard library, NumPy,
and pandas (zero ML, SQL, or plotting imports) so it can be safely imported by
both the lightweight Streamlit runtime (`app.py`) and the full analytics/ML
pipeline.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ANCHOR_MONTH: str = "2025-12-01"
CENSORED_MONTHS: tuple[str, str] = ("2025-11-01", "2025-12-01")
DEFAULT_SAVE_RATE: float = 0.30
DEFAULT_OUTREACH_COST_USD: float = 450.0

MRR_IDENTITY_COLUMNS: tuple[str, ...] = (
    "starting_mrr_usd",
    "expansion_mrr_usd",
    "contraction_mrr_usd",
    "churned_mrr_usd",
    "ending_mrr_usd",
)


def _safe_divide(numerator: float, denominator: float) -> float:
    """Divide scalar values, returning np.nan when denominator is zero or missing."""
    if pd.isna(numerator) or pd.isna(denominator) or float(denominator) == 0.0:
        return float(np.nan)
    return float(numerator) / float(denominator)


def compute_arr(ending_mrr_usd: float | int | np.ndarray | pd.Series) -> Any:
    """Convert Monthly Recurring Revenue (MRR) to Annualized Recurring Revenue (ARR)."""
    if isinstance(ending_mrr_usd, (pd.Series, np.ndarray)):
        return ending_mrr_usd * 12.0
    if pd.isna(ending_mrr_usd):
        return float(np.nan)
    return float(ending_mrr_usd) * 12.0


def compute_period_grr(
    starting_mrr: float,
    contraction_mrr: float,
    churned_mrr: float,
) -> float:
    """Compute single-period Gross Revenue Retention (GRR), strictly capped at <= 1.0.

    Formula: (starting_mrr - contraction_mrr - churned_mrr) / starting_mrr
    Returns np.nan if starting_mrr <= 0 or any input is missing.
    """
    if (
        pd.isna(starting_mrr)
        or pd.isna(contraction_mrr)
        or pd.isna(churned_mrr)
        or float(starting_mrr) <= 0.0
    ):
        return float(np.nan)
    ratio = (float(starting_mrr) - float(contraction_mrr) - float(churned_mrr)) / float(
        starting_mrr
    )
    return float(min(ratio, 1.0))


def compute_period_nrr(
    starting_mrr: float,
    expansion_mrr: float,
    contraction_mrr: float,
    churned_mrr: float,
) -> float:
    """Compute single-period Net Revenue Retention (NRR); may exceed 1.0 on expansion.

    Formula: (starting_mrr + expansion_mrr - contraction_mrr - churned_mrr) / starting_mrr
    Returns np.nan if starting_mrr <= 0 or any input is missing.
    """
    if (
        pd.isna(starting_mrr)
        or pd.isna(expansion_mrr)
        or pd.isna(contraction_mrr)
        or pd.isna(churned_mrr)
        or float(starting_mrr) <= 0.0
    ):
        return float(np.nan)
    return float(
        (
            float(starting_mrr)
            + float(expansion_mrr)
            - float(contraction_mrr)
            - float(churned_mrr)
        )
        / float(starting_mrr)
    )


def _summarize_ttm_cohort(cohort_df: pd.DataFrame, base_month_str: str, end_month_str: str) -> dict[str, Any]:
    """Aggregate cohort-anchored TTM retention metrics for one base-to-end cohort frame."""
    base_mrr = float(cohort_df["base_mrr"].sum()) if not cohort_df.empty else 0.0
    ending_mrr = float(cohort_df["end_mrr"].sum()) if not cohort_df.empty else 0.0
    capped_ending_mrr = float(cohort_df["capped_end_mrr"].sum()) if not cohort_df.empty else 0.0
    base_accounts = int(len(cohort_df))
    surviving_accounts = int((cohort_df["end_mrr"] > 0.0).sum()) if not cohort_df.empty else 0

    nrr = _safe_divide(ending_mrr, base_mrr) if base_mrr > 0.0 else float(np.nan)
    grr_raw = _safe_divide(capped_ending_mrr, base_mrr) if base_mrr > 0.0 else float(np.nan)
    grr = float(min(grr_raw, 1.0)) if not pd.isna(grr_raw) else float(np.nan)
    logo_retention = _safe_divide(surviving_accounts, base_accounts) if base_accounts > 0 else float(np.nan)

    return {
        "base_month": base_month_str,
        "end_month": end_month_str,
        "base_accounts": base_accounts,
        "surviving_accounts": surviving_accounts,
        "base_mrr_usd": round(base_mrr, 2),
        "ending_mrr_usd": round(ending_mrr, 2),
        "capped_ending_mrr_usd": round(capped_ending_mrr, 2),
        "nrr": nrr,
        "grr": grr,
        "logo_retention": logo_retention,
    }


def compute_ttm_retention(
    mrr_df: pd.DataFrame,
    end_month: str = ANCHOR_MONTH,
    group_col: str | None = None,
) -> dict[str, Any] | pd.DataFrame:
    """Compute cohort-anchored Trailing 12-Month (TTM) NRR, GRR, and Logo Retention.

    Anchors the base cohort to active accounts entering `base_month = end_month - 12 months`
    (with `starting_mrr_usd > 0`) and compares their `ending_mrr_usd` at `end_month`
    (treating churned/absent accounts as 0.0). GRR caps each account's ending MRR at its
    base MRR so TTM GRR is strictly <= 1.0 while NRR captures net expansion (> 1.0).

    Args:
        mrr_df: DataFrame with columns `billing_month`, `account_id`, `starting_mrr_usd`,
            `ending_mrr_usd` (and `group_col` if provided).
        end_month: Target ending billing month (ISO date string, default `2025-12-01`).
        group_col: Optional column name (e.g., `"segment"`) for grouped output.

    Returns:
        A summary dict when `group_col` is None, otherwise a DataFrame with one row per group.
    """
    end_ts = pd.Timestamp(end_month).normalize()
    base_ts = (end_ts - pd.DateOffset(months=12)).normalize()
    base_str = base_ts.strftime("%Y-%m-%d")
    end_str = end_ts.strftime("%Y-%m-%d")

    required_cols = {"billing_month", "account_id", "starting_mrr_usd", "ending_mrr_usd"}
    if group_col is not None:
        required_cols.add(group_col)
    missing = required_cols - set(mrr_df.columns)
    if missing:
        raise ValueError(f"mrr_df missing required columns: {sorted(missing)}")

    months = pd.to_datetime(mrr_df["billing_month"]).dt.normalize()
    base_cols = ["account_id", "starting_mrr_usd"] + ([group_col] if group_col else [])
    base_slice = mrr_df.loc[months == base_ts, base_cols].copy()
    base_slice["starting_mrr_usd"] = pd.to_numeric(base_slice["starting_mrr_usd"], errors="coerce").fillna(0.0)
    base_slice = base_slice.loc[base_slice["starting_mrr_usd"] > 0.0].rename(
        columns={"starting_mrr_usd": "base_mrr"}
    )

    end_slice = mrr_df.loc[months == end_ts, ["account_id", "ending_mrr_usd"]].copy()
    end_slice["ending_mrr_usd"] = pd.to_numeric(end_slice["ending_mrr_usd"], errors="coerce").fillna(0.0)
    end_slice = end_slice.rename(columns={"ending_mrr_usd": "end_mrr"})

    merged = base_slice.merge(end_slice, on="account_id", how="left")
    merged["end_mrr"] = merged["end_mrr"].fillna(0.0).clip(lower=0.0)
    merged["capped_end_mrr"] = np.minimum(merged["end_mrr"], merged["base_mrr"])

    if group_col is None:
        return _summarize_ttm_cohort(merged, base_str, end_str)

    if merged.empty:
        return pd.DataFrame(
            columns=[
                group_col,
                "base_month",
                "end_month",
                "base_accounts",
                "surviving_accounts",
                "base_mrr_usd",
                "ending_mrr_usd",
                "capped_ending_mrr_usd",
                "nrr",
                "grr",
                "logo_retention",
            ]
        )

    rows: list[dict[str, Any]] = []
    for grp_val, grp_df in merged.groupby(group_col, sort=True, dropna=False):
        rec = _summarize_ttm_cohort(grp_df, base_str, end_str)
        rec[group_col] = grp_val
        rows.append(rec)

    result_df = pd.DataFrame(rows)
    ordered_cols = [group_col] + [c for c in result_df.columns if c != group_col]
    return result_df[ordered_cols].reset_index(drop=True)


def compute_logo_churn_rate(
    churned_accounts: int | float,
    starting_active_accounts: int | float,
) -> float:
    """Compute logo churn rate, returning np.nan when starting_active_accounts is 0."""
    return _safe_divide(churned_accounts, starting_active_accounts)


def compute_stage_conversion(
    reached_next: int | float,
    reached_current: int | float,
) -> float:
    """Compute stage-to-stage funnel conversion ratio, returning np.nan if denominator is 0."""
    return _safe_divide(reached_next, reached_current)


def compute_win_rate(
    closed_won: int | float,
    closed_lost: int | float,
) -> float:
    """Compute deal win rate excluding open/in-progress deals from the denominator."""
    if pd.isna(closed_won) or pd.isna(closed_lost):
        return float(np.nan)
    return _safe_divide(float(closed_won), float(closed_won) + float(closed_lost))


def compute_top_decile_lift(
    y_true: Sequence[int | float] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Compute top-decile lift: churn rate in highest-risk 10% divided by overall rate."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"Length mismatch: y_true ({yt.shape[0]}) vs y_prob ({yp.shape[0]})")

    valid_mask = ~(np.isnan(yt) | np.isnan(yp))
    yt = yt[valid_mask]
    yp = yp[valid_mask]
    n = yt.shape[0]
    if n == 0:
        return float(np.nan)

    overall_rate = float(yt.mean())
    if overall_rate <= 0.0:
        return float(np.nan)

    top_k = max(1, math.ceil(0.10 * n))
    # Stable descending sort guarantees deterministic tie handling.
    order = np.argsort(-yp, kind="mergesort")
    top_rate = float(yt[order[:top_k]].mean())
    return float(top_rate / overall_rate)


def compute_retention_roi(
    arr_usd: Sequence[float] | np.ndarray | pd.Series,
    churn_prob: Sequence[float] | np.ndarray | pd.Series,
    targeted_mask: Sequence[bool] | np.ndarray | pd.Series,
    save_rate: float = DEFAULT_SAVE_RATE,
    outreach_cost_usd: float = DEFAULT_OUTREACH_COST_USD,
) -> dict[str, float | int]:
    """Compute expected retention campaign ROI in USD for a targeted account subset.

    Formula: SUM(targeted_arr * churn_prob * save_rate) - (n_targeted * outreach_cost_usd)
    """
    arr = np.asarray(arr_usd, dtype=float).ravel()
    prob = np.asarray(churn_prob, dtype=float).ravel()
    mask = np.asarray(targeted_mask, dtype=bool).ravel()

    if not (arr.shape[0] == prob.shape[0] == mask.shape[0]):
        raise ValueError(
            f"Length mismatch: arr_usd ({arr.shape[0]}), churn_prob ({prob.shape[0]}), "
            f"targeted_mask ({mask.shape[0]})"
        )

    n_targeted = int(mask.sum())
    targeted_arr = float(np.nansum(arr[mask])) if n_targeted > 0 else 0.0
    expected_saved_arr = (
        float(np.nansum(arr[mask] * prob[mask] * float(save_rate))) if n_targeted > 0 else 0.0
    )
    outreach_cost = float(n_targeted * float(outreach_cost_usd))
    net_roi_usd = expected_saved_arr - outreach_cost
    roi_multiple = (expected_saved_arr / outreach_cost) if outreach_cost > 0.0 else float(np.nan)

    return {
        "n_targeted": n_targeted,
        "targeted_arr": round(targeted_arr, 2),
        "expected_saved_arr": round(expected_saved_arr, 2),
        "outreach_cost": round(outreach_cost, 2),
        "net_roi_usd": round(net_roi_usd, 2),
        "roi_multiple": float(roi_multiple) if not pd.isna(roi_multiple) else float(np.nan),
    }


def validate_mrr_identity(
    df: pd.DataFrame,
    atol: float = 1e-2,
) -> tuple[bool, float]:
    """Verify exact MRR accounting identity on every row.

    Checks: ending_mrr == starting_mrr + expansion_mrr - contraction_mrr - churned_mrr
    Returns (is_valid, max_abs_error). Any NaN in the 5 required columns fails validation.
    """
    missing = set(MRR_IDENTITY_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing MRR identity columns: {sorted(missing)}")

    if df.empty:
        return True, 0.0

    sub = df.loc[:, list(MRR_IDENTITY_COLUMNS)]
    if sub.isna().any().any():
        return False, float("inf")

    expected_ending = (
        sub["starting_mrr_usd"].astype(float)
        + sub["expansion_mrr_usd"].astype(float)
        - sub["contraction_mrr_usd"].astype(float)
        - sub["churned_mrr_usd"].astype(float)
    )
    abs_err = (sub["ending_mrr_usd"].astype(float) - expected_ending).abs()
    max_err = float(abs_err.max())
    return bool(max_err <= atol), max_err


def validate_monotonic_funnel(
    stage_counts: Sequence[int | float] | Mapping[str, int | float],
) -> bool:
    """Return True iff ordered funnel stage counts are finite, non-negative, and non-increasing."""
    values = list(stage_counts.values()) if isinstance(stage_counts, Mapping) else list(stage_counts)
    if len(values) < 2:
        raise ValueError("stage_counts must contain at least 2 ordered stages")

    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        return False
    return bool(np.all(arr[:-1] >= arr[1:]))
