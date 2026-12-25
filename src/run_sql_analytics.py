"""Execute DuckDB Analytical SQL Layer, Export Parquets & Tableau CSVs, Build 300-DPI Charts.

Loads `data/raw/*.csv` into DuckDB with explicit types and `nullstr=''` (preserving
literal `"None"` in `fact_crm_deals.loss_reason`), executes `sql/revops_views.sql`,
writes 5 processed Parquets, exports 7 clean Tableau Public CSVs, verifies SQL-to-Python
metric parity against `src/metrics.py`, and generates 2 300-DPI Matplotlib PNG charts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import duckdb
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.metrics import (  # noqa: E402
    CENSORED_MONTHS,
    compute_stage_conversion,
    compute_ttm_retention,
    compute_win_rate,
    validate_monotonic_funnel,
)

RAW_DIR = _REPO_ROOT / "data" / "raw"
PROCESSED_DIR = _REPO_ROOT / "data" / "processed"
TABLEAU_DIR = _REPO_ROOT / "tableau" / "data"
ASSETS_DIR = _REPO_ROOT / "docs" / "assets"
SQL_FILE = _REPO_ROOT / "sql" / "revops_views.sql"

VIEW_NAMES: tuple[str, ...] = (
    "vw_bitrix_funnel_conversion",
    "vw_cohort_retention_matrix",
    "vw_rfm_segmentation",
    "vw_ae_rep_scorecard",
    "vw_account_churn_features",
)

# Executive color palette
NAVY = "#1B4965"
BLUE = "#3D7EA6"
TEAL = "#2A9D8F"
SLATE = "#475569"
LIGHT_SLATE = "#CBD5E1"
BG_LIGHT = "#F8FAFC"
CORAL = "#D1495B"
DARK_TEXT = "#0F172A"
MUTED_TEXT = "#64748B"


def _load_raw_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Load raw CSVs with explicit schemas and `nullstr=''` so literal 'None' stays intact."""
    p_acct = (RAW_DIR / "dim_account.csv").as_posix()
    p_deals = (RAW_DIR / "fact_crm_deals.csv").as_posix()
    p_mrr = (RAW_DIR / "fact_monthly_mrr.csv").as_posix()
    p_tkt = (RAW_DIR / "fact_support_tickets.csv").as_posix()

    con.execute(
        f"""
        CREATE TABLE dim_account AS
        SELECT * FROM read_csv('{p_acct}', header=true, nullstr='', columns={{
            'account_id': 'VARCHAR',
            'account_name': 'VARCHAR',
            'segment': 'VARCHAR',
            'industry': 'VARCHAR',
            'region': 'VARCHAR',
            'signup_month': 'DATE',
            'initial_mrr_usd': 'DOUBLE',
            'owner_rep_id': 'VARCHAR',
            'owner_rep_name': 'VARCHAR',
            'contract_term_months': 'INTEGER'
        }});

        CREATE TABLE fact_crm_deals AS
        SELECT * FROM read_csv('{p_deals}', header=true, nullstr='', columns={{
            'deal_id': 'VARCHAR',
            'account_id': 'VARCHAR',
            'owner_rep_id': 'VARCHAR',
            'owner_rep_name': 'VARCHAR',
            'segment': 'VARCHAR',
            'lead_source': 'VARCHAR',
            'created_date': 'DATE',
            'deal_value_arr_usd': 'DOUBLE',
            'reached_lead': 'INTEGER',
            'reached_mql': 'INTEGER',
            'reached_sql': 'INTEGER',
            'reached_proposal': 'INTEGER',
            'reached_negotiation': 'INTEGER',
            'closed_won': 'INTEGER',
            'closed_lost': 'INTEGER',
            'current_stage': 'VARCHAR',
            'days_in_lead': 'INTEGER',
            'days_in_mql': 'INTEGER',
            'days_in_sql': 'INTEGER',
            'days_in_proposal': 'INTEGER',
            'days_in_negotiation': 'INTEGER',
            'total_cycle_days': 'INTEGER',
            'loss_reason': 'VARCHAR'
        }});

        CREATE TABLE fact_monthly_mrr AS
        SELECT * FROM read_csv('{p_mrr}', header=true, nullstr='', columns={{
            'billing_month': 'DATE',
            'account_id': 'VARCHAR',
            'segment': 'VARCHAR',
            'starting_mrr_usd': 'DOUBLE',
            'expansion_mrr_usd': 'DOUBLE',
            'contraction_mrr_usd': 'DOUBLE',
            'churned_mrr_usd': 'DOUBLE',
            'ending_mrr_usd': 'DOUBLE',
            'is_churned_this_month': 'INTEGER',
            'churn_next_60d': 'INTEGER',
            'seats_licensed': 'INTEGER',
            'active_users_pct': 'DOUBLE',
            'feature_adoption_score': 'DOUBLE',
            'nps_score': 'INTEGER',
            'login_frequency_weekly': 'DOUBLE'
        }});

        CREATE TABLE fact_support_tickets AS
        SELECT * FROM read_csv('{p_tkt}', header=true, nullstr='', columns={{
            'ticket_id': 'VARCHAR',
            'account_id': 'VARCHAR',
            'created_month': 'DATE',
            'priority': 'VARCHAR',
            'resolution_hours': 'DOUBLE',
            'sla_target_hours': 'DOUBLE',
            'sla_breached': 'BOOLEAN',
            'csat_score': 'INTEGER'
        }});
        """
    )


def _export_views_and_tableau(
    con: duckdb.DuckDBPyConnection,
) -> dict[str, pd.DataFrame]:
    """Export all 5 DuckDB views to Parquet + Tableau CSVs plus 2 extra Tableau CSVs."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLEAU_DIR.mkdir(parents=True, exist_ok=True)

    csv_kw = {"index": False, "encoding": "utf-8", "lineterminator": "\n"}
    frames: dict[str, pd.DataFrame] = {}

    for view_name in VIEW_NAMES:
        df = con.execute(f"SELECT * FROM {view_name}").df()
        # Normalize date columns to ISO YYYY-MM-DD strings for clean cross-tool portability
        for col in ("billing_month", "cohort_month"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d")
        if "churn_next_60d" in df.columns:
            df["churn_next_60d"] = df["churn_next_60d"].astype("Int64")

        df.to_parquet(PROCESSED_DIR / f"{view_name}.parquet", index=False)
        df.to_csv(TABLEAU_DIR / f"{view_name}.csv", **csv_kw)
        frames[view_name] = df

    # Extra Tableau CSV 1: Monthly x Segment MRR bridge rollup
    mrr_summary = con.execute(
        """
        SELECT
            billing_month,
            segment,
            COUNT(*) AS account_rows,
            COUNT(*) FILTER (WHERE is_churned_this_month = 0) AS active_accounts,
            COUNT(*) FILTER (WHERE is_churned_this_month = 1) AS churned_accounts,
            ROUND(SUM(starting_mrr_usd), 2) AS starting_mrr_usd,
            ROUND(SUM(expansion_mrr_usd), 2) AS expansion_mrr_usd,
            ROUND(SUM(contraction_mrr_usd), 2) AS contraction_mrr_usd,
            ROUND(SUM(churned_mrr_usd), 2) AS churned_mrr_usd,
            ROUND(SUM(ending_mrr_usd), 2) AS ending_mrr_usd,
            ROUND(SUM(ending_mrr_usd) * 12.0, 2) AS ending_arr_usd,
            ROUND(
                (SUM(starting_mrr_usd) + SUM(expansion_mrr_usd)
                 - SUM(contraction_mrr_usd) - SUM(churned_mrr_usd)) * 100.0
                / NULLIF(SUM(starting_mrr_usd), 0), 4
            ) AS monthly_nrr_pct,
            ROUND(
                LEAST(
                    (SUM(starting_mrr_usd) - SUM(contraction_mrr_usd) - SUM(churned_mrr_usd)) * 100.0
                    / NULLIF(SUM(starting_mrr_usd), 0),
                    100.0
                ), 4
            ) AS monthly_grr_pct
        FROM fact_monthly_mrr
        GROUP BY billing_month, segment
        ORDER BY billing_month, segment
        """
    ).df()
    mrr_summary["billing_month"] = pd.to_datetime(mrr_summary["billing_month"]).dt.strftime("%Y-%m-%d")
    mrr_summary.to_csv(TABLEAU_DIR / "fact_monthly_mrr_summary.csv", **csv_kw)

    # Extra Tableau CSV 2: Clean deal table preserving literal "None"
    deals_df = con.execute("SELECT * FROM fact_crm_deals ORDER BY created_date, deal_id").df()
    deals_df["created_date"] = pd.to_datetime(deals_df["created_date"]).dt.strftime("%Y-%m-%d")
    for col in ("days_in_mql", "days_in_sql", "days_in_proposal", "days_in_negotiation"):
        deals_df[col] = deals_df[col].astype("Int64")
    deals_df.to_csv(TABLEAU_DIR / "fact_crm_deals.csv", **csv_kw)

    return frames


def _run_sql_python_parity(
    con: duckdb.DuckDBPyConnection,
    frames: dict[str, pd.DataFrame],
) -> None:
    """Verify exact parity between DuckDB SQL views and `src/metrics.py` formulas."""
    # Verify literal "None" preserved in DuckDB
    none_cnt = int(con.execute("SELECT COUNT(*) FROM fact_crm_deals WHERE loss_reason = 'None'").fetchone()[0])
    null_loss_cnt = int(con.execute("SELECT COUNT(*) FROM fact_crm_deals WHERE loss_reason IS NULL").fetchone()[0])
    assert none_cnt > 0 and null_loss_cnt == 0, f"loss_reason coercion bug: None={none_cnt}, NULL={null_loss_cnt}"

    # Verify zero FOLLOWING frames in executable SQL (ignore comments)
    sql_lines = [ln.split("--", 1)[0] for ln in SQL_FILE.read_text(encoding="utf-8").splitlines()]
    sql_code = "\n".join(sql_lines)
    assert "FOLLOWING" not in sql_code.upper(), "Forbidden FOLLOWING window frame detected in SQL!"

    # 1. Funnel parity ('All')
    read_kw = {"keep_default_na": False, "na_values": [""], "encoding": "utf-8"}
    raw_deals = pd.read_csv(RAW_DIR / "fact_crm_deals.csv", **read_kw)
    raw_mrr = pd.read_csv(RAW_DIR / "fact_monthly_mrr.csv", **read_kw)

    funnel_all = frames["vw_bitrix_funnel_conversion"].query("segment == 'All'").sort_values("stage_order")
    counts = funnel_all["deals_reached"].tolist()
    assert validate_monotonic_funnel(counts), f"Non-monotonic funnel: {counts}"

    py_cols = ["reached_lead", "reached_mql", "reached_sql", "reached_proposal", "reached_negotiation", "closed_won"]
    py_counts = [int(raw_deals[c].sum()) for c in py_cols]
    assert counts == py_counts, f"Funnel count mismatch: SQL={counts} vs Py={py_counts}"
    for i in range(1, len(py_counts)):
        sql_pct = float(funnel_all.iloc[i]["stage_conversion_pct"])
        py_pct = compute_stage_conversion(py_counts[i], py_counts[i - 1]) * 100.0
        assert abs(sql_pct - py_pct) <= 1e-3, f"Funnel conv mismatch stage {i+1}: {sql_pct} vs {py_pct}"

    # 2. AE win-rate parity
    ae_sql = frames["vw_ae_rep_scorecard"]
    assert len(ae_sql) == 12, f"Expected 12 AEs, got {len(ae_sql)}"
    rep_py = raw_deals.groupby("owner_rep_id", as_index=False)[["closed_won", "closed_lost"]].sum()
    rep_merged = ae_sql.merge(rep_py, on="owner_rep_id", suffixes=("_sql", "_py"))
    for r in rep_merged.itertuples(index=False):
        py_wr = compute_win_rate(r.closed_won_py, r.closed_lost_py) * 100.0
        assert abs(float(r.win_rate_pct) - py_wr) <= 1e-3, f"AE WR mismatch {r.owner_rep_id}: {r.win_rate_pct} vs {py_wr}"

    # 3. Cohort retention GRR cap & 2024-01 M12 parity vs compute_ttm_retention
    coh = frames["vw_cohort_retention_matrix"]
    assert (coh["grr_pct"] <= 100.0001).all(), f"GRR > 100% found: max={coh['grr_pct'].max()}"
    m12_sql = coh.query("cohort_month == '2024-01-01' and month_offset == 12").iloc[0]
    mrr_jan24 = raw_mrr.merge(
        pd.read_csv(RAW_DIR / "dim_account.csv", **read_kw)[["account_id", "signup_month"]],
        on="account_id",
    )
    mrr_jan24_cohort = mrr_jan24.query("signup_month == '2024-01-01'")
    ttm_py = compute_ttm_retention(mrr_jan24_cohort, end_month="2025-01-01")
    assert abs(float(m12_sql["nrr_pct"]) - ttm_py["nrr"] * 100.0) <= 1e-2, (
        f"M12 NRR mismatch: SQL={m12_sql['nrr_pct']} vs Py={ttm_py['nrr']*100.0}"
    )
    assert abs(float(m12_sql["grr_pct"]) - ttm_py["grr"] * 100.0) <= 1e-2, (
        f"M12 GRR mismatch: SQL={m12_sql['grr_pct']} vs Py={ttm_py['grr']*100.0}"
    )

    # 4. RFM completeness
    rfm = frames["vw_rfm_segmentation"]
    expected_rfm = {
        "Champions",
        "Loyal",
        "Potential Loyalists",
        "Need Attention",
        "At-Risk High-Value",
        "Dormant / Low-Value",
    }
    assert set(rfm["rfm_segment"].unique()) == expected_rfm, (
        f"RFM segments mismatch: {sorted(rfm['rfm_segment'].unique())}"
    )

    # 5. Churn features zero right-censoring & exact 11 modeling features
    cf = frames["vw_account_churn_features"]
    censored_rows = cf[cf["billing_month"].isin(CENSORED_MONTHS)]
    assert censored_rows["churn_next_60d"].isna().all(), "Right-censored target leaked!"
    expected_feats = {
        "active_users_pct_t", "usage_mom_delta", "usage_3m_slope",
        "sla_breaches_60d", "tickets_60d", "avg_csat_60d",
        "nps_score_t", "mrr_mom_delta", "tenure_months", "segment", "region",
    }
    assert expected_feats.issubset(set(cf.columns)), f"Missing churn features: {expected_feats - set(cf.columns)}"

    print("\n=== SQL <-> PYTHON PARITY AUDIT ===")
    print(f"[PASS] literal 'None' in DuckDB loss_reason: {none_cnt} rows (NULL count: {null_loss_cnt})")
    print("[PASS] Zero FOLLOWING window frames in sql/revops_views.sql")
    print(f"[PASS] Funnel ('All') monotonic & exact parity: {py_counts}")
    print(f"[PASS] AE Scorecard (12 reps) win-rate parity within 1e-3 pp")
    print(
        f"[PASS] Cohort 2024-01 M12 parity: NRR SQL={m12_sql['nrr_pct']:.2f}% vs Py={ttm_py['nrr']*100:.2f}% | "
        f"GRR SQL={m12_sql['grr_pct']:.2f}% vs Py={ttm_py['grr']*100:.2f}% (max GRR={coh['grr_pct'].max():.2f}%)"
    )
    print(f"[PASS] RFM Active Accounts={len(rfm)} | 6/6 segments populated: {rfm['rfm_segment'].value_counts().to_dict()}")
    print(f"[PASS] Churn features rows={len(cf):,} | 11/11 features | 2025-11 & 2025-12 targets strictly NULL")


def _plot_funnel_bottleneck(funnel_df: pd.DataFrame) -> Path:
    """Render 300-DPI 2-panel Bitrix24 funnel & dwell bottleneck executive chart."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df = funnel_df.query("segment == 'All'").sort_values("stage_order").reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=300, facecolor="white")
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.11, right=0.96, wspace=0.34)

    # Panel 1: Horizontal 6-stage funnel bars
    stages = df["stage_name"].tolist()[::-1]
    counts = df["deals_reached"].tolist()[::-1]
    convs = df["stage_conversion_pct"].tolist()[::-1]
    y_pos = np.arange(len(stages))
    colors_left = [
        CORAL if s == "Negotiation" else (TEAL if s == "Closed Won" else NAVY)
        for s in stages
    ]

    bars = ax1.barh(y_pos, counts, color=colors_left, height=0.62, edgecolor="none", zorder=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stages, fontsize=10.5, fontweight="bold", color=DARK_TEXT)
    ax1.set_xlabel("Deals Reached", fontsize=10, color=SLATE, fontweight="bold")
    ax1.set_title("6-Stage Pipeline Volume & Step Conversion", fontsize=12, fontweight="bold", color=DARK_TEXT, pad=12)
    ax1.set_xlim(0, max(counts) * 1.38)
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color=LIGHT_SLATE, zorder=0)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    ax1.spines["left"].set_color(LIGHT_SLATE)
    ax1.spines["bottom"].set_color(LIGHT_SLATE)

    for bar, cnt, conv, stage in zip(bars, counts, convs, stages):
        label = f"{cnt:,} deals" if stage == "Lead" else f"{cnt:,} ({conv:.1f}% step)"
        txt_color = CORAL if stage == "Negotiation" else DARK_TEXT
        weight = "bold" if stage in ("Negotiation", "Closed Won", "Lead") else "normal"
        ax1.text(
            bar.get_width() + max(counts) * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            label,
            va="center",
            ha="left",
            fontsize=9.2,
            color=txt_color,
            fontweight=weight,
        )

    # Panel 2: Median Dwell Days (5 active stages, Proposal highlighted)
    dwell_df = df[df["median_dwell_days"].notna()].copy()
    d_stages = dwell_df["stage_name"].tolist()
    d_med = dwell_df["median_dwell_days"].tolist()
    d_avg = dwell_df["avg_dwell_days"].tolist()
    x_pos = np.arange(len(d_stages))
    colors_right = [CORAL if s == "Proposal" else BLUE for s in d_stages]

    dbars = ax2.bar(x_pos, d_med, color=colors_right, width=0.58, zorder=3, label="Median Dwell Days")
    ax2.scatter(x_pos, d_avg, color=DARK_TEXT, s=42, zorder=4, marker="D", label="Mean Dwell Days")
    ax2.axhline(18.0, color=CORAL, linestyle="--", linewidth=1.4, zorder=2, label="18d Bottleneck SLA")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(d_stages, fontsize=10, fontweight="bold", color=DARK_TEXT)
    ax2.set_ylabel("Stage Dwell (Days)", fontsize=10, color=SLATE, fontweight="bold")
    ax2.set_title("Stage Dwell Time (Proposal Approval Bottleneck)", fontsize=12, fontweight="bold", color=DARK_TEXT, pad=12)
    ax2.set_ylim(0, max(max(d_med), max(d_avg)) * 1.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color=LIGHT_SLATE, zorder=0)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["left"].set_color(LIGHT_SLATE)
    ax2.spines["bottom"].set_color(LIGHT_SLATE)

    for bar, med_val, avg_val, stage in zip(dbars, d_med, d_avg, d_stages):
        label_y = max(med_val, avg_val) + max(d_avg) * 0.045
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            label_y,
            f"{med_val:.1f}d",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=CORAL if stage == "Proposal" else DARK_TEXT,
        )
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_SLATE, fontsize=8.8)

    prop_neg = float(df.loc[df["stage_name"] == "Negotiation", "stage_conversion_pct"].iloc[0])
    prop_med = float(df.loc[df["stage_name"] == "Proposal", "median_dwell_days"].iloc[0])
    fig.suptitle(
        "Bitrix24 CRM Funnel Bottleneck Analysis  |  StratosB2B Solutions",
        fontsize=15,
        fontweight="bold",
        color=NAVY,
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        f"Proposal -> Negotiation conversion drops to {prop_neg:.1f}% with {prop_med:.1f}d median Proposal dwell "
        f"(manual legal & ad-hoc discount approvals)  |  2024-01 to 2025-12",
        ha="center",
        fontsize=10,
        color=MUTED_TEXT,
    )
    fig.text(
        0.96,
        0.025,
        "Source: DuckDB vw_bitrix_funnel_conversion | Deterministic seed=42 | Anchor: 2025-12-01",
        ha="right",
        fontsize=7.8,
        color=MUTED_TEXT,
    )

    out_path = ASSETS_DIR / "funnel_bottleneck.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def _plot_cohort_heatmap(cohort_df: pd.DataFrame) -> Path:
    """Render 300-DPI M0-M12 Cohort NRR % heatmap centered cleanly at 100%."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    # Keep cohorts with at least 4 observed monthly offsets (2024-01 .. 2024-10 has rich depth)
    counts_by_cohort = cohort_df.groupby("cohort_month")["month_offset"].count()
    valid_cohorts = sorted(counts_by_cohort[counts_by_cohort >= 4].index.tolist())
    sub = cohort_df[cohort_df["cohort_month"].isin(valid_cohorts)].copy()
    pivot = sub.pivot(index="cohort_month", columns="month_offset", values="nrr_pct").sort_index()
    # Friendly row labels YYYY-MM (n=XX)
    cohort_sizes = sub.groupby("cohort_month")["cohort_accounts"].first().to_dict()
    row_labels = [f"{cm[:7]}  (n={int(cohort_sizes[cm])})" for cm in pivot.index]
    col_labels = [f"M{int(c)}" for c in pivot.columns]
    vals = pivot.to_numpy(dtype=float)

    # Diverging palette centered at 100%
    vmin, vcenter, vmax = 70.0, 100.0, 118.0
    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color="#F1F5F9")
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)

    n_rows, n_cols = vals.shape
    fig_h = max(5.2, 0.44 * n_rows + 2.1)
    fig, ax = plt.subplots(figsize=(13.2, fig_h), dpi=300, facecolor="white")
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.15, right=0.92)

    im = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=9.8, fontweight="bold", color=DARK_TEXT)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=9.5, fontweight="bold", color=DARK_TEXT)
    ax.set_xlabel("Months Since Signup (Cohort Offset)", fontsize=10, fontweight="bold", color=SLATE, labelpad=8)
    ax.set_ylabel("Signup Cohort", fontsize=10, fontweight="bold", color=SLATE, labelpad=8)

    # Subtle white cell gridlines
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Annotated cells
    for r in range(n_rows):
        for c in range(n_cols):
            v = vals[r, c]
            if np.isfinite(v):
                txt_color = "#FFFFFF" if (v < 78.0 or v > 113.0) else DARK_TEXT
                ax.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Net Revenue Retention (%)", fontsize=9.5, fontweight="bold", color=SLATE)
    cbar.ax.tick_params(labelsize=8.8, colors=SLATE)

    m12_vals = vals[:, 12] if n_cols > 12 else np.array([])
    m12_valid = m12_vals[np.isfinite(m12_vals)]
    avg_m12 = float(m12_valid.mean()) if m12_valid.size > 0 else float("nan")

    fig.suptitle(
        "Monthly Cohort Net Revenue Retention (NRR %) Heatmap  |  M0 to M12",
        fontsize=15,
        fontweight="bold",
        color=NAVY,
        y=0.94,
    )
    fig.text(
        0.5,
        0.87,
        f"Portfolio-level cohort NRR diverging around 100% baseline  |  Avg M12 Cohort NRR: {avg_m12:.1f}%  |  "
        f"Cohorts >= 4 observed months",
        ha="center",
        fontsize=10,
        color=MUTED_TEXT,
    )
    fig.text(
        0.92,
        0.028,
        "Source: DuckDB vw_cohort_retention_matrix | Deterministic seed=42 | Anchor: 2025-12-01",
        ha="right",
        fontsize=7.8,
        color=MUTED_TEXT,
    )

    out_path = ASSETS_DIR / "cohort_heatmap.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> int:
    con = duckdb.connect(database=":memory:")
    try:
        _load_raw_tables(con)
        sql_script = SQL_FILE.read_text(encoding="utf-8")
        con.execute(sql_script)

        frames = _export_views_and_tableau(con)
        print("=== DUCKDB VIEW ROW COUNTS ===")
        for name in VIEW_NAMES:
            print(f"{name:<32}: {len(frames[name]):,}")

        _run_sql_python_parity(con, frames)

        p_funnel = _plot_funnel_bottleneck(frames["vw_bitrix_funnel_conversion"])
        p_cohort = _plot_cohort_heatmap(frames["vw_cohort_retention_matrix"])
        print("\n=== 300-DPI CHARTS GENERATED ===")
        print(f"Funnel chart : {p_funnel.relative_to(_REPO_ROOT)} ({p_funnel.stat().st_size:,} bytes)")
        print(f"Cohort chart : {p_cohort.relative_to(_REPO_ROOT)} ({p_cohort.stat().st_size:,} bytes)")
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
