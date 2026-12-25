"""StratosB2B Solutions — 5-Tab Interactive RevOps, Churn & Sales Intelligence Hub.

Lightweight presentation layer consuming strictly pre-computed Parquets, raw CSVs,
BA artifacts, and the compiled 6-slide Executive Deck PDF. Contains zero ML, SQL,
matplotlib, or reportlab imports for sub-2-second Streamlit Community Cloud boot.
"""

from __future__ import annotations

import html
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.metrics import (
    ANCHOR_MONTH,
    DEFAULT_OUTREACH_COST_USD,
    DEFAULT_SAVE_RATE,
    compute_retention_roi,
    compute_stage_conversion,
    compute_ttm_retention,
    compute_win_rate,
)

REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
BA_DIR = REPO_ROOT / "ba_artifacts"
PDF_PATH = REPO_ROOT / "reports" / "revops_executive_deck.pdf"

# Executive Light Palette
NAVY = "#0F2942"
NAVY_MID = "#1B4965"
BLUE = "#3D7EA6"
TEAL = "#0D9488"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"
BG_SOFT = "#F1F5F9"

SEGMENT_ORDER = ["Enterprise", "Growth", "Starter"]
RFM_COLORS = {
    "Champions": "#0D9488",
    "Loyal": "#1B4965",
    "Potential Loyalists": "#3D7EA6",
    "Need Attention": "#D97706",
    "At-Risk High-Value": "#DC2626",
    "Dormant / Low-Value": "#64748B",
}
STAGE_PROBS = {
    "Lead": 0.05,
    "MQL": 0.15,
    "SQL": 0.30,
    "Proposal": 0.50,
    "Negotiation": 0.75,
}
RISK_COLORS = {
    "Critical": ("#FEF2F2", "#DC2626"),
    "High": ("#FFF7ED", "#D97706"),
    "Medium": ("#EFF6FF", "#2563EB"),
    "Low": ("#ECFDF5", "#0D9488"),
}

st.set_page_config(
    page_title="StratosB2B RevOps & Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
      .block-container {{
        padding-top: 3.5rem !important;
        padding-bottom: 2.0rem !important;
        max-width: 1440px;
      }}
      .hero-banner {{
        background: linear-gradient(120deg, {NAVY} 0%, {NAVY_MID} 72%, {TEAL} 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.0rem;
        box-shadow: 0 2px 10px rgba(15, 41, 66, 0.10);
      }}
      .hero-eyebrow {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #99F6E4;
        margin-bottom: 0.25rem;
      }}
      .hero-title {{
        font-size: 1.55rem;
        font-weight: 700;
        line-height: 1.25;
        margin: 0;
        color: #FFFFFF;
      }}
      .hero-subtitle {{
        font-size: 0.88rem;
        color: #E2E8F0;
        margin-top: 0.30rem;
      }}
      .kpi-card {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid var(--accent, {NAVY_MID});
        border-radius: 10px;
        padding: 0.85rem 1.0rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        height: 100%;
      }}
      .kpi-label {{
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: {MUTED};
        margin-bottom: 0.25rem;
        line-height: 1.2;
      }}
      .kpi-value {{
        font-size: 1.48rem;
        font-weight: 700;
        color: {NAVY};
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
        white-space: nowrap;
      }}
      .kpi-sub {{
        font-size: 0.76rem;
        color: {SLATE};
        margin-top: 0.28rem;
        line-height: 1.25;
      }}
      .section-note {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 3px solid {TEAL};
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        font-size: 0.82rem;
        color: {SLATE};
        margin: 0.5rem 0 0.9rem 0;
      }}
      .risk-badge {{
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
      }}
      .story-card {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid {NAVY_MID};
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.65rem;
      }}
      div[data-testid="stTabs"] button {{
        font-weight: 600;
        font-size: 0.88rem;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_kpi_row(cards: list[tuple[str, str, str, str]]) -> None:
    """Render responsive row of crisp HTML KPI cards (zero ellipsis truncation)."""
    cols = st.columns(len(cards), gap="small")
    for col, (label, value, sub, accent) in zip(cols, cards):
        col.markdown(
            f"""
            <div class="kpi-card" style="--accent: {html.escape(accent)};">
              <div class="kpi-label">{html.escape(label)}</div>
              <div class="kpi-value">{html.escape(value)}</div>
              <div class="kpi-sub">{html.escape(sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _plotly_layout(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=NAVY), x=0.0, xanchor="left") if title else None,
        height=height,
        margin=dict(l=20, r=20, t=46 if title else 24, b=26),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A", size=12),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, font_color="#0F172A", bordercolor=BORDER),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, linecolor=BORDER)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, linecolor=BORDER)
    return fig


@st.cache_data(show_spinner=False)
def load_all_data() -> dict[str, Any]:
    """Load pre-computed Parquets, raw CSVs (preserving literal 'None'), and BA text files."""
    read_kw = {"keep_default_na": False, "na_values": [""], "encoding": "utf-8"}
    accounts = pd.read_csv(RAW_DIR / "dim_account.csv", **read_kw)
    deals = pd.read_csv(RAW_DIR / "fact_crm_deals.csv", **read_kw)
    mrr = pd.read_csv(RAW_DIR / "fact_monthly_mrr.csv", **read_kw)

    funnel = pd.read_parquet(PROCESSED_DIR / "vw_bitrix_funnel_conversion.parquet")
    cohort = pd.read_parquet(PROCESSED_DIR / "vw_cohort_retention_matrix.parquet")
    rfm = pd.read_parquet(PROCESSED_DIR / "vw_rfm_segmentation.parquet")
    ae = pd.read_parquet(PROCESSED_DIR / "vw_ae_rep_scorecard.parquet")
    lb = pd.read_parquet(PROCESSED_DIR / "churn_model_leaderboard.parquet")
    scored = pd.read_parquet(PROCESSED_DIR / "churn_scored_accounts.parquet")
    shap_imp = pd.read_parquet(PROCESSED_DIR / "shap_feature_importance.parquet")
    comp = pd.read_parquet(PROCESSED_DIR / "competitive_benchmark.parquet")

    brd_md = (BA_DIR / "01_BRD_RevOps_Churn_Platform.md").read_text(encoding="utf-8")
    bpmn_md = (BA_DIR / "02_BPMN_AsIs_ToBe_Process_Maps.md").read_text(encoding="utf-8")
    backlog_md = (BA_DIR / "03_Agile_User_Stories_Backlog.md").read_text(encoding="utf-8")
    uat_plan_md = (BA_DIR / "04_UAT_Test_Plan.md").read_text(encoding="utf-8")
    uat_matrix = pd.read_csv(BA_DIR / "04_UAT_Test_Matrix.csv", **read_kw)

    pdf_bytes = PDF_PATH.read_bytes() if PDF_PATH.exists() else None

    return {
        "accounts": accounts,
        "deals": deals,
        "mrr": mrr,
        "funnel": funnel,
        "cohort": cohort,
        "rfm": rfm,
        "ae": ae,
        "lb": lb,
        "scored": scored,
        "shap_imp": shap_imp,
        "comp": comp,
        "brd_md": brd_md,
        "bpmn_md": bpmn_md,
        "backlog_md": backlog_md,
        "uat_plan_md": uat_plan_md,
        "uat_matrix": uat_matrix,
        "pdf_bytes": pdf_bytes,
    }


def _parse_user_stories(backlog_md: str) -> list[dict[str, Any]]:
    """Parse structured Agile User Stories from `03_Agile_User_Stories_Backlog.md`."""
    stories: list[dict[str, Any]] = []
    pattern = re.compile(r"### `(US-\d{2})` — ([^\n]+)\n(.*?)(?=\n### `US-|\n---\n|\Z)", flags=re.S)
    for m in pattern.finditer(backlog_md):
        sid, title, body = m.group(1), m.group(2).strip(), m.group(3).strip()
        epic_m = re.search(r"\*\*Epic:\*\*\s*`([^`]+)`", body)
        moscow_m = re.search(r"\*\*MoSCoW:\*\*\s*`([^`]+)`", body)
        pts_m = re.search(r"\*\*Story Points:\*\*\s*`(\d+)`", body)
        fr_m = re.search(r"\*\*Linked FR\(s\):\*\*\s*([^\n]+)", body)
        story_m = re.search(r"\*\*Story:\*\*\s*([^\n]+)", body)
        ac_m = re.search(r"\*\*Acceptance Criteria \(Gherkin\):\*\*\s*(.*)", body, flags=re.S)
        stories.append(
            {
                "story_id": sid,
                "title": title,
                "epic": epic_m.group(1) if epic_m else "",
                "moscow": moscow_m.group(1) if moscow_m else "",
                "points": int(pts_m.group(1)) if pts_m else 0,
                "linked_frs": fr_m.group(1).replace("`", "").strip() if fr_m else "",
                "story": story_m.group(1).strip() if story_m else "",
                "ac": ac_m.group(1).strip() if ac_m else "",
            }
        )
    return stories


def _compute_filtered_funnel(deals_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute monotonic 6-stage funnel and non-null dwell metrics for filtered deals."""
    stage_defs = [
        (1, "Lead", "reached_lead", "days_in_lead"),
        (2, "MQL", "reached_mql", "days_in_mql"),
        (3, "SQL", "reached_sql", "days_in_sql"),
        (4, "Proposal", "reached_proposal", "days_in_proposal"),
        (5, "Negotiation", "reached_negotiation", "days_in_negotiation"),
        (6, "Closed Won", "closed_won", None),
    ]
    rows: list[dict[str, Any]] = []
    prev_cnt = 0
    lead_cnt = 0
    for order, name, flag, dwell_col in stage_defs:
        sub = deals_df[deals_df[flag] == 1]
        cnt = int(len(sub))
        if order == 1:
            lead_cnt = cnt
            step_pct = 100.0 if cnt > 0 else np.nan
        else:
            step_pct = compute_stage_conversion(cnt, prev_cnt) * 100.0
        cum_pct = compute_stage_conversion(cnt, lead_cnt) * 100.0
        med_dwell = (
            float(sub[dwell_col].dropna().median())
            if dwell_col is not None and sub[dwell_col].notna().any()
            else np.nan
        )
        avg_dwell = (
            float(sub[dwell_col].dropna().mean())
            if dwell_col is not None and sub[dwell_col].notna().any()
            else np.nan
        )
        rows.append(
            {
                "stage_order": order,
                "stage_name": name,
                "deals_reached": cnt,
                "stage_conversion_pct": step_pct,
                "cumulative_conversion_pct": cum_pct,
                "median_dwell_days": med_dwell,
                "avg_dwell_days": avg_dwell,
                "total_arr_value_usd": float(sub["deal_value_arr_usd"].sum()),
            }
        )
        prev_cnt = cnt
    return pd.DataFrame(rows)


def _compute_filtered_ae(deals_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute AE Rep Scorecard matching `vw_ae_rep_scorecard` for filtered deals."""
    rows: list[dict[str, Any]] = []
    for (rep_id, rep_name), grp in deals_df.groupby(["owner_rep_id", "owner_rep_name"], sort=True):
        won = int(grp["closed_won"].sum())
        lost = int(grp["closed_lost"].sum())
        open_mask = (grp["closed_won"] == 0) & (grp["closed_lost"] == 0)
        open_df = grp[open_mask]
        won_df = grp[grp["closed_won"] == 1]
        prop_df = grp[grp["reached_proposal"] == 1]
        wp = float(
            sum(
                float(r.deal_value_arr_usd) * STAGE_PROBS.get(str(r.current_stage), 0.0)
                for r in open_df.itertuples(index=False)
            )
        )
        wr = compute_win_rate(won, lost) * 100.0
        rows.append(
            {
                "owner_rep_id": rep_id,
                "owner_rep_name": rep_name,
                "deals_worked": int(len(grp)),
                "closed_won": won,
                "closed_lost": lost,
                "open_deals": int(len(open_df)),
                "win_rate_pct": round(wr, 2) if not pd.isna(wr) else np.nan,
                "won_arr_usd": round(float(won_df["deal_value_arr_usd"].sum()), 2),
                "avg_deal_arr_usd": round(float(won_df["deal_value_arr_usd"].mean()), 2) if not won_df.empty else 0.0,
                "avg_cycle_days": round(float(won_df["total_cycle_days"].mean()), 1) if not won_df.empty else np.nan,
                "median_proposal_dwell_days": (
                    round(float(prop_df["days_in_proposal"].dropna().median()), 1)
                    if not prop_df.empty and prop_df["days_in_proposal"].notna().any()
                    else np.nan
                ),
                "weighted_pipeline_usd": round(wp, 2),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("win_rate_pct", ascending=False, na_position="last").reset_index(drop=True)


def _compute_filtered_cohort(accounts_df: pd.DataFrame, mrr_df: pd.DataFrame) -> pd.DataFrame:
    """Compute cohort M0..M12 Logo Retention % and NRR % for the filtered account scope."""
    acct_base = accounts_df[["account_id", "signup_month", "initial_mrr_usd"]].copy()
    acct_base["signup_dt"] = pd.to_datetime(acct_base["signup_month"])
    cohort_totals = acct_base.groupby("signup_month", as_index=False).agg(
        cohort_accounts=("account_id", "count"),
        cohort_initial_mrr=("initial_mrr_usd", "sum"),
    )
    m = mrr_df.merge(acct_base[["account_id", "signup_month", "signup_dt"]], on="account_id", how="inner")
    m["billing_dt"] = pd.to_datetime(m["billing_month"])
    m["month_offset"] = (
        (m["billing_dt"].dt.year - m["signup_dt"].dt.year) * 12
        + (m["billing_dt"].dt.month - m["signup_dt"].dt.month)
    )
    m = m[(m["month_offset"] >= 0) & (m["month_offset"] <= 12)].copy()
    agg = m.groupby(["signup_month", "month_offset"], as_index=False).agg(
        active_accounts=("ending_mrr_usd", lambda s: int((s > 0).sum())),
        ending_mrr=("ending_mrr_usd", "sum"),
    )
    out = agg.merge(cohort_totals, on="signup_month", how="left")
    out["nrr_pct"] = np.where(
        out["cohort_initial_mrr"] > 0,
        out["ending_mrr"] / out["cohort_initial_mrr"] * 100.0,
        np.nan,
    )
    out["logo_retention_pct"] = np.where(
        out["cohort_accounts"] > 0,
        out["active_accounts"] / out["cohort_accounts"] * 100.0,
        np.nan,
    )
    out = out.rename(columns={"signup_month": "cohort_month"})
    # Keep cohorts with at least 4 observed offsets for crisp heatmap readability
    counts = out.groupby("cohort_month")["month_offset"].count()
    keep = counts[counts >= 4].index
    return out[out["cohort_month"].isin(keep)].sort_values(["cohort_month", "month_offset"]).reset_index(drop=True)


def render_tab_funnel(deals_f: pd.DataFrame) -> None:
    if deals_f.empty:
        st.info("No CRM deals match the current sidebar filter selection.")
        return

    funnel = _compute_filtered_funnel(deals_f)
    ae_df = _compute_filtered_ae(deals_f)
    total_deals = int(len(deals_f))
    won_arr = float(funnel.loc[funnel["stage_name"] == "Closed Won", "total_arr_value_usd"].iloc[0])
    prop_neg = float(funnel.loc[funnel["stage_name"] == "Negotiation", "stage_conversion_pct"].iloc[0])
    med_prop = float(funnel.loc[funnel["stage_name"] == "Proposal", "median_dwell_days"].iloc[0])
    avg_wr = compute_win_rate(int(deals_f["closed_won"].sum()), int(deals_f["closed_lost"].sum())) * 100.0

    _render_kpi_row(
        [
            ("Total Deals", f"{total_deals:,}", "Filtered Bitrix24 pipeline", NAVY_MID),
            ("Closed Won ARR", f"${won_arr/1e6:.2f}M", f"{int(deals_f['closed_won'].sum()):,} won deals", TEAL),
            ("Prop -> Neg Conv", f"{prop_neg:.1f}%" if not pd.isna(prop_neg) else "—", "Target SLA: >= 54%", CORAL),
            ("Median Proposal Dwell", f"{med_prop:.1f}d" if not pd.isna(med_prop) else "—", "Bottleneck SLA: <= 18d", CORAL),
            ("Avg Win Rate", f"{avg_wr:.1f}%" if not pd.isna(avg_wr) else "—", "Excludes open deals", AMBER),
        ]
    )
    st.markdown(
        '<div class="section-note"><strong>Key Finding:</strong> Mid-funnel conversion drops sharply at '
        '<strong>Proposal &rarr; Negotiation</strong> due to manual legal and ad-hoc discount approvals. '
        'Automating discount guardrails (&le;10% auto-approve) and a 48h Deal Desk SLA targets &le;14d dwell.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        f_plot = funnel.iloc[::-1].copy()
        bar_colors = [
            TEAL if s == "Closed Won" else (CORAL if s == "Negotiation" else NAVY_MID)
            for s in f_plot["stage_name"]
        ]
        labels = [
            f"{int(r.deals_reached):,} deals"
            if r.stage_name == "Lead"
            else f"{int(r.deals_reached):,} ({r.stage_conversion_pct:.1f}% step)"
            for r in f_plot.itertuples(index=False)
        ]
        fig_f = go.Figure(
            go.Bar(
                x=f_plot["deals_reached"],
                y=f_plot["stage_name"],
                orientation="h",
                marker_color=bar_colors,
                text=labels,
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Deals: %{x:,}<br>%{text}<extra></extra>",
            )
        )
        max_x = max(1, int(f_plot["deals_reached"].max()))
        fig_f.update_xaxes(range=[0, max_x * 1.42], title="Deals Reached")
        fig_f.update_yaxes(title="", showgrid=False)
        st.plotly_chart(_plotly_layout(fig_f, 360, "6-Stage Bitrix24 Conversion Funnel"), width="stretch")

    with c2:
        d_plot = funnel[funnel["median_dwell_days"].notna()].copy()
        d_colors = [CORAL if s == "Proposal" else BLUE for s in d_plot["stage_name"]]
        fig_d = go.Figure()
        fig_d.add_trace(
            go.Bar(
                x=d_plot["stage_name"],
                y=d_plot["median_dwell_days"],
                marker_color=d_colors,
                name="Median Dwell (d)",
                text=[f"{v:.1f}d" for v in d_plot["median_dwell_days"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Median Dwell: %{y:.1f} days<extra></extra>",
            )
        )
        fig_d.add_hline(
            y=18.0,
            line_dash="dash",
            line_color=CORAL,
            line_width=1.8,
            annotation_text="18d Bottleneck SLA",
            annotation_position="top right",
            annotation_font_color=CORAL,
        )
        max_y = max(22.0, float(d_plot["median_dwell_days"].max()) * 1.28) if not d_plot.empty else 25.0
        fig_d.update_yaxes(range=[0, max_y], title="Median Dwell (Days)")
        fig_d.update_xaxes(title="", showgrid=False)
        st.plotly_chart(_plotly_layout(fig_d, 360, "Stage Dwell Days (Proposal Bottleneck)"), width="stretch")

    st.subheader("Account Executive (AE) Rep Scorecard")
    if ae_df.empty:
        st.info("No AE data available for the active filter.")
        return

    # Full-width scatter (no clipped title/colorbar) and full-width 12-row AE table
    ae_scatter = ae_df[ae_df["avg_cycle_days"].notna()].copy()
    if not ae_scatter.empty:
        fig_ae = px.scatter(
            ae_scatter,
            x="avg_cycle_days",
            y="win_rate_pct",
            size="won_arr_usd",
            color="median_proposal_dwell_days",
            color_continuous_scale="Tealrose",
            hover_name="owner_rep_name",
            hover_data={
                "deals_worked": True,
                "closed_won": True,
                "won_arr_usd": ":$,.0f",
                "weighted_pipeline_usd": ":$,.0f",
                "median_proposal_dwell_days": ":.1f",
            },
            size_max=34,
            labels={
                "avg_cycle_days": "Avg Won Cycle (Days)",
                "win_rate_pct": "Win Rate (%)",
                "median_proposal_dwell_days": "Proposal Dwell (d)",
            },
        )
        fig_ae.update_layout(
            coloraxis_colorbar=dict(title="Proposal Dwell (d)", thickness=14, len=0.85),
        )
        st.plotly_chart(_plotly_layout(fig_ae, 340, "AE Win Rate vs. Cycle Time (Bubble = Won ARR)"), width="stretch")
    else:
        st.info("No closed-won deals in current filter to plot cycle scatter.")

    disp_ae = ae_df[
        [
            "owner_rep_name",
            "deals_worked",
            "closed_won",
            "open_deals",
            "win_rate_pct",
            "won_arr_usd",
            "median_proposal_dwell_days",
            "weighted_pipeline_usd",
        ]
    ].copy()
    st.dataframe(
        disp_ae,
        hide_index=True,
        width="stretch",
        height=458,
        column_config={
            "owner_rep_name": st.column_config.TextColumn("AE Rep"),
            "deals_worked": st.column_config.NumberColumn("Deals", format="%d"),
            "closed_won": st.column_config.NumberColumn("Won", format="%d"),
            "open_deals": st.column_config.NumberColumn("Open", format="%d"),
            "win_rate_pct": st.column_config.NumberColumn("Win Rate", format="%.1f%%"),
            "won_arr_usd": st.column_config.NumberColumn("Won ARR", format="$%,.0f"),
            "median_proposal_dwell_days": st.column_config.NumberColumn("Prop Dwell", format="%.1f d"),
            "weighted_pipeline_usd": st.column_config.NumberColumn("Wtd Pipeline", format="$%,.0f"),
        },
    )


def render_tab_retention(
    accounts_f: pd.DataFrame,
    mrr_f: pd.DataFrame,
    rfm_f: pd.DataFrame,
) -> None:
    if rfm_f.empty or mrr_f.empty:
        st.info("No active account retention records match the current sidebar filters.")
        return

    active_accts = int(len(rfm_f))
    active_arr = float(rfm_f["active_arr_usd"].sum())
    ttm_all = compute_ttm_retention(mrr_f, end_month=ANCHOR_MONTH)
    ttm_seg = compute_ttm_retention(mrr_f, end_month=ANCHOR_MONTH, group_col="segment")
    top_n = max(1, math.ceil(0.20 * active_accts))
    top20_share = float(
        rfm_f.sort_values("active_arr_usd", ascending=False).head(top_n)["active_arr_usd"].sum()
        / active_arr * 100.0
    ) if active_arr > 0 else 0.0

    nrr_disp = f"{ttm_all['nrr']*100:.1f}%" if not pd.isna(ttm_all["nrr"]) else "—"
    grr_disp = f"{ttm_all['grr']*100:.1f}%" if not pd.isna(ttm_all["grr"]) else "—"
    _render_kpi_row(
        [
            ("Active Accounts", f"{active_accts:,}", f"Snapshot {ANCHOR_MONTH}", NAVY_MID),
            ("Active ARR", f"${active_arr/1e6:.2f}M", f"${active_arr:,.0f} annualized", TEAL),
            ("TTM NRR", nrr_disp, "Cohort-anchored 12M", TEAL),
            ("TTM GRR", grr_disp, "Strictly capped <= 100%", BLUE),
            ("Top-20% ARR Share", f"{top20_share:.1f}%", f"Top {top_n} accounts", AMBER),
        ]
    )

    # Full-width Cohort Heatmap so M0-M12 cell labels never overlap
    metric_mode = st.radio(
        "Cohort Heatmap Metric",
        options=["NRR %", "Logo Retention %"],
        horizontal=True,
        key="cohort_metric_toggle",
    )
    coh_df = _compute_filtered_cohort(accounts_f, mrr_f)
    if not coh_df.empty:
        val_col = "nrr_pct" if metric_mode == "NRR %" else "logo_retention_pct"
        piv = coh_df.pivot(index="cohort_month", columns="month_offset", values=val_col).sort_index()
        row_labels = [cm[:7] for cm in piv.index]
        col_labels = [f"M{int(c)}" for c in piv.columns]
        z = piv.to_numpy(dtype=float)
        txt = [[f"{v:.0f}%" if np.isfinite(v) else "" for v in row] for row in z]
        fig_h = go.Figure(
            go.Heatmap(
                z=z,
                x=col_labels,
                y=row_labels,
                text=txt,
                texttemplate="%{text}",
                textfont=dict(size=10.5),
                colorscale="RdYlGn",
                zmid=100.0 if metric_mode == "NRR %" else 80.0,
                zmin=65.0 if metric_mode == "NRR %" else 45.0,
                zmax=120.0 if metric_mode == "NRR %" else 100.0,
                colorbar=dict(title=metric_mode, thickness=14),
                hovertemplate="Cohort %{y} · %{x}<br>" + metric_mode + ": %{z:.1f}%<extra></extra>",
            )
        )
        fig_h.update_yaxes(autorange="reversed", showgrid=False, title="Signup Cohort")
        fig_h.update_xaxes(showgrid=False, title="Months Since Signup")
        st.plotly_chart(_plotly_layout(fig_h, 390, f"Cohort {metric_mode} Heatmap (M0–M12)"), width="stretch")
    else:
        st.info("Insufficient multi-month cohort history for current filter.")

    c_seg, c_tm = st.columns(2, gap="medium")
    with c_seg:
        if not ttm_seg.empty:
            seg_plot = ttm_seg.copy()
            seg_plot["order"] = seg_plot["segment"].map({s: i for i, s in enumerate(SEGMENT_ORDER)}).fillna(9)
            seg_plot = seg_plot.sort_values("order")
            fig_seg = go.Figure()
            fig_seg.add_trace(
                go.Bar(
                    x=seg_plot["segment"],
                    y=seg_plot["nrr"] * 100.0,
                    name="TTM NRR %",
                    marker_color=TEAL,
                    text=[f"{v*100:.1f}%" for v in seg_plot["nrr"]],
                    textposition="inside",
                    insidetextanchor="end",
                    textfont=dict(color="#FFFFFF", size=11, family="Inter, Segoe UI, sans-serif"),
                )
            )
            fig_seg.add_trace(
                go.Bar(
                    x=seg_plot["segment"],
                    y=seg_plot["grr"] * 100.0,
                    name="TTM GRR %",
                    marker_color=NAVY_MID,
                    text=[f"{v*100:.1f}%" for v in seg_plot["grr"]],
                    textposition="inside",
                    insidetextanchor="end",
                    textfont=dict(color="#FFFFFF", size=11, family="Inter, Segoe UI, sans-serif"),
                )
            )
            fig_seg.add_hline(y=100.0, line_dash="dash", line_color=MUTED, line_width=1.3, annotation_text="100%", annotation_position="top right")
            fig_seg.update_layout(barmode="group", legend=dict(orientation="h", y=1.10, x=0.0))
            fig_seg.update_yaxes(range=[0, max(138.0, float((seg_plot["nrr"] * 100).max()) * 1.15)], title="Retention (%)")
            fig_seg.update_xaxes(title="", showgrid=False)
            st.plotly_chart(_plotly_layout(fig_seg, 360, "Segment TTM NRR vs. GRR (%)"), width="stretch")
        else:
            st.info("No TTM cohort overlap in current filter.")

    with c_tm:
        rfm_agg = rfm_f.groupby("rfm_segment", as_index=False).agg(
            accounts=("account_id", "count"),
            active_arr_usd=("active_arr_usd", "sum"),
        )
        fig_tm = px.treemap(
            rfm_agg,
            path=["rfm_segment"],
            values="active_arr_usd",
            color="rfm_segment",
            color_discrete_map=RFM_COLORS,
            custom_data=["accounts"],
        )
        fig_tm.update_traces(
            texttemplate="<b>%{label}</b><br>$%{value:,.0f}<br>%{customdata[0]} accts",
            hovertemplate="<b>%{label}</b><br>ARR: $%{value:,.0f}<br>Accounts: %{customdata[0]}<extra></extra>",
        )
        fig_tm.update_layout(
            title=dict(text="RFM Segment Portfolio (NTILE(5) by Active ARR)", font=dict(size=14, color=NAVY), x=0.0),
            margin=dict(l=6, r=6, t=42, b=6),
            height=360,
        )
        st.plotly_chart(fig_tm, width="stretch")

    st.subheader("At-Risk High-Value Account Watchlist")
    at_risk = rfm_f[rfm_f["rfm_segment"] == "At-Risk High-Value"].sort_values("active_arr_usd", ascending=False)
    st.markdown(
        f"**At-Risk High-Value Pool:** `{len(at_risk)}` accounts · "
        f"`${at_risk['active_arr_usd'].sum():,.0f}` ARR"
    )
    if not at_risk.empty:
        st.dataframe(
            at_risk[
                [
                    "account_id",
                    "account_name",
                    "segment",
                    "industry",
                    "region",
                    "active_arr_usd",
                    "r_score",
                    "f_score",
                    "m_score",
                ]
            ],
            hide_index=True,
            width="stretch",
            height=320,
            column_config={
                "account_id": st.column_config.TextColumn("ID", width="small"),
                "account_name": st.column_config.TextColumn("Account", width="medium"),
                "segment": st.column_config.TextColumn("Segment", width="small"),
                "industry": st.column_config.TextColumn("Industry", width="medium"),
                "region": st.column_config.TextColumn("Region", width="small"),
                "active_arr_usd": st.column_config.NumberColumn("Active ARR", format="$%,.0f", width="small"),
                "r_score": st.column_config.NumberColumn("R", format="%d", width="small"),
                "f_score": st.column_config.NumberColumn("F", format="%d", width="small"),
                "m_score": st.column_config.NumberColumn("M", format="%d", width="small"),
            },
        )
    else:
        st.info("No `At-Risk High-Value` accounts in the current filter scope.")


def render_tab_shap(
    lb_df: pd.DataFrame,
    shap_imp: pd.DataFrame,
    scored_f: pd.DataFrame,
) -> None:
    st.subheader("Out-of-Time Model Arena & Global SHAP Importance")
    st.caption(
        "Portfolio-wide benchmark evaluated on disjoint future Test window `2025-09-01`..`2025-10-01` (`n=688`, zero right-censoring leakage). "
        "**XGBoost** is the Champion meeting `Test ROC-AUC >= 0.80` with best Brier calibration (`0.0571`)."
    )
    lb_disp = lb_df.copy()
    lb_disp["Champion"] = lb_disp["is_champion"].map({True: "★ Champion", False: "—"})
    st.dataframe(
        lb_disp[
            [
                "model_name",
                "Champion",
                "val_pr_auc",
                "val_roc_auc",
                "test_pr_auc",
                "test_roc_auc",
                "test_brier_score",
                "test_top_decile_lift",
                "test_retention_roi_usd",
            ]
        ],
        hide_index=True,
        width="stretch",
        height=158,
        column_config={
            "model_name": st.column_config.TextColumn("Model"),
            "Champion": st.column_config.TextColumn("Status"),
            "val_pr_auc": st.column_config.NumberColumn("Val PR", format="%.4f"),
            "val_roc_auc": st.column_config.NumberColumn("Val ROC", format="%.4f"),
            "test_pr_auc": st.column_config.NumberColumn("Test PR", format="%.4f"),
            "test_roc_auc": st.column_config.NumberColumn("Test ROC", format="%.4f"),
            "test_brier_score": st.column_config.NumberColumn("Brier", format="%.4f"),
            "test_top_decile_lift": st.column_config.NumberColumn("Lift", format="%.2fx"),
            "test_retention_roi_usd": st.column_config.NumberColumn("Test ROI", format="$%,.0f"),
        },
    )
    st.markdown(
        '<div class="section-note"><strong>Explainability Guarantee:</strong> '
        'SHAP TreeExplainer additivity verified on live 2025-12-01 portfolio (max error <code>1.40e-06</code>). '
        'Zero live ML imports in <code>app.py</code>.</div>',
        unsafe_allow_html=True,
    )

    top_imp = shap_imp.head(10).iloc[::-1].copy()
    d_colors = [
        CORAL if d == "Higher value increases risk" else (NAVY_MID if d == "Lower value increases risk" else "#64748B")
        for d in top_imp["direction_hint"]
    ]
    fig_s = go.Figure(
        go.Bar(
            x=top_imp["mean_abs_shap"],
            y=top_imp["display_label"],
            orientation="h",
            marker_color=d_colors,
            text=[f"{v:.3f}" for v in top_imp["mean_abs_shap"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig_s.update_xaxes(range=[0, float(top_imp["mean_abs_shap"].max()) * 1.26], title="Mean |SHAP| Impact")
    fig_s.update_yaxes(title="", showgrid=False)
    fig_s = _plotly_layout(fig_s, 330, "Top-10 Global SHAP Features")
    fig_s.update_layout(margin=dict(l=16, r=56, t=46, b=46))
    st.plotly_chart(fig_s, width="stretch")

    st.divider()
    st.subheader(f"Live Account Risk Inspector ({ANCHOR_MONTH})")
    if scored_f.empty:
        st.info("No live scored accounts match the current sidebar filters.")
        return

    sorted_sc = scored_f.sort_values(["churn_prob", "active_arr_usd"], ascending=[False, False]).reset_index(drop=True)
    options = sorted_sc["account_id"].tolist()
    label_map = {
        r.account_id: f"{r.account_id} — {r.account_name} ({r.segment} | {r.churn_prob*100:.1f}% risk | ${r.active_arr_usd:,.0f})"
        for r in sorted_sc.itertuples(index=False)
    }
    selected_id = st.selectbox(
        "Inspect Account (sorted highest to lowest 60-day churn risk)",
        options=options,
        index=0,
        format_func=lambda aid: label_map[aid],
        key="shap_account_selector",
    )
    acct = sorted_sc[sorted_sc["account_id"] == selected_id].iloc[0]
    badge_bg, badge_fg = RISK_COLORS.get(str(acct["risk_tier"]), (BG_SOFT, SLATE))

    insp_left, insp_right = st.columns([1.0, 1.25], gap="medium")
    with insp_left:
        st.markdown(
            f"""
            <div class="kpi-card" style="--accent: {badge_fg};">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                <span style="font-size:1.05rem; font-weight:700; color:{NAVY};">{html.escape(str(acct['account_name']))}</span>
                <span class="risk-badge" style="background:{badge_bg}; color:{badge_fg};">{html.escape(str(acct['risk_tier']))} Risk</span>
              </div>
              <div style="font-size:0.82rem; color:{MUTED}; margin-bottom:0.65rem;">
                {html.escape(str(acct['account_id']))} &middot; {html.escape(str(acct['segment']))} &middot;
                {html.escape(str(acct['industry']))} &middot; {html.escape(str(acct['region']))}
              </div>
              <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.55rem; font-variant-numeric:tabular-nums;">
                <div><span class="kpi-label">60-Day Churn Prob</span><div class="kpi-value">{acct['churn_prob']*100:.1f}%</div></div>
                <div><span class="kpi-label">Active ARR</span><div class="kpi-value">${acct['active_arr_usd']:,.0f}</div></div>
                <div><span class="kpi-label">Expected ARR at Risk</span><div class="kpi-sub" style="font-size:1.0rem;font-weight:700;color:{CORAL};">${acct['expected_arr_at_risk']:,.0f}</div></div>
                <div><span class="kpi-label">Recommended Playbook</span><div class="kpi-sub" style="font-size:0.88rem;font-weight:700;color:{NAVY_MID};">{html.escape(str(acct['recommended_csm_action']))}</div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with insp_right:
        drv_labels = [str(acct["top_driver_3"]), str(acct["top_driver_2"]), str(acct["top_driver_1"])]
        drv_vals = [float(acct["shap_val_3"]), float(acct["shap_val_2"]), float(acct["shap_val_1"])]
        drv_colors = [CORAL if v >= 0 else TEAL for v in drv_vals]
        fig_drv = go.Figure(
            go.Bar(
                x=drv_vals,
                y=drv_labels,
                orientation="h",
                marker_color=drv_colors,
                text=[f"{v:+.3f}" for v in drv_vals],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:+.4f}<extra></extra>",
            )
        )
        abs_max = max(0.2, max(abs(v) for v in drv_vals) * 1.52)
        fig_drv.add_vline(x=0.0, line_color=SLATE, line_width=1.2)
        fig_drv.update_xaxes(range=[-abs_max, abs_max], title="Signed SHAP (+ Risk / - Safe)")
        fig_drv.update_yaxes(title="", showgrid=False)
        fig_drv = _plotly_layout(fig_drv, 240, "Top-3 SHAP Risk Drivers")
        fig_drv.update_layout(margin=dict(l=16, r=56, t=46, b=46))
        st.plotly_chart(fig_drv, width="stretch")

    st.divider()
    st.subheader("Interactive Retention ROI Simulator")
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        save_rate_pct = st.slider(
            "Expected Save Rate (%)",
            min_value=10,
            max_value=60,
            value=int(DEFAULT_SAVE_RATE * 100),
            step=5,
            key="roi_save_rate",
        )
    with s2:
        outreach_cost = st.slider(
            "CSM Outreach Cost / Account ($)",
            min_value=100,
            max_value=1500,
            value=int(DEFAULT_OUTREACH_COST_USD),
            step=50,
            key="roi_outreach_cost",
        )
    with s3:
        risk_threshold = st.slider(
            "Target Churn Probability Threshold",
            min_value=0.15,
            max_value=0.85,
            value=0.35,
            step=0.05,
            key="roi_threshold",
        )

    targeted_mask = sorted_sc["churn_prob"].to_numpy() >= float(risk_threshold)
    roi = compute_retention_roi(
        arr_usd=sorted_sc["active_arr_usd"].to_numpy(),
        churn_prob=sorted_sc["churn_prob"].to_numpy(),
        targeted_mask=targeted_mask,
        save_rate=save_rate_pct / 100.0,
        outreach_cost_usd=float(outreach_cost),
    )
    mult_str = f"{roi['roi_multiple']:.1f}× multiple" if not pd.isna(roi["roi_multiple"]) else "No outreach spend"
    _render_kpi_row(
        [
            ("Targeted Accounts", f"{roi['n_targeted']:,}", f"Prob >= {risk_threshold:.0%} ({len(sorted_sc)} in scope)", CORAL),
            ("Targeted ARR Pool", f"${roi['targeted_arr']/1e6:.2f}M", f"${roi['targeted_arr']:,.0f} active ARR", NAVY_MID),
            ("Expected Saved ARR", f"${roi['expected_saved_arr']:,.0f}", f"At {save_rate_pct}% save rate", TEAL),
            ("Net Retention ROI", f"${roi['net_roi_usd']:,.0f}", f"{mult_str} · Cost ${roi['outreach_cost']:,.0f}", AMBER),
        ]
    )

    with st.expander(f"Preview Targeted Accounts ({roi['n_targeted']} accounts)", expanded=False):
        tgt_df = sorted_sc[targeted_mask][
            [
                "account_id",
                "account_name",
                "segment",
                "active_arr_usd",
                "churn_prob",
                "risk_tier",
                "expected_arr_at_risk",
                "top_driver_1",
                "recommended_csm_action",
            ]
        ].copy()
        if not tgt_df.empty:
            tgt_df["churn_prob_pct"] = tgt_df["churn_prob"] * 100.0
            st.dataframe(
                tgt_df.drop(columns=["churn_prob"]),
                hide_index=True,
                width="stretch",
                column_config={
                    "active_arr_usd": st.column_config.NumberColumn("Active ARR", format="$%,.0f"),
                    "churn_prob_pct": st.column_config.NumberColumn("Churn Risk", format="%.1f%%"),
                    "expected_arr_at_risk": st.column_config.NumberColumn("Exp. Risk", format="$%,.0f"),
                },
            )
        else:
            st.info("No accounts meet the selected risk threshold.")


def render_tab_competitive(comp_df: pd.DataFrame) -> None:
    st.caption(
        "Market-wide benchmark parsed deterministically offline via `BeautifulSoup4` from 4 archived HTML5 competitor snapshots "
        "(`data/competitor_snapshots/*.html`) vs. StratosB2B Solutions target benchmark."
    )
    rivals = comp_df[~comp_df["is_internal_benchmark"]]
    med_price = float(rivals["annual_price_per_seat_usd"].median())
    med_score = float(rivals["feature_score"].median())
    stratos = comp_df[comp_df["is_internal_benchmark"]].iloc[0]

    _render_kpi_row(
        [
            ("Vendors Benchmarked", f"{len(comp_df)}", "4 rivals + StratosB2B", NAVY_MID),
            ("Rival Median Price", f"${med_price:.0f}/seat", "Annual billing / month", BLUE),
            ("Rival Median Score", f"{med_score:.0f}/100", "Weighted 8-feature rubric", AMBER),
            ("StratosB2B Value Index", f"{stratos['value_index']:.0f}", f"${stratos['annual_price_per_seat_usd']:.0f}/seat · Score {int(stratos['feature_score'])}/100", TEAL),
        ]
    )

    fig_c = go.Figure()
    pos_map = {
        "Zoho CRM Plus": "middle right",
        "Pipedrive": "middle right",
        "HubSpot": "middle left",
        "Bitrix24": "bottom center",
        "StratosB2B Solutions": "top center",
    }
    for row in comp_df.itertuples(index=False):
        is_int = bool(row.is_internal_benchmark)
        fig_c.add_trace(
            go.Scatter(
                x=[row.annual_price_per_seat_usd],
                y=[row.feature_score],
                mode="markers+text",
                name=row.vendor_name,
                marker=dict(
                    size=26 if is_int else max(18, row.value_index * 0.25),
                    symbol="star" if is_int else "circle",
                    color=TEAL if is_int else (CORAL if row.vendor_name == "Bitrix24" else NAVY_MID),
                    line=dict(width=2, color="#FFFFFF"),
                ),
                text=[f"  {row.vendor_name}  "],
                textposition=pos_map.get(row.vendor_name, "top center"),
                cliponaxis=False,
                hovertemplate=(
                    f"<b>{row.vendor_name}</b> ({row.plan_name})<br>"
                    f"Annual Price: ${row.annual_price_per_seat_usd:.0f}/seat/mo<br>"
                    f"Feature Score: {row.feature_score}/100<br>"
                    f"Value Index: {row.value_index:.2f}<br>"
                    f"<i>{row.sales_battlecard_note}</i><extra></extra>"
                ),
            )
        )
    fig_c.add_vline(x=med_price, line_dash="dash", line_color=MUTED, line_width=1.2)
    fig_c.add_hline(y=med_score, line_dash="dash", line_color=MUTED, line_width=1.2)
    fig_c.update_xaxes(range=[34, 174], title="Annual Price per Seat ($ USD / Month)")
    fig_c.update_yaxes(range=[18, 115], title="Weighted RevOps Feature Score (0–100)")
    fig_c = _plotly_layout(fig_c, 390, "Price-vs-Feature Value Positioning Matrix")
    fig_c.update_layout(showlegend=False, margin=dict(l=46, r=36, t=46, b=44))
    st.plotly_chart(fig_c, width="stretch")

    st.subheader("5-Vendor Pricing & Value Benchmark")
    disp_c = comp_df[
        [
            "vendor_name",
            "plan_name",
            "annual_price_per_seat_usd",
            "monthly_price_per_seat_usd",
            "min_seats",
            "feature_score",
            "value_index",
            "source_mode",
        ]
    ].copy()
    st.dataframe(
        disp_c,
        hide_index=True,
        width="stretch",
        height=218,
        column_config={
            "vendor_name": st.column_config.TextColumn("Vendor", width="medium"),
            "plan_name": st.column_config.TextColumn("Plan", width="medium"),
            "annual_price_per_seat_usd": st.column_config.NumberColumn("Annual/Seat", format="$%.0f", width="small"),
            "monthly_price_per_seat_usd": st.column_config.NumberColumn("Monthly/Seat", format="$%.0f", width="small"),
            "min_seats": st.column_config.NumberColumn("Min Seats", format="%d", width="small"),
            "feature_score": st.column_config.NumberColumn("Score", format="%d/100", width="small"),
            "value_index": st.column_config.NumberColumn("Val Idx", format="%.1f", width="small"),
            "source_mode": st.column_config.TextColumn("Source", width="small"),
        },
    )

    st.subheader("Feature Capability Checkmark Matrix")
    feat_map = {
        "has_workflow_automation": "Workflow",
        "has_cpq_approvals": "CPQ",
        "has_ai_churn_scoring": "AI Churn",
        "has_shap_explainability": "SHAP",
        "has_sla_helpdesk": "SLA Desk",
        "has_cohort_bi": "Cohort BI",
        "has_api_webhooks": "API",
        "has_custom_roles": "RBAC",
    }
    fm = comp_df[["vendor_name"] + list(feat_map.keys())].copy()
    for col in feat_map:
        fm[col] = fm[col].map({True: "✓", False: "—"})
    fm = fm.rename(columns={"vendor_name": "Vendor", **feat_map})
    st.dataframe(
        fm,
        hide_index=True,
        width="stretch",
        height=218,
        column_config={"Vendor": st.column_config.TextColumn("Vendor", width="medium")},
    )


def render_tab_ba(
    brd_md: str,
    bpmn_md: str,
    backlog_md: str,
    uat_plan_md: str,
    uat_matrix: pd.DataFrame,
) -> None:
    stories = _parse_user_stories(backlog_md)
    total_pts = sum(s["points"] for s in stories)
    pass_cnt = int((uat_matrix["status"] == "Pass").sum())

    _render_kpi_row(
        [
            ("Functional Reqs", "15 FRs", "FR-01 .. FR-15 (BRD v1.0)", NAVY_MID),
            ("Non-Functional Reqs", "8 NFRs", "Determinism, Security, CI", BLUE),
            ("Agile Backlog", f"{len(stories)} Stories", f"{total_pts} Story Points · 4 Epics", AMBER),
            ("UAT Test Matrix", f"{len(uat_matrix)} Cases", f"{pass_cnt}/{len(uat_matrix)} Pass · 100% FR/US traced", TEAL),
        ]
    )

    st.subheader("Interactive Agile User Stories Backlog")
    epics = sorted({s["epic"] for s in stories if s["epic"]})
    moscows = ["Must", "Should", "Could"]
    f1, f2 = st.columns(2, gap="medium")
    sel_epics = f1.multiselect("Filter by Epic", options=epics, default=epics, key="ba_epic_filter")
    sel_moscow = f2.multiselect("Filter by MoSCoW Priority", options=moscows, default=moscows, key="ba_moscow_filter")

    filtered_stories = [s for s in stories if s["epic"] in sel_epics and s["moscow"] in sel_moscow]
    if filtered_stories:
        for s in filtered_stories:
            st.markdown(
                f"""
                <div class="story-card">
                  <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.4rem;">
                    <strong style="color:{NAVY};">{html.escape(s['story_id'])} — {html.escape(s['title'])}</strong>
                    <span style="font-size:0.78rem; color:{MUTED};">
                      <strong>{html.escape(s['epic'])}</strong> &middot; {html.escape(s['moscow'])} &middot;
                      {s['points']} pts &middot; Linked: {html.escape(s['linked_frs'])}
                    </span>
                  </div>
                  <div style="font-size:0.84rem; color:{SLATE}; margin-top:0.35rem;">{html.escape(s['story'].replace('*', ''))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No User Stories match the selected Epic / MoSCoW filters.")

    st.subheader("Traceable UAT Test Matrix (20 Cases)")
    u1, u2, u3 = st.columns([1.4, 1.0, 1.0], gap="small")
    q_txt = u1.text_input("Search scenario, FR, or Story ID", placeholder="e.g., SHAP, FR-09, US-04", key="uat_search")
    cats = sorted(uat_matrix["test_category"].unique().tolist())
    sel_cats = u2.multiselect("Category", options=cats, default=cats, key="uat_cat")
    statuses = sorted(uat_matrix["status"].unique().tolist())
    sel_status = u3.multiselect("Status", options=statuses, default=statuses, key="uat_status")

    u_view = uat_matrix[uat_matrix["test_category"].isin(sel_cats) & uat_matrix["status"].isin(sel_status)].copy()
    if q_txt.strip():
        needle = q_txt.strip().lower()
        mask = u_view.astype(str).apply(lambda col: col.str.lower().str.contains(needle, na=False)).any(axis=1)
        u_view = u_view[mask]

    if not u_view.empty:
        st.dataframe(
            u_view[
                [
                    "uat_id",
                    "fr_id",
                    "story_id",
                    "epic",
                    "test_category",
                    "test_scenario",
                    "priority",
                    "status",
                    "actual_evidence",
                ]
            ],
            hide_index=True,
            width="stretch",
            height=340,
        )
    else:
        st.info("No UAT test cases match your search criteria.")

    st.subheader("Governance Document Library")
    with st.expander("01 — Business Requirements Document (BRD v1.0)", expanded=False):
        st.markdown(brd_md)
    with st.expander("02 — BPMN 2.0 As-Is vs. To-Be Process Maps", expanded=False):
        st.info("Note: Mermaid `flowchart LR` swimlane diagrams render natively on GitHub and Markdown viewers.")
        st.markdown(bpmn_md)
    with st.expander("04 — UAT Governance Plan & Sign-Off Criteria", expanded=False):
        st.markdown(uat_plan_md)


def main() -> None:
    data = load_all_data()
    accounts = data["accounts"]

    # Sidebar Controls
    with st.sidebar:
        st.markdown(f"<h3 style='color:{NAVY}; margin-bottom:0.2rem;'>Portfolio Filters</h3>", unsafe_allow_html=True)
        st.caption("Global filters dynamically slice Tabs 1–3.")

        all_segments = [s for s in SEGMENT_ORDER if s in accounts["segment"].unique()]
        all_regions = sorted(accounts["region"].unique().tolist())
        all_industries = sorted(accounts["industry"].unique().tolist())

        sel_segments = st.multiselect("Segment", options=all_segments, default=all_segments)
        sel_regions = st.multiselect("Region", options=all_regions, default=all_regions)
        sel_industries = st.multiselect("Industry", options=all_industries, default=all_industries)

        st.divider()
        st.markdown(f"<h4 style='color:{NAVY}; margin-bottom:0.35rem;'>Executive Report</h4>", unsafe_allow_html=True)
        if data["pdf_bytes"] is not None:
            st.download_button(
                label="Download Executive Deck (PDF)",
                data=data["pdf_bytes"],
                file_name="StratosB2B_RevOps_Executive_Deck.pdf",
                mime="application/pdf",
                width="stretch",
                type="primary",
            )
        else:
            st.warning("Executive deck PDF not found in `reports/`.")

        st.divider()
        st.caption(f"Data Snapshot: {ANCHOR_MONTH} | Seed: 42 | 100% Pre-Computed (<2s Boot)")

    # Apply global filters
    accounts_f = accounts[
        accounts["segment"].isin(sel_segments)
        & accounts["region"].isin(sel_regions)
        & accounts["industry"].isin(sel_industries)
    ].copy()
    valid_ids = set(accounts_f["account_id"].tolist())

    deals_f = data["deals"][data["deals"]["account_id"].isin(valid_ids)].copy()
    mrr_f = data["mrr"][data["mrr"]["account_id"].isin(valid_ids)].copy()
    rfm_f = data["rfm"][data["rfm"]["account_id"].isin(valid_ids)].copy()
    scored_f = data["scored"][data["scored"]["account_id"].isin(valid_ids)].copy()

    # Executive Header Banner
    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-eyebrow">StratosB2B Solutions &middot; Executive RevOps Analytics</div>
          <h1 class="hero-title">B2B RevOps, Churn &amp; Sales Intelligence Hub</h1>
          <div class="hero-subtitle">
            Bitrix24 Pipeline Diagnostics &middot; Cohort NRR/GRR &amp; RFM &middot;
            XGBoost/SHAP Churn Risk &amp; ROI Simulator &middot; Competitive Intel &amp; BA Governance
            &nbsp;|&nbsp; Anchor: <strong>{ANCHOR_MONTH}</strong> &nbsp;|&nbsp; Scope: <strong>{len(accounts_f)} / {len(accounts)} Accounts</strong>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Bitrix24 Funnel & AE Scorecard",
            "2. Cohort Retention (NRR/GRR) & RFM",
            "3. SHAP Churn & ROI Simulator",
            "4. Competitive Benchmark",
            "5. BA Governance Hub",
        ]
    )

    with tab1:
        render_tab_funnel(deals_f)
    with tab2:
        render_tab_retention(accounts_f, mrr_f, rfm_f)
    with tab3:
        render_tab_shap(data["lb"], data["shap_imp"], scored_f)
    with tab4:
        render_tab_competitive(data["comp"])
    with tab5:
        render_tab_ba(data["brd_md"], data["bpmn_md"], data["backlog_md"], data["uat_plan_md"], data["uat_matrix"])


if __name__ == "__main__":
    main()
