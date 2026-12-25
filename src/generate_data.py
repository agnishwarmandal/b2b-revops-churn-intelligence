"""Deterministic B2B SaaS RevOps, CRM, MRR, Usage & Support Dataset Generator.

Generates the synthetic StratosB2B Solutions dataset anchored strictly to
MAX(billing_month) = 2025-12-01 (zero date.today() / datetime.now() calls)
with byte-identical reproducibility across runs and 6 programmatically audited
RevOps business signals.

CLI:
    python src/generate_data.py --seed 42 --output-dir data/raw --audit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow running both as `python src/generate_data.py` and as a module.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.metrics import (  # noqa: E402
    ANCHOR_MONTH,
    CENSORED_MONTHS,
    compute_period_grr,
    compute_stage_conversion,
    compute_ttm_retention,
    compute_win_rate,
    validate_mrr_identity,
    validate_monotonic_funnel,
)

# 24 exact monthly billing periods: 2024-01-01 .. 2025-12-01
BILLING_MONTHS: tuple[str, ...] = tuple(
    dt.strftime("%Y-%m-%d")
    for dt in pd.date_range("2024-01-01", ANCHOR_MONTH, freq="MS")
)
MONTH_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(BILLING_MONTHS)}

SEGMENTS: tuple[str, ...] = ("Starter", "Growth", "Enterprise")
SEGMENT_PROBS: tuple[float, ...] = (0.48, 0.34, 0.18)

INDUSTRIES: tuple[str, ...] = (
    "Logistics & EXIM",
    "Manufacturing",
    "E-Commerce",
    "SaaS",
    "Wholesale",
)
REGIONS: tuple[str, ...] = ("North America", "Europe", "APAC")
LEAD_SOURCES: tuple[str, ...] = (
    "Inbound Organic",
    "Outbound SDR",
    "Partner Referral",
    "Paid Search",
    "Webinar",
)
LEAD_SOURCE_PROBS: tuple[float, ...] = (0.26, 0.28, 0.16, 0.18, 0.12)

SLA_TARGETS_HOURS: dict[str, float] = {
    "Critical": 4.0,
    "High": 12.0,
    "Medium": 24.0,
    "Low": 48.0,
}

# 12 consistent Account Executives with latent skill dispersion (top Q > bottom Q by >= 12 pp)
AE_ROSTER: tuple[tuple[str, str, float, float], ...] = (
    # (rep_id, rep_name, win_prob_delta, proposal_dwell_mult)
    ("REP-01", "Elena Rostova", +0.20, 0.85),
    ("REP-02", "Marcus Chen", +0.18, 0.88),
    ("REP-03", "Priya Nair", +0.15, 0.90),
    ("REP-04", "David Alvarez", +0.05, 0.96),
    ("REP-05", "Hannah Brooks", +0.03, 0.99),
    ("REP-06", "Liam O'Connor", +0.01, 1.00),
    ("REP-07", "Sophia Patel", -0.01, 1.02),
    ("REP-08", "Noah Takahashi", -0.03, 1.04),
    ("REP-09", "Chloe Lindqvist", -0.06, 1.07),
    ("REP-10", "Ethan Morales", -0.14, 1.14),
    ("REP-11", "Amara Okafor", -0.16, 1.16),
    ("REP-12", "Lucas Novak", -0.18, 1.20),
)
AE_LOOKUP: dict[str, tuple[str, float, float]] = {
    rep_id: (name, delta, dwell_mult) for rep_id, name, delta, dwell_mult in AE_ROSTER
}

_NAME_PREFIXES: tuple[str, ...] = (
    "Apex", "Meridian", "Vertex", "Harbor", "Kestrel", "Helios", "Cinder", "Beacon",
    "Atlas", "Solstice", "Ironclad", "Northstar", "Vanguard", "Redwood", "Strata",
    "Cobalt", "Quantum", "Pacific", "Frontier", "Summit", "Crest", "Anchor", "Boreal",
    "Catalyst", "Delta",
)
_NAME_CORES: tuple[str, ...] = (
    "Freight", "Logistics", "Supply", "Commerce", "Industries", "Systems", "Freightline",
    "Dynamics", "Port", "Cargo", "Manufacturing", "Distribution", "Cloud", "Trade",
    "Ventures", "Fulfillment", "Maritime", "Analytics", "Warehousing", "Global",
)
_NAME_SUFFIXES: tuple[str, ...] = ("Inc.", "Corp.", "LLC", "Group", "Ltd.")


def _sigmoid(x: float) -> float:
    x_clamped = float(np.clip(x, -20.0, 20.0))
    return 1.0 / (1.0 + float(np.exp(-x_clamped)))


def _build_unique_company_names(n: int, rng: np.random.Generator) -> list[str]:
    """Generate `n` unique realistic B2B company names deterministically."""
    pool = [
        f"{p} {c} {s}"
        for p in _NAME_PREFIXES
        for c in _NAME_CORES
        for s in _NAME_SUFFIXES
    ]
    chosen_idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[int(i)] for i in chosen_idx]


def generate_accounts(rng: np.random.Generator, n_accounts: int = 500) -> pd.DataFrame:
    """Create `dim_account` with 500 B2B accounts across 3 segments, 5 industries, 3 regions."""
    names = _build_unique_company_names(n_accounts, rng)
    segments = rng.choice(SEGMENTS, size=n_accounts, p=SEGMENT_PROBS)
    industries = rng.choice(INDUSTRIES, size=n_accounts, p=[0.26, 0.22, 0.20, 0.18, 0.14])
    regions = rng.choice(REGIONS, size=n_accounts, p=[0.48, 0.30, 0.22])

    # ~245 accounts start in 2024-01-01 for rich M0..M12 coverage; rest join 2024-02..2025-08
    # slightly front-loaded so active MRR rows comfortably exceed 9,000.
    signup_pool = list(BILLING_MONTHS[1:10])  # 2024-02-01 .. 2024-10-01 (9 months)
    raw_weights = np.linspace(1.60, 0.70, num=len(signup_pool))
    signup_probs = raw_weights / raw_weights.sum()

    n_jan2024 = 318
    signup_months = np.array(
        ["2024-01-01"] * n_jan2024
        + list(rng.choice(signup_pool, size=n_accounts - n_jan2024, p=signup_probs))
    )
    rng.shuffle(signup_months)

    rep_ids = np.array([r[0] for r in AE_ROSTER])
    assigned_rep_ids = rng.choice(rep_ids, size=n_accounts)

    rows: list[dict[str, Any]] = []
    for idx in range(n_accounts):
        seg = str(segments[idx])
        if seg == "Starter":
            initial_mrr = float(rng.uniform(250.0, 750.0))
            term = int(rng.choice([1, 12], p=[0.55, 0.45]))
        elif seg == "Growth":
            initial_mrr = float(rng.uniform(1200.0, 3200.0))
            term = int(rng.choice([1, 12, 24], p=[0.12, 0.68, 0.20]))
        else:
            initial_mrr = float(rng.uniform(4500.0, 12000.0))
            term = int(rng.choice([12, 24], p=[0.55, 0.45]))

        rep_id = str(assigned_rep_ids[idx])
        rep_name = AE_LOOKUP[rep_id][0]
        rows.append(
            {
                "account_id": f"ACC-{idx + 1:04d}",
                "account_name": names[idx],
                "segment": seg,
                "industry": str(industries[idx]),
                "region": str(regions[idx]),
                "signup_month": str(signup_months[idx]),
                "initial_mrr_usd": round(initial_mrr, 2),
                "owner_rep_id": rep_id,
                "owner_rep_name": rep_name,
                "contract_term_months": term,
            }
        )

    df = pd.DataFrame(rows).sort_values("account_id").reset_index(drop=True)
    return df


def generate_mrr_and_tickets(
    accounts_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate coupled monthly MRR/usage ledger and support tickets causally forward in time.

    Key causal property: observable distress at month t (SLA breaches, usage drop, NPS drop,
    contraction) drives churn hazard in t+1 / t+2 — never leaking future outcomes backward.
    """
    mrr_rows: list[dict[str, Any]] = []
    ticket_rows: list[dict[str, Any]] = []
    ticket_counter = 1

    seg_params: dict[str, dict[str, float]] = {
        "Starter": {
            "base_seats_lo": 4,
            "base_seats_hi": 16,
            "exp_prob": 0.18,
            "exp_lo": 0.05,
            "exp_hi": 0.10,
            "con_prob_healthy": 0.036,
            "con_prob_distress": 0.12,
            "shock_prob": 0.088,
            "recover_prob": 0.50,
            "base_churn_logit": -5.95,
            "distress_churn_boost": 0.48,
        },
        "Growth": {
            "base_seats_lo": 15,
            "base_seats_hi": 55,
            "exp_prob": 0.25,
            "exp_lo": 0.05,
            "exp_hi": 0.12,
            "con_prob_healthy": 0.028,
            "con_prob_distress": 0.12,
            "shock_prob": 0.078,
            "recover_prob": 0.50,
            "base_churn_logit": -6.00,
            "distress_churn_boost": 0.38,
        },
        "Enterprise": {
            "base_seats_lo": 50,
            "base_seats_hi": 220,
            "exp_prob": 0.35,
            "exp_lo": 0.06,
            "exp_hi": 0.13,
            "con_prob_healthy": 0.018,
            "con_prob_distress": 0.10,
            "shock_prob": 0.062,
            "recover_prob": 0.53,
            "base_churn_logit": -6.15,
            "distress_churn_boost": 0.30,
        },
    }

    for acct in accounts_df.itertuples(index=False):
        seg = acct.segment
        p = seg_params[seg]
        start_idx = MONTH_TO_IDX[acct.signup_month]

        seats = int(rng.integers(int(p["base_seats_lo"]), int(p["base_seats_hi"]) + 1))
        prev_ending_mrr = float(acct.initial_mrr_usd)
        in_distress = bool(rng.random() < (p["shock_prob"] * 0.55))
        distress_severity = float(rng.uniform(0.65, 1.0)) if in_distress else 0.0

        base_active_pct = float(rng.uniform(66.0, 91.0))
        base_adoption = float(rng.uniform(60.0, 90.0))
        base_login = float(rng.uniform(3.4, 5.2))
        prev_active_pct = base_active_pct
        prev_nps = int(rng.integers(7, 11))
        prev_contraction = 0.0

        # Rolling history for causal churn hazard at month t using strictly <= t-1 signals
        ticket_breaches_hist: list[int] = []
        usage_drop_hist: list[float] = []
        active_pct_hist: list[float] = []

        acct_mrr_records: list[dict[str, Any]] = []

        for m_idx in range(start_idx, len(BILLING_MONTHS)):
            b_month = BILLING_MONTHS[m_idx]
            is_m0 = m_idx == start_idx

            if is_m0:
                starting_mrr = round(prev_ending_mrr, 2)
                expansion_mrr = 0.0
                contraction_mrr = 0.0
                churned_mrr = 0.0
                ending_mrr = starting_mrr
                is_churned = 0
            else:
                starting_mrr = round(prev_ending_mrr, 2)

                # Causal churn probability computed purely from lagged (<= t-1) signals.
                # Require at least 1 prior month; avoid immediate M1 churn spikes.
                sla_60d_lag = sum(ticket_breaches_hist[-2:])
                last_usage_drop = usage_drop_hist[-1] if usage_drop_hist else 0.0
                slope_3m_lag = (
                    (active_pct_hist[-1] - active_pct_hist[-3]) / 2.0
                    if len(active_pct_hist) >= 3
                    else 0.0
                )
                detractor_lag = 1.0 if prev_nps <= 6 else 0.0
                contracted_lag = 1.0 if prev_contraction > 0.0 else 0.0

                # Non-linear compounding term so tree/XGBoost models outperform linear baselines.
                compound_flag = (
                    1.0 if (sla_60d_lag >= 2 and (last_usage_drop >= 0.20 or detractor_lag > 0.0)) else 0.0
                )
                severity_term = (
                    1.05 * min(sla_60d_lag, 4) * 0.55
                    + 1.25 * (1.0 if last_usage_drop >= 0.25 else max(0.0, last_usage_drop) * 1.1)
                    + 0.85 * detractor_lag
                    + 0.30 * contracted_lag
                    + 0.40 * max(0.0, -slope_3m_lag / 15.0)
                    + 1.05 * compound_flag
                    + (p["distress_churn_boost"] if in_distress else 0.0)
                )
                churn_prob = _sigmoid(p["base_churn_logit"] + severity_term)
                if m_idx == start_idx + 1:
                    churn_prob *= 0.45  # gentler M1 churn

                if rng.random() < churn_prob:
                    is_churned = 1
                    expansion_mrr = 0.0
                    contraction_mrr = 0.0
                    churned_mrr = starting_mrr
                    ending_mrr = 0.0
                else:
                    is_churned = 0
                    churned_mrr = 0.0

                    # Expansion (stronger for healthy Enterprise/Growth)
                    exp_p = p["exp_prob"] * (0.18 if in_distress else 1.0)
                    if rng.random() < exp_p:
                        expansion_mrr = round(
                            starting_mrr * float(rng.uniform(p["exp_lo"], p["exp_hi"])), 2
                        )
                        seats += int(rng.integers(1, 5 if seg == "Starter" else (12 if seg == "Growth" else 35)))
                    else:
                        expansion_mrr = 0.0

                    # Contraction (elevated during distress)
                    con_p = p["con_prob_distress"] if in_distress else p["con_prob_healthy"]
                    if rng.random() < con_p:
                        con_frac = (
                            float(rng.uniform(0.08, 0.24))
                            if in_distress
                            else float(rng.uniform(0.04, 0.12))
                        )
                        contraction_mrr = round(starting_mrr * con_frac, 2)
                        seats = max(2, seats - int(rng.integers(1, 4)))
                    else:
                        contraction_mrr = 0.0

                    ending_mrr = round(starting_mrr + expansion_mrr - contraction_mrr, 2)

            # Evolve health state for month t observables (unless already churned)
            if not is_m0 and is_churned == 0:
                if in_distress:
                    if rng.random() < p["recover_prob"]:
                        in_distress = False
                        distress_severity = 0.0
                    else:
                        distress_severity = min(1.0, distress_severity + float(rng.uniform(-0.08, 0.16)))
                else:
                    if rng.random() < p["shock_prob"]:
                        in_distress = True
                        distress_severity = float(rng.uniform(0.55, 1.0))

            # Generate month t usage/NPS/adoption observables
            if is_churned == 1:
                active_pct = round(float(np.clip(prev_active_pct * rng.uniform(0.55, 0.85), 5.0, 95.0)), 2)
                adoption = round(float(np.clip(base_adoption * 0.42 + rng.normal(0.0, 5.0), 5.0, 95.0)), 2)
                nps = int(np.clip(round(rng.uniform(1.0, 5.0)), 0, 10))
                login_weekly = round(float(np.clip(base_login * rng.uniform(0.15, 0.45), 0.1, 7.0)), 2)
            elif in_distress:
                if is_m0:
                    active_pct = round(float(np.clip(base_active_pct * rng.uniform(0.72, 0.90), 12.0, 96.0)), 2)
                else:
                    # Sharp MoM drop in distress so >= 25% drop signal is authentically represented
                    drop_factor = float(rng.uniform(0.56, 0.78)) if rng.random() < 0.58 else float(rng.uniform(0.80, 0.96))
                    target_pct = min(prev_active_pct * drop_factor, base_active_pct * (1.0 - 0.30 * distress_severity))
                    active_pct = round(float(np.clip(target_pct + rng.normal(0.0, 2.0), 10.0, 95.0)), 2)
                adoption = round(
                    float(np.clip(base_adoption * (0.68 - 0.22 * distress_severity) + rng.normal(0.0, 4.0), 10.0, 95.0)),
                    2,
                )
                nps = int(np.clip(round(rng.normal(4.3 - 1.0 * distress_severity, 1.35)), 0, 10))
                login_weekly = round(
                    float(np.clip(base_login * (0.58 - 0.18 * distress_severity) + rng.normal(0.0, 0.4), 0.2, 7.0)),
                    2,
                )
            else:
                drift = base_active_pct + rng.normal(0.0, 3.8)
                # Smooth recovery toward baseline if previously depressed
                active_pct = round(float(np.clip(0.65 * drift + 0.35 * prev_active_pct, 35.0, 99.0)), 2)
                adoption = round(float(np.clip(base_adoption + rng.normal(0.0, 4.5), 25.0, 99.0)), 2)
                nps = int(np.clip(round(rng.normal(8.4, 1.05)), 0, 10))
                login_weekly = round(float(np.clip(base_login + rng.normal(0.0, 0.45), 1.0, 7.0)), 2)

            # Generate month t support tickets (strictly within active months)
            if in_distress or is_churned == 1:
                n_tickets = int(rng.poisson(1.88 if is_churned == 0 else 1.40))
                prio_probs = (0.12, 0.28, 0.38, 0.22)  # Low, Medium, High, Critical
                breach_prob = 0.56
            else:
                n_tickets = int(rng.poisson(0.49))
                prio_probs = (0.42, 0.38, 0.15, 0.05)
                breach_prob = 0.055

            month_breaches = 0
            for _ in range(n_tickets):
                prio = str(rng.choice(["Low", "Medium", "High", "Critical"], p=prio_probs))
                target_hrs = SLA_TARGETS_HOURS[prio]
                breached = bool(rng.random() < breach_prob)
                if breached:
                    month_breaches += 1
                    res_hrs = round(target_hrs * float(rng.uniform(1.15, 3.10)), 2)
                    csat = int(rng.choice([1, 2, 3, 4], p=[0.32, 0.38, 0.22, 0.08]))
                else:
                    res_hrs = round(target_hrs * float(rng.uniform(0.18, 0.92)), 2)
                    csat = int(rng.choice([2, 3, 4, 5], p=[0.04, 0.16, 0.42, 0.38]))

                ticket_rows.append(
                    {
                        "ticket_id": f"TKT-{ticket_counter:05d}",
                        "account_id": acct.account_id,
                        "created_month": b_month,
                        "priority": prio,
                        "resolution_hours": res_hrs,
                        "sla_target_hours": target_hrs,
                        "sla_breached": breached,
                        "csat_score": csat,
                    }
                )
                ticket_counter += 1

            acct_mrr_records.append(
                {
                    "billing_month": b_month,
                    "account_id": acct.account_id,
                    "segment": seg,
                    "starting_mrr_usd": round(starting_mrr, 2),
                    "expansion_mrr_usd": round(expansion_mrr, 2),
                    "contraction_mrr_usd": round(contraction_mrr, 2),
                    "churned_mrr_usd": round(churned_mrr, 2),
                    "ending_mrr_usd": round(ending_mrr, 2),
                    "is_churned_this_month": is_churned,
                    "churn_next_60d": pd.NA,
                    "seats_licensed": seats,
                    "active_users_pct": active_pct,
                    "feature_adoption_score": adoption,
                    "nps_score": nps,
                    "login_frequency_weekly": login_weekly,
                }
            )

            # Update causal lagged trackers
            rel_drop = (prev_active_pct - active_pct) / prev_active_pct if prev_active_pct > 0 else 0.0
            ticket_breaches_hist.append(month_breaches)
            usage_drop_hist.append(rel_drop)
            active_pct_hist.append(active_pct)
            prev_active_pct = active_pct
            prev_nps = nps
            prev_contraction = contraction_mrr
            prev_ending_mrr = ending_mrr

            if is_churned == 1:
                break

        # Assign churn_next_60d strictly for active, non-censored rows
        n_rec = len(acct_mrr_records)
        for k in range(n_rec):
            rec = acct_mrr_records[k]
            if rec["billing_month"] in CENSORED_MONTHS or rec["is_churned_this_month"] == 1:
                rec["churn_next_60d"] = pd.NA
            else:
                future_churn = 0
                for step in (1, 2):
                    if k + step < n_rec and acct_mrr_records[k + step]["is_churned_this_month"] == 1:
                        future_churn = 1
                        break
                rec["churn_next_60d"] = future_churn

        mrr_rows.extend(acct_mrr_records)

    mrr_df = pd.DataFrame(mrr_rows)
    mrr_df["churn_next_60d"] = mrr_df["churn_next_60d"].astype("Int64")
    mrr_df = mrr_df.sort_values(["billing_month", "account_id"]).reset_index(drop=True)

    tickets_df = pd.DataFrame(ticket_rows)
    tickets_df = tickets_df.sort_values(["created_month", "ticket_id"]).reset_index(drop=True)
    return mrr_df, tickets_df


def generate_crm_deals(
    accounts_df: pd.DataFrame,
    rng: np.random.Generator,
    n_deals: int = 2400,
) -> pd.DataFrame:
    """Generate ~2,400 Bitrix24-style CRM deals with planted Proposal -> Negotiation bottleneck."""
    acct_records = accounts_df.to_dict("records")
    # Slightly more deals for Enterprise/Growth accounts (multi-thread expansion + renewals)
    seg_weights = np.array(
        [1.4 if r["segment"] == "Enterprise" else (1.15 if r["segment"] == "Growth" else 0.85) for r in acct_records]
    )
    acct_probs = seg_weights / seg_weights.sum()

    all_dates = pd.date_range("2024-01-01", ANCHOR_MONTH, freq="D")
    # Exclude days beyond 2025-12-01 (ANCHOR_MONTH) so every created_date <= 2025-12-01
    deal_rows: list[dict[str, Any]] = []

    for i in range(n_deals):
        acct = acct_records[int(rng.choice(len(acct_records), p=acct_probs))]
        rep_id = acct["owner_rep_id"]
        rep_name, rep_win_delta, rep_dwell_mult = AE_LOOKUP[rep_id]
        seg = acct["segment"]
        lead_source = str(rng.choice(LEAD_SOURCES, p=LEAD_SOURCE_PROBS))

        created_dt = pd.Timestamp(all_dates[int(rng.integers(0, len(all_dates)))])
        created_date = created_dt.strftime("%Y-%m-%d")

        # Deal ARR scaled by segment
        if seg == "Enterprise":
            deal_arr = round(float(rng.uniform(45000.0, 180000.0)), 2)
        elif seg == "Growth":
            deal_arr = round(float(rng.uniform(14000.0, 45000.0)), 2)
        else:
            deal_arr = round(float(rng.uniform(3000.0, 11000.0)), 2)

        # Lead source subtle conversion boost
        src_boost = 0.05 if lead_source == "Partner Referral" else (0.03 if lead_source == "Inbound Organic" else -0.02)

        # Open deals primarily created near anchor month 2025-10..2025-12
        is_recent_open = (created_dt >= pd.Timestamp("2025-11-01") and rng.random() < 0.72) or (
            pd.Timestamp("2025-09-15") <= created_dt < pd.Timestamp("2025-11-01") and rng.random() < 0.16
        )

        # Monotonic funnel progression
        reached_lead = 1
        reached_mql = int(rng.random() < np.clip(0.76 + rep_win_delta * 0.45 + src_boost, 0.55, 0.94))
        reached_sql = int(reached_mql and (rng.random() < np.clip(0.75 + rep_win_delta * 0.45 + src_boost * 0.8, 0.55, 0.94)))
        reached_proposal = int(reached_sql and (rng.random() < np.clip(0.76 + rep_win_delta * 0.45, 0.50, 0.92)))

        # PLANTED BOTTLENECK: Proposal -> Negotiation conversion strictly in ~35%..48% (target ~42%)
        prop_to_neg_p = np.clip(0.405 + rep_win_delta * 0.58 + src_boost * 0.30, 0.22, 0.60)
        reached_negotiation = int(reached_proposal and (rng.random() < prop_to_neg_p))

        # Dwell times (strictly NULL when stage not reached!)
        days_in_lead = int(rng.integers(2, 10))
        days_in_mql = int(rng.integers(3, 12)) if reached_mql else pd.NA
        days_in_sql = int(rng.integers(5, 17)) if reached_sql else pd.NA

        if reached_proposal:
            seg_mult = 1.18 if seg == "Enterprise" else (1.02 if seg == "Growth" else 0.90)
            # Manual legal & ad-hoc discount approvals inflate Proposal dwell (median >= 18 days)
            raw_prop = rng.gamma(shape=4.6, scale=5.1) * seg_mult * rep_dwell_mult
            days_in_proposal: Any = int(np.clip(round(raw_prop), 9, 68))
        else:
            days_in_proposal = pd.NA

        if reached_negotiation:
            days_in_negotiation: Any = int(rng.integers(5, 22))
        else:
            days_in_negotiation = pd.NA

        closed_won = 0
        closed_lost = 0
        loss_reason = "None"

        if is_recent_open and not (reached_lead == 1 and reached_mql == 0 and rng.random() < 0.5):
            # Keep active deal open at its furthest stage reached
            if reached_negotiation:
                current_stage = "Negotiation"
            elif reached_proposal:
                current_stage = "Proposal"
            elif reached_sql:
                current_stage = "SQL"
            elif reached_mql:
                current_stage = "MQL"
            else:
                current_stage = "Lead"
        else:
            if reached_negotiation:
                # AE rep dispersion planted strongly at final close rate (and earlier stages)
                win_p = float(np.clip(0.64 + rep_win_delta * 1.30 + src_boost, 0.24, 0.92))
                if rng.random() < win_p:
                    closed_won = 1
                    current_stage = "Closed Won"
                    loss_reason = "None"
                else:
                    closed_lost = 1
                    current_stage = "Closed Lost"
                    loss_reason = str(
                        rng.choice(
                            ["Price/Discount Delay", "Competitor Feature", "No Decision/Stalled", "Budget Cut"],
                            p=[0.36, 0.28, 0.16, 0.20],
                        )
                    )
            else:
                # Lost earlier in funnel; reinforce Proposal bottleneck cause
                closed_lost = 1
                current_stage = "Closed Lost"
                if reached_proposal and not reached_negotiation:
                    loss_reason = str(
                        rng.choice(
                            ["Price/Discount Delay", "No Decision/Stalled", "Competitor Feature", "Budget Cut"],
                            p=[0.52, 0.28, 0.12, 0.08],
                        )
                    )
                else:
                    loss_reason = str(
                        rng.choice(
                            ["No Decision/Stalled", "Budget Cut", "Competitor Feature", "Price/Discount Delay"],
                            p=[0.42, 0.28, 0.18, 0.12],
                        )
                    )

        cycle_parts = [
            d
            for d in (days_in_lead, days_in_mql, days_in_sql, days_in_proposal, days_in_negotiation)
            if not pd.isna(d)
        ]
        total_cycle_days = int(sum(cycle_parts))

        deal_rows.append(
            {
                "deal_id": f"DEAL-{i + 1:05d}",
                "account_id": acct["account_id"],
                "owner_rep_id": rep_id,
                "owner_rep_name": rep_name,
                "segment": seg,
                "lead_source": lead_source,
                "created_date": created_date,
                "deal_value_arr_usd": deal_arr,
                "reached_lead": reached_lead,
                "reached_mql": reached_mql,
                "reached_sql": reached_sql,
                "reached_proposal": reached_proposal,
                "reached_negotiation": reached_negotiation,
                "closed_won": closed_won,
                "closed_lost": closed_lost,
                "current_stage": current_stage,
                "days_in_lead": days_in_lead,
                "days_in_mql": days_in_mql,
                "days_in_sql": days_in_sql,
                "days_in_proposal": days_in_proposal,
                "days_in_negotiation": days_in_negotiation,
                "total_cycle_days": total_cycle_days,
                "loss_reason": loss_reason,
            }
        )

    deals_df = pd.DataFrame(deal_rows)
    for nullable_col in ("days_in_mql", "days_in_sql", "days_in_proposal", "days_in_negotiation"):
        deals_df[nullable_col] = deals_df[nullable_col].astype("Int64")
    deals_df = deals_df.sort_values(["created_date", "deal_id"]).reset_index(drop=True)
    return deals_df


def run_audits(output_dir: Path) -> bool:
    """Read serialized CSVs from disk and audit all 6 planted business signals."""
    # Guardrail: preserve literal "None" in loss_reason while parsing empty strings as NaN.
    read_kw = {"keep_default_na": False, "na_values": [""], "encoding": "utf-8"}
    accounts_df = pd.read_csv(output_dir / "dim_account.csv", **read_kw)
    deals_df = pd.read_csv(output_dir / "fact_crm_deals.csv", **read_kw)
    mrr_df = pd.read_csv(output_dir / "fact_monthly_mrr.csv", **read_kw)
    tickets_df = pd.read_csv(output_dir / "fact_support_tickets.csv", **read_kw)

    print("\n=== DATASET ROW COUNTS ===")
    print(f"dim_account.csv          : {len(accounts_df):,}")
    print(f"fact_crm_deals.csv       : {len(deals_df):,}")
    print(f"fact_monthly_mrr.csv     : {len(mrr_df):,}")
    print(f"fact_support_tickets.csv : {len(tickets_df):,}")

    results: list[tuple[str, bool, str]] = []

    # --- Audit 1: Bitrix24 Proposal -> Negotiation Bottleneck ---
    c_lead = int(deals_df["reached_lead"].sum())
    c_mql = int(deals_df["reached_mql"].sum())
    c_sql = int(deals_df["reached_sql"].sum())
    c_prop = int(deals_df["reached_proposal"].sum())
    c_neg = int(deals_df["reached_negotiation"].sum())
    c_won = int(deals_df["closed_won"].sum())

    conv_lead_mql = compute_stage_conversion(c_mql, c_lead)
    conv_mql_sql = compute_stage_conversion(c_sql, c_mql)
    conv_prop_neg = compute_stage_conversion(c_neg, c_prop)
    med_prop_days = float(deals_df.loc[deals_df["reached_proposal"] == 1, "days_in_proposal"].median())

    a1_ok = (
        0.35 <= conv_prop_neg <= 0.48
        and conv_lead_mql >= 0.62
        and conv_mql_sql >= 0.62
        and med_prop_days >= 18.0
    )
    results.append(
        (
            "Audit 1 (Bitrix24 Proposal Bottleneck)",
            a1_ok,
            f"Lead->MQL={conv_lead_mql:.1%}, MQL->SQL={conv_mql_sql:.1%}, "
            f"Prop->Neg={conv_prop_neg:.1%}, median_days_in_proposal={med_prop_days:.1f}d",
        )
    )

    # --- Audit 2: Segment NRR Divergence & GRR Cap ---
    ttm_all = compute_ttm_retention(mrr_df, end_month=ANCHOR_MONTH)
    ttm_seg = compute_ttm_retention(mrr_df, end_month=ANCHOR_MONTH, group_col="segment")
    seg_nrr = dict(zip(ttm_seg["segment"], ttm_seg["nrr"]))
    ent_nrr = float(seg_nrr.get("Enterprise", np.nan))
    gro_nrr = float(seg_nrr.get("Growth", np.nan))
    sta_nrr = float(seg_nrr.get("Starter", np.nan))

    monthly_agg = mrr_df.groupby("billing_month", as_index=False)[
        ["starting_mrr_usd", "contraction_mrr_usd", "churned_mrr_usd"]
    ].sum()
    monthly_grrs = [
        compute_period_grr(r.starting_mrr_usd, r.contraction_mrr_usd, r.churned_mrr_usd)
        for r in monthly_agg.itertuples(index=False)
    ]
    max_monthly_grr = float(np.nanmax(monthly_grrs))
    a2_ok = (
        ent_nrr >= 1.12
        and sta_nrr <= 0.92
        and ttm_all["grr"] <= 1.0
        and max_monthly_grr <= 1.0
        and bool((ttm_seg["grr"] <= 1.0).all())
    )
    results.append(
        (
            "Audit 2 (Segment NRR Divergence & GRR Cap)",
            a2_ok,
            f"TTM Enterprise NRR={ent_nrr:.1%}, Growth NRR={gro_nrr:.1%}, Starter NRR={sta_nrr:.1%}, "
            f"Portfolio TTM GRR={ttm_all['grr']:.1%}, Max Monthly GRR={max_monthly_grr:.1%}",
        )
    )

    # --- Audit 3: Leading Churn Predictors & Split Stability ---
    tkt_m = (
        tickets_df.groupby(["account_id", "created_month"], as_index=False)["sla_breached"]
        .sum()
        .rename(columns={"created_month": "billing_month", "sla_breached": "breaches_t"})
    )
    tkt_m["breaches_t"] = tkt_m["breaches_t"].astype(int)

    panel = mrr_df.sort_values(["account_id", "billing_month"]).copy()
    panel = panel.merge(tkt_m, on=["account_id", "billing_month"], how="left")
    panel["breaches_t"] = panel["breaches_t"].fillna(0).astype(int)
    panel["prev_breaches"] = panel.groupby("account_id")["breaches_t"].shift(1).fillna(0).astype(int)
    panel["sla_breaches_60d"] = panel["breaches_t"] + panel["prev_breaches"]
    panel["prev_active_pct"] = panel.groupby("account_id")["active_users_pct"].shift(1)
    panel["rel_usage_drop"] = (
        (panel["prev_active_pct"] - panel["active_users_pct"]) / panel["prev_active_pct"].replace(0.0, np.nan)
    )

    obs = panel.loc[
        (panel["billing_month"] >= "2024-03-01")
        & (panel["billing_month"] <= "2025-10-01")
        & (panel["is_churned_this_month"] == 0)
        & (panel["churn_next_60d"].notna())
    ].copy()
    obs["warning_flag"] = (
        (obs["sla_breaches_60d"] >= 2)
        | (obs["rel_usage_drop"] >= 0.25)
        | (obs["nps_score"] <= 6)
    )
    warn_rate = float(obs.loc[obs["warning_flag"], "churn_next_60d"].mean())
    healthy_rate = float(obs.loc[~obs["warning_flag"], "churn_next_60d"].mean())
    risk_ratio = warn_rate / healthy_rate if healthy_rate > 0 else float("inf")

    train_rate = float(obs.loc[obs["billing_month"] <= "2025-06-01", "churn_next_60d"].mean())
    val_rate = float(
        obs.loc[(obs["billing_month"] >= "2025-07-01") & (obs["billing_month"] <= "2025-08-01"), "churn_next_60d"].mean()
    )
    test_rate = float(obs.loc[obs["billing_month"] >= "2025-09-01", "churn_next_60d"].mean())

    a3_ok = risk_ratio >= 3.5 and (0.04 <= train_rate <= 0.20) and (0.03 <= test_rate <= 0.22)
    results.append(
        (
            "Audit 3 (Leading Churn Predictors & Splits)",
            a3_ok,
            f"Warning churn={warn_rate:.1%} vs Healthy={healthy_rate:.1%} (ratio={risk_ratio:.2f}x) | "
            f"Train={train_rate:.1%}, Val={val_rate:.1%}, Test={test_rate:.1%}",
        )
    )

    # --- Audit 4: RFM ARR Concentration & Saveable At-Risk High-Value Pool ---
    live = panel.loc[
        (panel["billing_month"] == ANCHOR_MONTH)
        & (panel["is_churned_this_month"] == 0)
        & (panel["ending_mrr_usd"] > 0)
    ].copy()
    live["active_arr_usd"] = live["ending_mrr_usd"] * 12.0
    total_active_arr = float(live["active_arr_usd"].sum())
    top_n = int(np.ceil(0.20 * len(live)))
    top20_arr = float(live.sort_values("active_arr_usd", ascending=False).head(top_n)["active_arr_usd"].sum())
    top20_share = top20_arr / total_active_arr if total_active_arr > 0 else 0.0

    m_median = float(live["active_arr_usd"].median())
    at_risk_hv = live.loc[
        (live["active_arr_usd"] >= m_median)
        & (
            (live["sla_breaches_60d"] >= 1)
            | (live["nps_score"] <= 6)
            | (live["active_users_pct"] < 55.0)
        )
    ]
    at_risk_hv_arr = float(at_risk_hv["active_arr_usd"].sum())
    a4_ok = top20_share >= 0.50 and at_risk_hv_arr >= 250_000.0
    results.append(
        (
            "Audit 4 (RFM ARR Concentration & Saveable Pool)",
            a4_ok,
            f"Active Accounts={len(live)}, Total ARR=${total_active_arr:,.0f}, "
            f"Top 20% Share={top20_share:.1%}, At-Risk High-Value ARR=${at_risk_hv_arr:,.0f} ({len(at_risk_hv)} accts)",
        )
    )

    # --- Audit 5: AE Rep Dispersion (Top Quartile vs Bottom Quartile >= 12 pp) ---
    rep_agg = deals_df.groupby(["owner_rep_id", "owner_rep_name"], as_index=False)[
        ["closed_won", "closed_lost"]
    ].sum()
    rep_agg["win_rate"] = [
        compute_win_rate(r.closed_won, r.closed_lost) for r in rep_agg.itertuples(index=False)
    ]
    rep_sorted = rep_agg.sort_values("win_rate", ascending=False).reset_index(drop=True)
    q_size = max(1, len(rep_sorted) // 4)  # 3 AEs per quartile out of 12
    top_q_wr = float(rep_sorted.head(q_size)["win_rate"].mean())
    bot_q_wr = float(rep_sorted.tail(q_size)["win_rate"].mean())
    spread_pp = (top_q_wr - bot_q_wr) * 100.0
    a5_ok = len(rep_sorted) == 12 and spread_pp >= 12.0
    results.append(
        (
            "Audit 5 (AE Rep Dispersion)",
            a5_ok,
            f"AEs={len(rep_sorted)}, Top-Q WinRate={top_q_wr:.1%}, Bot-Q WinRate={bot_q_wr:.1%}, "
            f"Spread={spread_pp:.1f} pp",
        )
    )

    # --- Audit 6: Accounting, Nulls & Schema Integrity ---
    mrr_id_ok, mrr_max_err = validate_mrr_identity(mrr_df, atol=1e-2)
    funnel_ok = validate_monotonic_funnel([c_lead, c_mql, c_sql, c_prop, c_neg, c_won])

    # Cross-month continuity check
    pm = mrr_df.sort_values(["account_id", "billing_month"]).copy()
    pm["prev_end"] = pm.groupby("account_id")["ending_mrr_usd"].shift(1)
    pm["prev_churned"] = pm.groupby("account_id")["is_churned_this_month"].shift(1).fillna(0)
    cont_err = float((pm.loc[pm["prev_end"].notna(), "starting_mrr_usd"] - pm.loc[pm["prev_end"].notna(), "prev_end"]).abs().max())
    no_zombies = bool((pm["prev_churned"] == 0).all())

    # Right-censoring & churn-row NULL label check
    censored_mask = mrr_df["billing_month"].isin(CENSORED_MONTHS)
    churn_row_mask = mrr_df["is_churned_this_month"] == 1
    censored_null_ok = bool(mrr_df.loc[censored_mask, "churn_next_60d"].isna().all())
    churn_null_ok = bool(mrr_df.loc[churn_row_mask, "churn_next_60d"].isna().all())
    obs_nonnull_ok = bool(mrr_df.loc[~censored_mask & ~churn_row_mask, "churn_next_60d"].notna().all())

    # Null dwell days for unreached stages
    prop_null_ok = bool(deals_df.loc[deals_df["reached_proposal"] == 0, "days_in_proposal"].isna().all())
    neg_null_ok = bool(deals_df.loc[deals_df["reached_negotiation"] == 0, "days_in_negotiation"].isna().all())
    literal_none_count = int((deals_df["loss_reason"] == "None").sum())
    no_nan_loss_reason = bool(deals_df["loss_reason"].notna().all())
    both_closed_bad = int(((deals_df["closed_won"] + deals_df["closed_lost"]) > 1).sum())

    # Date bounds check
    dates_ok = (
        mrr_df["billing_month"].min() == "2024-01-01"
        and mrr_df["billing_month"].max() == ANCHOR_MONTH
        and deals_df["created_date"].min() >= "2024-01-01"
        and deals_df["created_date"].max() <= ANCHOR_MONTH
        and tickets_df["created_month"].min() >= "2024-01-01"
        and tickets_df["created_month"].max() <= ANCHOR_MONTH
    )

    # Required non-censored fields zero NaNs
    req_mrr_cols = [
        "billing_month", "account_id", "segment", "starting_mrr_usd",
        "expansion_mrr_usd", "contraction_mrr_usd", "churned_mrr_usd",
        "ending_mrr_usd", "is_churned_this_month", "seats_licensed",
        "active_users_pct", "feature_adoption_score", "nps_score", "login_frequency_weekly",
    ]
    no_nans_mrr = not mrr_df[req_mrr_cols].isna().any().any()

    a6_ok = (
        len(accounts_df) == 500
        and accounts_df["account_name"].nunique() == 500
        and 2300 <= len(deals_df) <= 2500
        and len(mrr_df) >= 9000
        and 5000 <= len(tickets_df) <= 7500
        and mrr_id_ok
        and cont_err <= 1e-2
        and no_zombies
        and funnel_ok
        and censored_null_ok
        and churn_null_ok
        and obs_nonnull_ok
        and prop_null_ok
        and neg_null_ok
        and no_nan_loss_reason
        and literal_none_count > 0
        and both_closed_bad == 0
        and dates_ok
        and no_nans_mrr
    )
    results.append(
        (
            "Audit 6 (Accounting, Nulls & Schema Integrity)",
            a6_ok,
            f"mrr_err=${mrr_max_err:.4f}, cont_err=${cont_err:.4f}, zombies={not no_zombies}, "
            f"funnel_monotonic={funnel_ok}, censored_null={censored_null_ok}, "
            f"literal_None_count={literal_none_count}, dates_ok={dates_ok}",
        )
    )

    print("\n=== 6 PLANTED SIGNAL AUDITS ===")
    all_passed = True
    for name, passed, detail in results:
        tag = "[PASS]" if passed else "[FAIL]"
        print(f"{tag} {name}: {detail}")
        if not passed:
            all_passed = False

    return all_passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic StratosB2B RevOps dataset.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for byte-identical determinism.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"), help="Output directory for raw CSVs.")
    parser.add_argument("--audit", action="store_true", help="Run all 6 planted signal audits on written CSVs.")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    accounts_df = generate_accounts(rng, n_accounts=500)
    mrr_df, tickets_df = generate_mrr_and_tickets(accounts_df, rng)
    deals_df = generate_crm_deals(accounts_df, rng, n_deals=2400)

    csv_kw = {"index": False, "encoding": "utf-8", "lineterminator": "\n"}
    accounts_df.to_csv(out_dir / "dim_account.csv", **csv_kw)
    deals_df.to_csv(out_dir / "fact_crm_deals.csv", **csv_kw)
    mrr_df.to_csv(out_dir / "fact_monthly_mrr.csv", **csv_kw)
    tickets_df.to_csv(out_dir / "fact_support_tickets.csv", **csv_kw)

    print(f"Generated 4 deterministic CSVs in {out_dir} (seed={args.seed}, anchor={ANCHOR_MONTH}).")

    if args.audit:
        ok = run_audits(out_dir)
        if not ok:
            print("\nERROR: One or more planted signal audits FAILED.", file=sys.stderr)
            return 1
        print("\nALL 6 PLANTED SIGNAL AUDITS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
