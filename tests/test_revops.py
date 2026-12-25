"""End-to-end automated pytest suite (11 verification gates) for the RevOps Platform.

Runs cleanly on both Windows 11 and Linux ubuntu-latest without mutating tracked files.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLEAU_DIR = REPO_ROOT / "tableau" / "data"
BA_DIR = REPO_ROOT / "ba_artifacts"
SNAPSHOTS_DIR = REPO_ROOT / "data" / "competitor_snapshots"
SQL_FILE = REPO_ROOT / "sql" / "revops_views.sql"
PDF_PATH = REPO_ROOT / "reports" / "revops_executive_deck.pdf"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.competitive_intel import EXPECTED_SNAPSHOTS, parse_snapshot_html  # noqa: E402
from src.metrics import (  # noqa: E402
    ANCHOR_MONTH,
    CENSORED_MONTHS,
    compute_period_grr,
    compute_stage_conversion,
    compute_ttm_retention,
    compute_win_rate,
    validate_monotonic_funnel,
    validate_mrr_identity,
)

READ_KW = {"keep_default_na": False, "na_values": [""], "encoding": "utf-8"}


def _md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_data_determinism_md5(tmp_path: Path) -> None:
    """Consecutive generator runs with seed=42 must produce byte-identical CSV MD5 hashes."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "src" / "generate_data.py"),
        "--seed",
        "42",
        "--output-dir",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"generate_data.py failed: {res.stderr}\n{res.stdout}"

    expected_files = (
        "dim_account.csv",
        "fact_crm_deals.csv",
        "fact_monthly_mrr.csv",
        "fact_support_tickets.csv",
    )
    for fname in expected_files:
        assert (RAW_DIR / fname).exists(), f"Missing raw CSV: {fname}"
        assert (tmp_path / fname).exists(), f"Missing regenerated CSV: {fname}"
        assert _md5_file(RAW_DIR / fname) == _md5_file(tmp_path / fname), (
            f"MD5 determinism mismatch on {fname}"
        )


def test_no_executable_date_today_calls() -> None:
    """AST check confirming zero executable date.today() or datetime.now() calls."""
    targets = [REPO_ROOT / "app.py"] + sorted((REPO_ROOT / "src").glob("*.py"))
    offenders: list[str] = []

    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                owner = node.func.value
                owner_name = owner.id if isinstance(owner, ast.Name) else (
                    owner.attr if isinstance(owner, ast.Attribute) else ""
                )
                if (attr == "today" and owner_name in ("date", "datetime")) or (
                    attr == "now" and owner_name == "datetime"
                ):
                    offenders.append(f"{path.name}:{node.lineno} {owner_name}.{attr}()")

    assert not offenders, f"Forbidden dynamic date calls detected: {offenders}"


def test_mrr_accounting_identity_and_continuity() -> None:
    """Verify exact MRR identity, cross-month continuity, zero zombies, and GRR <= 1.0."""
    mrr_df = pd.read_csv(RAW_DIR / "fact_monthly_mrr.csv", **READ_KW)
    ok, max_err = validate_mrr_identity(mrr_df, atol=1e-2)
    assert ok and max_err <= 1e-2, f"MRR accounting breach: max_err={max_err}"

    pm = mrr_df.sort_values(["account_id", "billing_month"]).copy()
    pm["prev_end"] = pm.groupby("account_id")["ending_mrr_usd"].shift(1)
    pm["prev_churned"] = pm.groupby("account_id")["is_churned_this_month"].shift(1).fillna(0)
    cont_mask = pm["prev_end"].notna()
    max_cont_err = float((pm.loc[cont_mask, "starting_mrr_usd"] - pm.loc[cont_mask, "prev_end"]).abs().max())
    assert max_cont_err <= 1e-2, f"Cross-month continuity error: {max_cont_err}"
    assert bool((pm["prev_churned"] == 0).all()), "Post-churn zombie month detected"

    monthly = mrr_df.groupby("billing_month", as_index=False)[
        ["starting_mrr_usd", "contraction_mrr_usd", "churned_mrr_usd"]
    ].sum()
    for r in monthly.itertuples(index=False):
        grr = compute_period_grr(r.starting_mrr_usd, r.contraction_mrr_usd, r.churned_mrr_usd)
        assert grr <= 1.0, f"Monthly GRR > 1.0 in {r.billing_month}: {grr}"


def test_zero_right_censoring_and_literal_none() -> None:
    """Verify censored/churn labels are strictly NULL and literal 'None' survives CSV read."""
    mrr_df = pd.read_csv(RAW_DIR / "fact_monthly_mrr.csv", **READ_KW)
    deals_df = pd.read_csv(RAW_DIR / "fact_crm_deals.csv", **READ_KW)

    censored_mask = mrr_df["billing_month"].isin(CENSORED_MONTHS)
    churn_mask = mrr_df["is_churned_this_month"] == 1
    assert mrr_df.loc[censored_mask, "churn_next_60d"].isna().all(), "Right-censored label leak!"
    assert mrr_df.loc[churn_mask, "churn_next_60d"].isna().all(), "Churned-row label leak!"
    assert mrr_df.loc[~censored_mask & ~churn_mask, "churn_next_60d"].notna().all()

    assert deals_df["loss_reason"].notna().all(), "Literal 'None' coerced to NaN in loss_reason"
    assert int((deals_df["loss_reason"] == "None").sum()) > 0
    assert deals_df.loc[deals_df["reached_proposal"] == 0, "days_in_proposal"].isna().all()
    assert deals_df.loc[deals_df["reached_negotiation"] == 0, "days_in_negotiation"].isna().all()


def test_six_planted_signals() -> None:
    """Programmatically verify all 6 planted B2B RevOps business signals."""
    accounts = pd.read_csv(RAW_DIR / "dim_account.csv", **READ_KW)
    deals = pd.read_csv(RAW_DIR / "fact_crm_deals.csv", **READ_KW)
    mrr = pd.read_csv(RAW_DIR / "fact_monthly_mrr.csv", **READ_KW)
    tickets = pd.read_csv(RAW_DIR / "fact_support_tickets.csv", **READ_KW)

    # 1. Bitrix24 Proposal bottleneck
    c_lead = int(deals["reached_lead"].sum())
    c_mql = int(deals["reached_mql"].sum())
    c_sql = int(deals["reached_sql"].sum())
    c_prop = int(deals["reached_proposal"].sum())
    c_neg = int(deals["reached_negotiation"].sum())
    assert compute_stage_conversion(c_mql, c_lead) >= 0.62
    assert compute_stage_conversion(c_sql, c_mql) >= 0.62
    assert 0.35 <= compute_stage_conversion(c_neg, c_prop) <= 0.48
    assert float(deals.loc[deals["reached_proposal"] == 1, "days_in_proposal"].median()) >= 18.0

    # 2. Enterprise vs Starter TTM NRR divergence & GRR cap
    ttm_seg = compute_ttm_retention(mrr, end_month=ANCHOR_MONTH, group_col="segment")
    seg_nrr = dict(zip(ttm_seg["segment"], ttm_seg["nrr"]))
    assert seg_nrr["Enterprise"] >= 1.12
    assert seg_nrr["Starter"] <= 0.92
    assert bool((ttm_seg["grr"] <= 1.0).all())

    # 3. Leading churn predictors >= 3.5x risk ratio
    tkt_m = (
        tickets.groupby(["account_id", "created_month"], as_index=False)["sla_breached"]
        .sum()
        .rename(columns={"created_month": "billing_month", "sla_breached": "breaches_t"})
    )
    panel = mrr.sort_values(["account_id", "billing_month"]).merge(
        tkt_m, on=["account_id", "billing_month"], how="left"
    )
    panel["breaches_t"] = panel["breaches_t"].fillna(0)
    panel["sla_60d"] = panel["breaches_t"] + panel.groupby("account_id")["breaches_t"].shift(1).fillna(0)
    prev_use = panel.groupby("account_id")["active_users_pct"].shift(1)
    panel["rel_drop"] = (prev_use - panel["active_users_pct"]) / prev_use.replace(0.0, np.nan)
    obs = panel[
        (panel["billing_month"] >= "2024-03-01")
        & (panel["billing_month"] <= "2025-10-01")
        & (panel["is_churned_this_month"] == 0)
        & (panel["churn_next_60d"].notna())
    ].copy()
    warn = (obs["sla_60d"] >= 2) | (obs["rel_drop"] >= 0.25) | (obs["nps_score"] <= 6)
    ratio = float(obs.loc[warn, "churn_next_60d"].mean()) / float(obs.loc[~warn, "churn_next_60d"].mean())
    assert ratio >= 3.5, f"Warning churn ratio {ratio:.2f}x < 3.5x"

    # 4. RFM ARR concentration & saveable At-Risk High-Value pool
    live = panel[
        (panel["billing_month"] == ANCHOR_MONTH)
        & (panel["is_churned_this_month"] == 0)
        & (panel["ending_mrr_usd"] > 0)
    ].copy()
    live["arr"] = live["ending_mrr_usd"] * 12.0
    top_n = math.ceil(0.20 * len(live))
    top20_share = float(live.sort_values("arr", ascending=False).head(top_n)["arr"].sum() / live["arr"].sum())
    assert top20_share >= 0.50
    at_risk_arr = float(
        live.loc[
            (live["arr"] >= live["arr"].median())
            & ((live["sla_60d"] >= 1) | (live["nps_score"] <= 6) | (live["active_users_pct"] < 55.0)),
            "arr",
        ].sum()
    )
    assert at_risk_arr >= 250_000.0

    # 5. AE rep dispersion >= 12 pp
    rep = deals.groupby("owner_rep_id", as_index=False)[["closed_won", "closed_lost"]].sum()
    rep["wr"] = [compute_win_rate(r.closed_won, r.closed_lost) for r in rep.itertuples(index=False)]
    rep = rep.sort_values("wr", ascending=False).reset_index(drop=True)
    assert len(rep) == 12
    assert (float(rep.head(3)["wr"].mean()) - float(rep.tail(3)["wr"].mean())) * 100.0 >= 12.0

    # 6. Target row counts & integrity
    assert len(accounts) == 500
    assert 2300 <= len(deals) <= 2500
    assert len(mrr) >= 9000
    assert 5000 <= len(tickets) <= 7500


def test_sql_views_and_metric_parity() -> None:
    """Verify all 5 Parquets, 9 Tableau CSVs, zero FOLLOWING frames, and SQL<->Python parity."""
    expected_views = (
        "vw_bitrix_funnel_conversion",
        "vw_cohort_retention_matrix",
        "vw_rfm_segmentation",
        "vw_ae_rep_scorecard",
        "vw_account_churn_features",
    )
    for v in expected_views:
        assert (PROCESSED_DIR / f"{v}.parquet").exists(), f"Missing Parquet: {v}"

    tableau_csvs = sorted(p.name for p in TABLEAU_DIR.glob("*.csv"))
    assert len(tableau_csvs) == 9, f"Expected 9 Tableau CSVs, got {len(tableau_csvs)}: {tableau_csvs}"

    # Strip single-line SQL comments before scanning for FOLLOWING frames
    sql_code = "\n".join(ln.split("--", 1)[0] for ln in SQL_FILE.read_text(encoding="utf-8").splitlines())
    assert "FOLLOWING" not in sql_code.upper(), "Forbidden FOLLOWING window frame in SQL"

    deals = pd.read_csv(RAW_DIR / "fact_crm_deals.csv", **READ_KW)
    mrr = pd.read_csv(RAW_DIR / "fact_monthly_mrr.csv", **READ_KW)
    accts = pd.read_csv(RAW_DIR / "dim_account.csv", **READ_KW)

    fn = pd.read_parquet(PROCESSED_DIR / "vw_bitrix_funnel_conversion.parquet")
    f_all = fn[fn["segment"] == "All"].sort_values("stage_order")
    counts = f_all["deals_reached"].tolist()
    assert validate_monotonic_funnel(counts)
    for i in range(1, len(counts)):
        sql_ratio = float(f_all.iloc[i]["stage_conversion_pct"]) / 100.0
        py_ratio = compute_stage_conversion(counts[i], counts[i - 1])
        assert abs(sql_ratio - py_ratio) <= 1e-4

    ae = pd.read_parquet(PROCESSED_DIR / "vw_ae_rep_scorecard.parquet")
    rep_py = deals.groupby("owner_rep_id", as_index=False)[["closed_won", "closed_lost"]].sum()
    merged = ae.merge(rep_py, on="owner_rep_id", suffixes=("_sql", "_py"))
    for r in merged.itertuples(index=False):
        assert abs(float(r.win_rate_pct) / 100.0 - compute_win_rate(r.closed_won_py, r.closed_lost_py)) <= 1e-4

    coh = pd.read_parquet(PROCESSED_DIR / "vw_cohort_retention_matrix.parquet")
    assert bool((coh["grr_pct"] <= 100.0001).all())
    jan24 = mrr.merge(accts[["account_id", "signup_month"]], on="account_id").query("signup_month == '2024-01-01'")
    ttm_py = compute_ttm_retention(jan24, end_month="2025-01-01")
    m12 = coh.query("cohort_month == '2024-01-01' and month_offset == 12").iloc[0]
    assert abs(float(m12["nrr_pct"]) / 100.0 - ttm_py["nrr"]) <= 1e-4
    assert abs(float(m12["grr_pct"]) / 100.0 - ttm_py["grr"]) <= 1e-4

    rfm = pd.read_parquet(PROCESSED_DIR / "vw_rfm_segmentation.parquet")
    assert rfm["rfm_segment"].nunique() == 6


def test_churn_model_and_shap_integrity() -> None:
    """Verify champion OOT metrics, live scored probabilities, top-3 SHAP drivers, and playbooks."""
    lb = pd.read_parquet(PROCESSED_DIR / "churn_model_leaderboard.parquet")
    sc = pd.read_parquet(PROCESSED_DIR / "churn_scored_accounts.parquet")
    imp = pd.read_parquet(PROCESSED_DIR / "shap_feature_importance.parquet")

    champs = lb[lb["is_champion"]]
    assert len(champs) == 1
    ch = champs.iloc[0]
    assert float(ch["test_roc_auc"]) >= 0.80
    assert float(ch["test_top_decile_lift"]) >= 2.5

    assert len(sc) == 331
    assert sc["churn_prob"].notna().all() and bool(sc["churn_prob"].between(0.0, 1.0).all())
    for col in ("top_driver_1", "top_driver_2", "top_driver_3", "shap_val_1", "shap_val_2", "shap_val_3"):
        assert sc[col].notna().all(), f"Null values found in {col}"

    valid_actions = {
        "Executive Sponsor Escalation",
        "SLA Recovery Call",
        "Adoption Workshop",
        "Standard QBR",
    }
    assert set(sc["recommended_csm_action"].unique()).issubset(valid_actions)
    assert len(imp) > 0 and bool((imp["mean_abs_shap"] >= 0.0).all())


def test_competitive_scraper_offline_determinism() -> None:
    """Verify 4 scraped offline snapshots + 1 internal benchmark row and deterministic re-parse."""
    df = pd.read_parquet(PROCESSED_DIR / "competitive_benchmark.parquet")
    rivals = df[~df["is_internal_benchmark"]]
    internal = df[df["is_internal_benchmark"]]
    assert len(rivals) == 4
    assert len(internal) == 1
    assert bool((rivals["source_mode"] == "offline_snapshot").all())
    assert bool((df["monthly_price_per_seat_usd"] > 0).all())
    assert bool((df["annual_price_per_seat_usd"] > 0).all())
    assert bool(df["feature_score"].between(0, 100).all())

    # Re-parse one snapshot directly via BeautifulSoup4 and verify exact value match
    snap_html = (SNAPSHOTS_DIR / EXPECTED_SNAPSHOTS[0]).read_text(encoding="utf-8")
    parsed = parse_snapshot_html(snap_html, f"data/competitor_snapshots/{EXPECTED_SNAPSHOTS[0]}")
    stored = rivals[rivals["vendor_name"] == parsed["vendor_name"]].iloc[0]
    assert math.isclose(float(stored["annual_price_per_seat_usd"]), parsed["annual_price_per_seat_usd"])
    assert int(stored["feature_score"]) == parsed["feature_score"]


def test_ba_artifacts_exact_traceability() -> None:
    """Verify exact 1:1 bidirectional traceability across BRD, BPMN, Backlog, and UAT Matrix."""
    brd = (BA_DIR / "01_BRD_RevOps_Churn_Platform.md").read_text(encoding="utf-8")
    bpmn = (BA_DIR / "02_BPMN_AsIs_ToBe_Process_Maps.md").read_text(encoding="utf-8")
    backlog = (BA_DIR / "03_Agile_User_Stories_Backlog.md").read_text(encoding="utf-8")
    uat = pd.read_csv(BA_DIR / "04_UAT_Test_Matrix.csv", **READ_KW)

    expected_frs = {f"FR-{i:02d}" for i in range(1, 16)}
    expected_nfrs = {f"NFR-{i:02d}" for i in range(1, 9)}
    expected_uss = {f"US-{i:02d}" for i in range(1, 13)}

    assert expected_frs.issubset(set(re.findall(r"FR-\d{2}", brd)))
    assert expected_nfrs.issubset(set(re.findall(r"NFR-\d{2}", brd)))
    assert expected_uss.issubset(set(re.findall(r"US-\d{2}", backlog)))
    assert expected_frs.issubset(set(re.findall(r"FR-\d{2}", backlog)))

    assert len(uat) == 20
    assert set(re.findall(r"FR-\d{2}", " ".join(uat["fr_id"].astype(str)))) == expected_frs
    assert set(re.findall(r"US-\d{2}", " ".join(uat["story_id"].astype(str)))) == expected_uss

    bt = chr(96) * 3
    blocks = re.findall(bt + r"mermaid\s*(.*?)" + bt, bpmn, flags=re.S)
    assert len(blocks) == 2
    for blk in blocks:
        assert "flowchart LR" in blk
        assert not re.search(r"<[A-Za-z/][^>\n]*>", blk), "HTML tag inside Mermaid label"


def test_executive_deck_pdf_valid() -> None:
    """Verify 6-slide widescreen landscape PDF size, orientation, and non-empty slide text."""
    assert PDF_PATH.exists()
    assert PDF_PATH.stat().st_size > 50_000
    reader = PdfReader(str(PDF_PATH))
    assert len(reader.pages) == 6
    box = reader.pages[0].mediabox
    assert float(box.width) > float(box.height)
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        assert len(txt) > 120, f"Slide {idx} extracted text too short ({len(txt)} chars)"


def test_app_zero_heavy_ml_imports_and_no_local_paths() -> None:
    """Confirm slim runtime imports in app.py/metrics.py and zero hardcoded Windows paths."""
    banned = {"xgboost", "shap", "sklearn", "duckdb", "matplotlib", "reportlab"}
    for py_file in (REPO_ROOT / "app.py", REPO_ROOT / "src" / "metrics.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        mods = {
            alias.name.split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for alias in n.names
        } | {
            (n.module or "").split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom)
        }
        overlap = mods & banned
        assert not overlap, f"Banned heavy imports in {py_file.name}: {overlap}"

    # Build forbidden path substrings dynamically so this test file does not self-match
    win_users = "C:" + "\\" + "Users" + "\\"
    proj_lower = "d:" + "\\" + "Project_3"
    proj_upper = "D:" + "\\" + "Project_3"
    forbidden = (win_users, win_users.lower(), proj_lower, proj_upper)

    scan_files = (
        [REPO_ROOT / "app.py", REPO_ROOT / "README.md"]
        + sorted((REPO_ROOT / "src").glob("*.py"))
        + sorted((REPO_ROOT / "tests").glob("*.py"))
        + sorted((REPO_ROOT / "docs").glob("*.md"))
        + sorted(BA_DIR.glob("*.md"))
        + sorted((REPO_ROOT / "tableau").glob("*.md"))
        + [REPO_ROOT / ".github" / "workflows" / "revops_ci.yml"]
    )
    hits: list[str] = []
    for fpath in scan_files:
        text = fpath.read_text(encoding="utf-8")
        for pat in forbidden:
            if pat in text:
                hits.append(f"{fpath.relative_to(REPO_ROOT)} contains '{pat}'")
    assert not hits, f"Hardcoded local paths found: {hits}"
