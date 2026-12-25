# Project Specification: B2B RevOps, Churn & Sales Intelligence Platform (+ Full BA Artifact Pack)

> **Operating Company (Synthetic Case Study):** *StratosB2B Solutions* — a mid-market B2B SaaS & Managed Logistics Tech provider operating a **Bitrix24-style CRM** across **500 B2B accounts**, **~2,400 CRM deals**, **24 months of MRR & usage ledgers** (`2024-01-01` → `2025-12-01`), and **~6,000 support tickets**.

| Metadata | Value |
| :--- | :--- |
| **Target Roles** | Business Analyst (BA) · Data Analyst (DA) · BI / RevOps Analyst |
| **Cost Constraint** | **\$0 Strict** (100% open-source & free-tier cloud stack) |
| **Data Horizon & Anchor** | 24 monthly periods (`2024-01-01` to `2025-12-01`), strictly anchored to `MAX(billing_month) = 2025-12-01` |
| **Determinism Seed** | `np.random.default_rng(42)` — byte-identical MD5 outputs across runs |
| **Runtime** | Python **3.12** (`.venv` via `runtime.txt = 3.12`) |
| **Deliverables** | DuckDB SQL Layer · SHAP Churn Model · Competitive Scraper · Full BA Pack · 6-Slide PDF Deck · Tableau Kit · 5-Tab Streamlit Hub · CI/CD |

---

## Table of Contents

1. [Executive Summary & Business Context](#1-executive-summary--business-context)
2. [Tech Stack & Zero-Cost Constraints](#2-tech-stack--zero-cost-constraints)
3. [Repository Architecture](#3-repository-architecture)
4. [Synthetic B2B Dataset & 6 Planted Signals](#4-synthetic-b2b-dataset--6-planted-signals)
5. [Single Source of Truth: RevOps & ML Formulas](#5-single-source-of-truth-revops--ml-formulas)
6. [DuckDB Analytical SQL Layer](#6-duckdb-analytical-sql-layer)
7. [Leakage-Free SHAP Explainable Churn Model](#7-leakage-free-shap-explainable-churn-model)
8. [Competitive Intelligence, BA Artifact Pack & Executive Deck PDF](#8-competitive-intelligence-ba-artifact-pack--executive-deck-pdf)
9. [5-Tab Interactive Streamlit Executive Hub](#9-5-tab-interactive-streamlit-executive-hub)
10. [Engineering Guardrails & Definition of Done](#10-engineering-guardrails--definition-of-done)

---

## 1. Executive Summary & Business Context

### Core Business Problems

| # | Business Challenge | Operational Symptom | Target Impact |
| :-: | :--- | :--- | :--- |
| **1** | **Mid-Funnel CRM Stall (Bitrix24 Bottleneck)** | Deals stall between `Proposal` and `Negotiation` (median dwell `> 18 days`, stage conversion `< 48%`) due to manual legal and ad-hoc discount approvals. | Cut cycle time & lift `Proposal → Negotiation` conversion. |
| **2** | **Silent High-Value Account Churn** | Customer Success teams react *after* cancellation notices arrive; SLA breaches, MoM usage drops, and NPS detractors are siloed across disconnected tables. | Proactive 60-day warning score with top-3 SHAP drivers. |
| **3** | **Segmented Retention Blind Spots** | Portfolio averages mask divergence between high-expansion **Enterprise** (`NRR >= 112%`) and leaking **Starter/SMB** cohorts (`NRR <= 92%`). | Segment-level NRR/GRR & `NTILE(5)` RFM triage. |
| **4** | **Pricing & Competitive Positioning Gaps** | Sales reps discount reactively without structured feature-and-pricing benchmarks against rival B2B CRM/RevOps platforms. | Repeatable competitive battlecard & value matrix. |
| **5** | **Missing Business Analysis Governance** | Engineering and RevOps lack a formal BRD, BPMN As-Is/To-Be process maps, Agile User Stories with Gherkin AC, and a traceable UAT Matrix. | 1:1 traceable delivery governance (`FR → US → UAT`). |

### Solution Overview

An end-to-end **\$0 free-stack** RevOps Analytics, Explainable ML, and Business Analysis platform comprising:

- **Deterministic 24-Month Dataset** (`seed=42`, anchored to `2025-12-01`) with **6 programmatically audited RevOps signals**.
- **Embedded DuckDB Analytical SQL Layer** (`sql/revops_views.sql`) delivering **5 production views** exported to Parquet and Tableau Public CSVs.
- **Leakage-Free SHAP Explainable Churn Model** comparing Logistic Regression, Random Forest, and XGBoost on a strict out-of-time split with per-account top-3 risk drivers and Retention ROI (`$`).
- **Polite Competitive Intelligence Scraper** (`BeautifulSoup4`) parsing **4 competitor HTML snapshots** offline by default for 100% CI reproducibility (plus optional `--mode live` mode).
- **Complete Enterprise BA Artifact Pack** (`ba_artifacts/`): BRD (`FR-01..15`, `NFR-01..08`), BPMN 2.0 As-Is/To-Be swimlane maps, 12 Agile User Stories (MoSCoW + Gherkin AC), UAT Plan, and a 20-case traceable UAT Matrix.
- **Tableau Public Export Kit** (`tableau/data/*.csv` + `tableau/tableau_build_guide.md`) for rapid dashboard publishing.
- **Automated 6-Slide Landscape 16:9 Executive Deck PDF** (`reports/revops_executive_deck.pdf`, pure Python `reportlab` + 300-DPI Matplotlib PNGs).
- **5-Tab Interactive Streamlit Executive Hub** (`app.py`, slim runtime, zero live ML training or heavy ML imports).

---

## 2. Tech Stack & Zero-Cost Constraints

> **Deployment Split:** Dependencies are intentionally split into a slim cloud runtime ([`requirements.txt`](../requirements.txt)) for fast Streamlit Community Cloud deploys and a full pipeline/CI bundle ([`requirements-dev.txt`](../requirements-dev.txt)).

| Layer | Technologies | Notes & Constraints |
| :--- | :--- | :--- |
| **Language & Runtime** | Python **3.12** (`.venv`), `runtime.txt` (`3.12`), `pyproject.toml` | Pre-built binary wheels on Windows Python 3.12 (no MSVC compile). |
| **SQL & Data Engine** | `duckdb`, `pandas`, `numpy`, `scipy`, `pyarrow` | Embedded SQL engine — zero external DB server or credentials. |
| **Explainable ML** | `scikit-learn`, `xgboost>=2.1,<3.0`, `shap` | Pinned `<3.0` for verified `shap.TreeExplainer` compatibility. |
| **Competitive Scraping** | `beautifulsoup4`, `requests` | Offline HTML snapshot parsing by default; polite headers + fallback in live mode. |
| **Visualization & PDF** | `plotly`, `matplotlib`, `reportlab`, `pypdf` | Interactive charts, 300-DPI PNG assets, 16:9 landscape deck PDF, Tableau CSV kit. |
| **Web App & CI/CD** | `streamlit`, `pytest`, GitHub Actions | `.github/workflows/revops_ci.yml` installs `requirements-dev.txt`. |

---

## 3. Repository Architecture

```text
b2b-revops-churn-intelligence/
├── .github/
│   └── workflows/
│       └── revops_ci.yml                      # Pytest + SQL + Drift/Deck rebuild + PDF artifact upload
├── .streamlit/
│   └── config.toml                            # Clean light executive theme
├── ba_artifacts/
│   ├── 01_BRD_RevOps_Churn_Platform.md        # Formal BRD (FR-01..15, NFR-01..08, RACI, Risk, ROI)
│   ├── 02_BPMN_AsIs_ToBe_Process_Maps.md      # Mermaid swimlane As-Is vs. To-Be + bottleneck impact
│   ├── 03_Agile_User_Stories_Backlog.md       # 12 User Stories (4 Epics, MoSCoW, Points, Gherkin AC)
│   ├── 04_UAT_Test_Plan.md                    # UAT governance, sign-off criteria & defect severity SLA
│   └── 04_UAT_Test_Matrix.csv                 # 20 traceable UAT cases mapped 1:1 to FRs & User Stories
├── data/
│   ├── competitor_snapshots/                  # 4 realistic HTML pricing/feature snapshots (deterministic)
│   ├── raw/                                   # Deterministic CRM, MRR, usage & support CSVs (seed=42)
│   └── processed/                             # DuckDB view Parquets, SHAP scores, competitive matrix
├── docs/
│   ├── PROJECT_SPEC.md                        # This specification
│   ├── methodology.md                         # RevOps math, out-of-time CV, SHAP & BA traceability
│   └── assets/                                # 300-DPI PNG charts (funnel, cohort, SHAP, competitive)
├── reports/
│   └── revops_executive_deck.pdf              # Automated 6-slide landscape 16:9 boardroom PDF deck
├── sql/
│   └── revops_views.sql                       # 5 production DuckDB/ANSI SQL analytical views
├── src/
│   ├── __init__.py
│   ├── metrics.py                             # Single source of truth: MRR, GRR, NRR, Funnel, Lift, ROI
│   ├── generate_data.py                       # Deterministic B2B data generator + 6 signal audits
│   ├── run_sql_analytics.py                   # DuckDB view runner → Parquets, Tableau CSVs & PNG charts
│   ├── train_churn_model.py                   # Out-of-time CV (LogReg/RF/XGB) + TreeExplainer SHAP
│   ├── competitive_intel.py                   # BeautifulSoup4 scraper (offline default + live mode)
│   └── generate_executive_deck.py             # Pure Python 6-slide landscape PDF generator (ReportLab)
├── tableau/
│   ├── data/                                  # Pre-cleaned CSVs ready for Tableau Public upload
│   └── tableau_build_guide.md                 # Tableau calculated fields & 4-sheet dashboard guide
├── tests/
│   ├── __init__.py
│   └── test_revops.py                         # Pytest suite: determinism, leakage, SHAP, BA & PDF gates
├── app.py                                     # 5-Tab Interactive Streamlit Executive Hub (slim runtime)
├── .gitignore
├── pyproject.toml
├── requirements.txt                           # Slim Streamlit Cloud runtime dependencies
├── requirements-dev.txt                       # Full local + GitHub Actions CI dependencies
├── runtime.txt                                # Python 3.12
└── README.md                                  # Executive README with badges, charts & artifact links
```

---

## 4. Synthetic B2B Dataset & 6 Planted Signals

**Generator:** `src/generate_data.py`

- **Horizon & Anchor:** 24 monthly periods (`2024-01-01` through `2025-12-01`), strictly anchored to `MAX(billing_month) = 2025-12-01`. **Zero `date.today()` or `datetime.now()` calls.**
- **Determinism:** Seeded via `np.random.default_rng(42)`, fixed float rounding, `lineterminator="\n"`, deterministic row sorting, **byte-identical MD5** across consecutive runs.

### Core Raw Tables (`data/raw/`)

| Table | Volume | Schema |
| :--- | :--- | :--- |
| **`dim_account.csv`** | **500** accounts | `account_id`, `account_name`, `segment` (`Starter`, `Growth`, `Enterprise`), `industry` (`Logistics & EXIM`, `Manufacturing`, `E-Commerce`, `SaaS`, `Wholesale`), `region` (`North America`, `Europe`, `APAC`), `signup_month`, `initial_mrr_usd`, `owner_rep_id`, `owner_rep_name`, `contract_term_months` |
| **`fact_crm_deals.csv`** | **~2,400** deals | `deal_id`, `account_id`, `owner_rep_id`, `owner_rep_name`, `segment`, `lead_source` (`Inbound Organic`, `Outbound SDR`, `Partner Referral`, `Paid Search`, `Webinar`), `created_date`, `deal_value_arr_usd`, `reached_lead`, `reached_mql`, `reached_sql`, `reached_proposal`, `reached_negotiation`, `closed_won`, `closed_lost`, `current_stage`, `days_in_lead`, `days_in_mql`, `days_in_sql`, `days_in_proposal`, `days_in_negotiation`, `total_cycle_days`, `loss_reason` (`Price/Discount Delay`, `Competitor Feature`, `No Decision/Stalled`, `Budget Cut`, `None`) |
| **`fact_monthly_mrr.csv`** | **~9,000+** rows | `billing_month`, `account_id`, `segment`, `starting_mrr_usd`, `expansion_mrr_usd`, `contraction_mrr_usd`, `churned_mrr_usd`, `ending_mrr_usd`, `is_churned_this_month`, `churn_next_60d` (`1` if churns in `t+1` or `t+2`; **`NULL`** for `2025-11` & `2025-12` and churn-event rows), `seats_licensed`, `active_users_pct`, `feature_adoption_score`, `nps_score`, `login_frequency_weekly` |
| **`fact_support_tickets.csv`** | **~6,000** tickets | `ticket_id`, `account_id`, `created_month`, `priority` (`Low`, `Medium`, `High`, `Critical`), `resolution_hours`, `sla_target_hours`, `sla_breached` (`bool`), `csat_score` (`1–5`) |

> [!IMPORTANT]
> **CSV Literal `"None"` Guardrail:** When reading `fact_crm_deals.csv`, preserve literal `"None"` in `loss_reason` (pandas: `na_values=[""]`, `keep_default_na=False`; DuckDB: `nullstr=''`) while keeping empty cells (`days_in_proposal`, `days_in_negotiation`, `churn_next_60d`) as true `NULL` / `NaN`.

### 6 Planted Business Signals (Programmatically Audited via `--audit`)

| # | Signal | Programmatic Audit Threshold |
| :-: | :--- | :--- |
| **1** | **Bitrix24 `Proposal → Negotiation` Bottleneck** | Conversion drops to **35%–48%** (vs. `>= 62%` on `Lead → MQL` and `MQL → SQL`); median `days_in_proposal >= 18 days` (excluding `NULL`s). |
| **2** | **Enterprise vs. Starter NRR Divergence** | Trailing 12-month Enterprise `NRR >= 112%` vs. Starter `NRR <= 92%`; `GRR <= 100%` across all views. |
| **3** | **Strong Leading Churn Predictors** | Accounts with `>= 2` SLA-breached tickets in prior 60 days **OR** MoM `active_users_pct` drop `>= 25%` **OR** `nps_score <= 6` show **`>= 3.5×`** higher `churn_next_60d` rate than healthy accounts. |
| **4** | **RFM ARR Concentration** | Top 20% accounts (`Champions` + `Loyal`) hold **`>= 50%`** of active ARR; `At-Risk High-Value` accounts represent **`>= $250,000`** in saveable ARR. |
| **5** | **AE Rep Dispersion** | Top-quartile AE win rate exceeds bottom-quartile AE win rate by **`>= 12 percentage points`**. |
| **6** | **Accounting & Data Integrity** | Exact identity `ending_mrr == starting_mrr + expansion_mrr - contraction_mrr - churned_mrr` (`atol=1e-2`), `GRR <= 1.0`, cross-month continuity (`starting[t] == ending[t-1]`), zero NaNs in required non-censored fields, `churn_next_60d` strictly `NULL` for `2025-11` & `2025-12`. |

---

## 5. Single Source of Truth: RevOps & ML Formulas

**Module:** `src/metrics.py` *(pure `numpy` / `pandas` / `math` — zero ML, SQL, or plotting imports)*

| Metric | Exact Formula | Governance / Edge-Case Rule |
| :--- | :--- | :--- |
| **ARR** | `ending_mrr_usd * 12.0` | Annualized recurring revenue. |
| **GRR (Period)** | `(starting_mrr - contraction_mrr - churned_mrr) / NULLIF(starting_mrr, 0)` | Strictly capped at `<= 1.0` (`100%`); returns `np.nan` if denominator `<= 0`. |
| **NRR (Period)** | `(starting_mrr + expansion_mrr - contraction_mrr - churned_mrr) / NULLIF(starting_mrr, 0)` | Can exceed `1.0` when expansion outpaces contraction + churn. |
| **TTM Retention** | Cohort-anchored `SUM(ending_mrr_t) / SUM(starting_mrr_{t-12})` (GRR uses `LEAST(ending_mrr_t, starting_mrr_{t-12})`) | Gold-standard 12-month SaaS retention; TTM GRR strictly `<= 1.0`. |
| **Logo Churn Rate** | `churned_accounts / NULLIF(starting_active_accounts, 0)` | Returns `np.nan` if denominator `== 0`. |
| **Stage Conversion %** | `reached_next_stage / NULLIF(reached_current_stage, 0)` | Funnel strictly monotonic (`Lead >= MQL >= SQL >= Proposal >= Negotiation >= Closed Won`). |
| **Win Rate** | `closed_won / NULLIF(closed_won + closed_lost, 0)` | Excludes open/in-progress deals from denominator. |
| **Top-Decile Lift** | `churn_rate_top_10pct / NULLIF(overall_churn_rate, 0)` | Measures targeting precision of CSM save outreach. |
| **Expected Retention ROI (\$)** | `SUM(targeted_arr * churn_prob * save_rate) - (n_targeted * outreach_cost_usd)` | Defaults: `save_rate = 0.30`, `outreach_cost_usd = 450.0` (adjustable in Streamlit). |

---

## 6. DuckDB Analytical SQL Layer

**Files:** `sql/revops_views.sql` · `src/run_sql_analytics.py`

Pure ANSI/DuckDB SQL using CTEs and window functions (`LAG`, `NTILE(5)`, `PERCENT_RANK`, `AVG() OVER`, `MEDIAN`) with **strictly backward-looking window frames** (zero `FOLLOWING` leakage):

1. **`vw_bitrix_funnel_conversion`** — 6-stage funnel counts, step & cumulative conversion %, average & median dwell days (ignoring `NULL`s for unreached stages), ARR value.
2. **`vw_cohort_retention_matrix`** — Cohorts `M0..M12` with Logo Retention %, NRR %, and GRR % (capped `<= 100%`).
3. **`vw_rfm_segmentation`** — `r_score`, `f_score`, `m_score` via deterministic `NTILE(5)`, composite score, and **6 named segments** (`Champions`, `Loyal`, `Potential Loyalists`, `Need Attention`, `At-Risk High-Value`, `Dormant / Low-Value`).
4. **`vw_ae_rep_scorecard`** — 12 AEs: deals worked, closed won/lost, open deals, win rate %, avg deal ARR, avg cycle days, median proposal dwell, weighted pipeline USD.
5. **`vw_account_churn_features`** — Strictly point-in-time (`<= t`) active account-month panel (`is_churned_this_month = 0`): `active_users_pct_t`, `usage_mom_delta`, `usage_3m_slope`, `sla_breaches_60d`, `tickets_60d`, `avg_csat_60d`, `nps_score_t`, `mrr_mom_delta`, `tenure_months`, `segment`, `region`, and target `churn_next_60d`.

**Exports:**
- `data/processed/vw_*.parquet` (all 5 views)
- `tableau/data/*.csv` (clean flat CSVs ready for Tableau Public)
- 300-DPI charts: `docs/assets/funnel_bottleneck.png` and `docs/assets/cohort_heatmap.png`

---

## 7. Leakage-Free SHAP Explainable Churn Model

**Script:** `src/train_churn_model.py`

### Strict Out-of-Time Split (Zero Leakage)

| Split | Billing Months | Purpose |
| :--- | :--- | :--- |
| **Train** | `2024-03-01` .. `2025-06-01` | Fits imputers, scalers, encoders, `scale_pos_weight`, and models (drops `2024-01`/`02` warm-up). |
| **Validation** | `2025-07-01` .. `2025-08-01` | Hyperparameter verification & sanity check. |
| **Out-of-Time Test** | `2025-09-01` .. `2025-10-01` | Final unbiased evaluation (last 2 months with fully observed 60-day labels). |
| **Right-Censored Exclusion** | `2025-11-01` | Dropped from training/evaluation (`churn_next_60d` unobserved). |
| **Live Scoring Cohort** | `2025-12-01` | Unlabeled active accounts predicting **Q1 2026 churn risk**. |

### Competing Models & Champion Criteria
1. **`Logistic_Regression`** — Standardized pipeline, `class_weight="balanced"`.
2. **`Random_Forest`** — `n_estimators=200`, `max_depth=8`, `class_weight="balanced"`, `random_state=42`.
3. **`XGBoost`** — `scale_pos_weight` (Train-only), tuned depth/learning rate, `random_state=42`.

- **Champion Selection:** Highest out-of-time **PR-AUC**, subject to **`ROC-AUC >= 0.80`** and **`Top-Decile Lift >= 2.5×`**.
- **SHAP Explainability (`shap.TreeExplainer`):** Global feature importance + per-account SHAP values on the `2025-12-01` portfolio, emitting **top-3 human-readable risk drivers** and **recommended CSM action** (`Executive Sponsor Escalation`, `SLA Recovery Call`, `Adoption Workshop`, `Standard QBR`).
- **Outputs:** `churn_model_leaderboard.parquet`, `churn_scored_accounts.parquet`, `shap_feature_importance.parquet`, and 300-DPI `docs/assets/shap_global_importance.png`.

---

## 8. Competitive Intelligence, BA Artifact Pack & Executive Deck PDF

### Competitive Intelligence Scraper (`src/competitive_intel.py`)
- Parses **4 realistic HTML pricing/feature snapshots** in `data/competitor_snapshots/`:
  - `bitrix24_tier.html`
  - `hubspot_revops.html`
  - `pipedrive_scale.html`
  - `zoho_crm_plus.html`
- Uses **`BeautifulSoup4`** with default **`--mode offline`** for 100% deterministic CI, plus optional **`--mode live`** with polite `User-Agent`, `robots.txt` check, timeout, rate limiting, and graceful fallback.
- Outputs `data/processed/competitive_benchmark.parquet` and 300-DPI `docs/assets/competitive_positioning.png`.

### Full Enterprise BA Artifact Pack (`ba_artifacts/` & `tableau/`)
- **`01_BRD_RevOps_Churn_Platform.md`** — Executive Summary, As-Is Quantified Gaps, Scope, Stakeholder RACI, `FR-01..FR-15`, `NFR-01..NFR-08`, Risk Register, 12-Month ROI Business Case.
- **`02_BPMN_AsIs_ToBe_Process_Maps.md`** — Mermaid swimlane As-Is vs. To-Be diagrams + cycle-time & conversion-lift bridge.
- **`03_Agile_User_Stories_Backlog.md`** — **12 User Stories (`US-01..US-12`)** across 4 Epics, MoSCoW priority, Story Points, Gherkin `Given / When / Then` AC.
- **`04_UAT_Test_Plan.md`** — UAT governance, entry/exit criteria, sign-off criteria & defect severity SLA.
- **`04_UAT_Test_Matrix.csv`** — **20 traceable UAT cases (`UAT-01..UAT-20`)** mapped 1:1 to `FR-01..15` and `US-01..12`.
- **`tableau/tableau_build_guide.md`** — Tableau Public import guide, calculated fields, and 4-sheet dashboard blueprint.

### Automated 6-Slide Landscape 16:9 Executive Deck PDF (`src/generate_executive_deck.py`)
- Output: **`reports/revops_executive_deck.pdf`** (pure Python `reportlab`, `960 × 540 pt` widescreen 16:9).
- Embeds all four 300-DPI PNG charts (`funnel_bottleneck.png`, `cohort_heatmap.png`, `shap_global_importance.png`, `competitive_positioning.png`), Helvetica typography, dynamic Parquet-sourced KPIs, and **zero overflow or clipping** across all 6 slides.

---

## 9. 5-Tab Interactive Streamlit Executive Hub

**Entrypoint:** `app.py` *(light theme via `.streamlit/config.toml`, `padding-top: 3.5rem !important`, zero heavy ML imports, `< 2s` boot from pre-computed Parquets)*

- **Sidebar Controls:** Segment filter (`All`, `Starter`, `Growth`, `Enterprise`), Region filter, Industry filter, **Download Executive Deck (PDF)** button, and `Data Snapshot: 2025-12-01 | Seed: 42` footer.
- **Tab 1 — Bitrix24 Funnel & AE Scorecard:** 5 KPI cards, interactive 6-stage funnel + stage dwell bottleneck bar chart, AE win-rate vs. cycle scatter & scorecard.
- **Tab 2 — Cohort Retention (NRR/GRR) & RFM:** Interactive cohort retention heatmap, Segment NRR vs. GRR comparison, RFM segment treemap & `At-Risk High-Value` table.
- **Tab 3 — SHAP Churn Intelligence & Retention ROI Simulator:** Model arena table, global SHAP bar chart, Account Risk Inspector (top-3 SHAP drivers + CSM action), and interactive Retention ROI Simulator sliders (`Save Rate %`, `Outreach Cost $`, `Risk Threshold`).
- **Tab 4 — Competitive Pricing & Feature Benchmark:** 4-competitor parsed table (+ StratosB2B benchmark) & interactive Price-vs-Feature Value Matrix.
- **Tab 5 — BA Governance Hub (BRD, BPMN, User Stories, UAT):** BRD KPI/FR viewer, MoSCoW/Epic User Story filter, searchable UAT Pass Matrix, and full Markdown artifact viewers.

---

## 10. Engineering Guardrails & Definition of Done

- [ ] All Python files pass `py_compile`; `app.py` and `src/metrics.py` contain **zero** heavy ML/SQL/plotting imports (`xgboost`, `shap`, `sklearn`, `duckdb`, `matplotlib`, `reportlab`).
- [ ] Zero `date.today()` / `datetime.now()` calls and zero hardcoded local OS user or workspace paths in code or documentation.
- [ ] `pytest tests/test_revops.py -v` passes **100%** (MD5 determinism, MRR accounting identity, cross-month continuity, zero right-censoring, zero-leakage split, SQL↔Python parity, SHAP driver integrity, offline scraper output, exact 1:1 BA traceability, 6-slide landscape PDF validity).
- [ ] Browser QA verifies all **5 Streamlit tabs**, sidebar filters, PDF download, and **Retention ROI Simulator** sliders with `0` tracebacks and `0` console errors.
- [ ] Clean GitHub Actions CI workflow (`.github/workflows/revops_ci.yml` installing `requirements-dev.txt`), uploading `reports/revops_executive_deck.pdf`, and an executive `README.md` with badges, embedded charts, and artifact links.
