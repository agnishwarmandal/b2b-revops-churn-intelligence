# B2B RevOps, Churn & Sales Intelligence Platform (+ Full BA Artifact Pack)

![Python 3.12](https://img.shields.io/badge/Python-3.12-1B4965?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/SQL-DuckDB_1.5-FFF000?logo=duckdb&logoColor=black)
![XGBoost + SHAP](https://img.shields.io/badge/ML-XGBoost_%2B_SHAP-0D9488)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-0D9488?logo=streamlit&logoColor=white)](https://b2b-revops-churn-intelligence.streamlit.app)
[![Tableau Public](https://img.shields.io/badge/Dashboard-Tableau_Public-E97627?logo=tableau&logoColor=white)](https://public.tableau.com/app/profile/agnishwar.mandal/viz/StratosB2BB2BRevOpsChurnSalesIntelligence/StratosB2BRevOpsCommandCenter)
![CI/CD](https://img.shields.io/github/actions/workflow/status/agnishwarmandal/b2b-revops-churn-intelligence/revops_ci.yml?branch=main&label=CI%20Pipeline)
![Cost](https://img.shields.io/badge/Stack_Cost-%240_Strict-16A34A)

An end-to-end **$0 open-source** Revenue Operations Analytics, Explainable Churn ML, Competitive Intelligence, and Enterprise Business Analysis platform built for the synthetic mid-market SaaS case study ***StratosB2B Solutions*** (`500` accounts · `2,400` Bitrix24-style CRM deals · `9,325` MRR/usage rows across `2024-01-01` → `2025-12-01` · `6,197` support tickets · `seed=42`).

> **Live Deployments & Deliverables**
> - **Live 5-Tab Streamlit Executive Hub:** [https://b2b-revops-churn-intelligence.streamlit.app](https://b2b-revops-churn-intelligence.streamlit.app)
> - **Live Tableau Public Dashboard:** [StratosB2B RevOps Command Center](https://public.tableau.com/app/profile/agnishwar.mandal/viz/StratosB2BB2BRevOpsChurnSalesIntelligence/StratosB2BRevOpsCommandCenter) *(built from [Tableau Build Guide](tableau/tableau_build_guide.md) & [9 Pre-Cleaned Flat CSVs](tableau/data/))*
> - **Boardroom Deck & Governance:** [6-Slide Executive Deck PDF](reports/revops_executive_deck.pdf) & [Full Enterprise BA Artifact Pack](ba_artifacts/)

---

## Business Problem & Quantified Impact Summary

| Dimension | Verified Finding (`2025-12-01`) | Recommended Action / Target |
| :--- | :--- | :--- |
| **Active Portfolio** | **`$18,373,456` ARR** (`331` active accounts) · Portfolio TTM `NRR 113.3%` / `GRR 84.1%` | Replace portfolio averages with segment-level retention tracking |
| **Bitrix24 Mid-Funnel Stall** | **`43.5%`** `Proposal → Negotiation` conv · **`22.0d`** median Proposal dwell (`57.7%` losses = *Price/Discount Delay*) | Auto-approve `<= 10%` discounts + `48h` Deal Desk SLA (`<= 14d` dwell, `>= 54%` conv) |
| **Retention Divergence** | **Enterprise TTM NRR `123.7%`** vs. **Growth `94.6%`** vs. **Starter `84.2%`** (`+39.5 pp` gap) | Pair Enterprise expansion QBRs with automated SMB adoption playbooks |
| **RFM ARR Concentration** | Top `20%` accounts hold **`68.9%`** of active ARR · `81` `At-Risk High-Value` accounts (`$10.21M` ARR) | Weekly deterministic `NTILE(5)` RFM triage |
| **AE Win-Rate Dispersion** | Top-Q **`26.1%`** vs. Bottom-Q **`3.1%`** (**`22.9 pp`** spread across `12` AEs) · `$1.03M` weighted pipeline | Coach reps using `vw_ae_rep_scorecard` dwell benchmarks |
| **Explainable Churn ML** | **`XGBoost` Champion:** Test `ROC-AUC 0.8019`, `Brier 0.0571`, **`6.65×` Top-Decile Lift**, SHAP err `1.40e-06` | **`26` Critical/High accounts** (`$1.55M` ARR, `$1.09M` exp. risk) → **`$314.8K` quarterly net ROI** (`30%` save, `$450`/acct) |
| **Competitive Positioning** | StratosB2B **Value Index `112.4`** (`$89/seat`, `100/100`) vs. HubSpot (`57.3`), Bitrix24 (`54.4`), Pipedrive (`52.5`), Zoho (`103.5`) | Equip AEs with structured battlecards to curb reactive discounting |
| **12-Month Business Case** | **`$574,731` Net Benefit (`5.1×` ROI)** Base Case (`$285.9K` Conservative – `$863.6K` Upside) | 90-day phased To-Be rollout (`$0` software license cost) |

---

## Executive Visual Insights (300 DPI)

### 1. Bitrix24 Funnel Bottleneck & Stage Dwell Analysis
Deals progress smoothly through `Lead → MQL (75.9%)`, `MQL → SQL (75.5%)`, and `SQL → Proposal (76.3%)`, then collapse at **`Proposal → Negotiation (43.5%)`** with **`22.0 days` median Proposal dwell** driven by manual legal and ad-hoc discount reviews.

![Bitrix24 Funnel Bottleneck](docs/assets/funnel_bottleneck.png)

### 2. Monthly Cohort Net Revenue Retention (NRR %) Heatmap
Cohort-anchored `M0..M12` matrix (`Avg M12 Cohort NRR: 115.0%`) highlights healthy Enterprise expansion masking underlying SMB/Starter churn (`84.2%` TTM NRR). GRR is strictly capped `<= 100.0%` via per-account `LEAST()`.

![Cohort NRR Heatmap](docs/assets/cohort_heatmap.png)

### 3. Global SHAP Churn Drivers (XGBoost Champion, Live `2025-12-01`)
Trained strictly on past months (`2024-03..2025-06`) and evaluated on a disjoint future Test window (`2025-09..2025-10`, zero right-censoring leakage). Every one of the `331` live accounts carries exact top-3 human-readable SHAP drivers and a recommended CSM save playbook.

![Global SHAP Feature Importance](docs/assets/shap_global_importance.png)

### 4. Competitive Pricing & RevOps Feature Positioning Matrix
Parsed deterministically offline via `BeautifulSoup4` from `4` archived HTML5 pricing snapshots (`Bitrix24`, `HubSpot`, `Pipedrive`, `Zoho CRM Plus`) benchmarked against *StratosB2B Solutions*.

![Competitive Positioning Matrix](docs/assets/competitive_positioning.png)

### 5. Tableau Public Executive Dashboard (Interactive Live Viz)
Published live 4-sheet **1400 × 900** command center uniting the **Bitrix24 Funnel & Bottleneck**, **RFM ARR Concentration Treemap**, **Cohort NRR % Heatmap (`M0–M12`)**, and **12-AE Rep Performance Scorecard** with interactive `Segment` filtering and stage highlighting. Click the preview below to explore live on Tableau Public.

[![StratosB2B Tableau Public Executive Dashboard](docs/assets/tableau_dashboard.png)](https://public.tableau.com/app/profile/agnishwar.mandal/viz/StratosB2BB2BRevOpsChurnSalesIntelligence/StratosB2BRevOpsCommandCenter)

---

## Deliverables & Artifact Index

### Executive Reporting & BI Kits
- **[6-Slide Widescreen Landscape Executive Deck PDF](reports/revops_executive_deck.pdf)** (`960 × 540 pt`, dynamic Parquet KPIs, ReportLab)
- **[Tableau Public Build Guide](tableau/tableau_build_guide.md)** + **[9 Pre-Cleaned Flat CSVs](tableau/data/)**
- **[Technical Methodology](docs/methodology.md)** (formulas, zero-leakage protocol, SHAP math, finite-sample model selection notes)
- **[Full Project Specification](docs/PROJECT_SPEC.md)**

### Enterprise Business Analysis Artifact Pack (`ba_artifacts/`)
- **[01 — Business Requirements Document (BRD v1.0)](ba_artifacts/01_BRD_RevOps_Churn_Platform.md)** (`FR-01..15`, `NFR-01..08`, RACI, Risk Register, 12-Month ROI)
- **[02 — BPMN 2.0 As-Is vs. To-Be Process Maps](ba_artifacts/02_BPMN_AsIs_ToBe_Process_Maps.md)** (2 GitHub-native Mermaid swimlane diagrams + lift bridge)
- **[03 — Agile User Stories Backlog](ba_artifacts/03_Agile_User_Stories_Backlog.md)** (`4` Epics · `12` Stories · `60` pts · MoSCoW · Gherkin AC)
- **[04 — UAT Governance Plan](ba_artifacts/04_UAT_Test_Plan.md)** (Entry/Exit criteria, Defect Severity SLA, Sign-Off)
- **[04 — Traceable UAT Test Matrix](ba_artifacts/04_UAT_Test_Matrix.csv)** (`20` test cases mapped 1:1 to `FR-01..15` & `US-01..12` — **`20/20 Pass`**)

---

## Repository Architecture

```text
b2b-revops-churn-intelligence/
├── .github/workflows/revops_ci.yml      # Full pipeline rebuild + pytest + PDF artifact upload
├── .streamlit/config.toml               # Clean light executive theme
├── ba_artifacts/                        # BRD, BPMN, 12 User Stories, UAT Plan & 20-Case Matrix
├── data/
│   ├── competitor_snapshots/            # 4 semantic HTML5 pricing snapshots (offline deterministic)
│   ├── raw/                             # Deterministic CRM, MRR, usage & support CSVs (seed=42)
│   └── processed/                       # 5 DuckDB view Parquets, SHAP scores, competitive matrix
├── docs/
│   ├── assets/                          # 4 publication-grade 300-DPI PNG charts
│   ├── PROJECT_SPEC.md                  # Full project specification
│   └── methodology.md                   # Formulas, zero-leakage ML, SHAP & BA traceability
├── reports/revops_executive_deck.pdf    # 6-slide landscape 16:9 executive deck PDF
├── sql/revops_views.sql                 # 5 ANSI/DuckDB SQL views (zero FOLLOWING frames)
├── src/
│   ├── metrics.py                       # Single source of truth (zero ML/SQL/PDF imports)
│   ├── generate_data.py                 # Deterministic generator + 6 planted signal audits
│   ├── run_sql_analytics.py             # DuckDB runner → Parquets, Tableau CSVs & PNG charts
│   ├── train_churn_model.py             # Out-of-time CV (LogReg/RF/XGB) + TreeExplainer SHAP
│   ├── competitive_intel.py             # Polite BeautifulSoup4 scraper (offline default + live)
│   └── generate_executive_deck.py       # Pure Python ReportLab 6-slide PDF generator
├── tableau/                             # 9 clean flat CSVs + Tableau Public build guide
├── tests/test_revops.py                 # 11-gate automated pytest verification suite
├── app.py                               # 5-Tab Streamlit Executive Hub (slim runtime, <2s boot)
├── pyproject.toml                       # Package & pytest config
├── requirements.txt                     # Slim Streamlit Community Cloud runtime
├── requirements-dev.txt                 # Full local + CI analytics/ML/PDF/test dependencies
└── runtime.txt                          # Python 3.12
```

---

## Reproducible Quickstart

### Windows PowerShell 5.1
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements-dev.txt

.\.venv\Scripts\python.exe src\generate_data.py --seed 42 --audit
.\.venv\Scripts\python.exe src\run_sql_analytics.py
.\.venv\Scripts\python.exe src\train_churn_model.py
.\.venv\Scripts\python.exe src\competitive_intel.py --mode offline
.\.venv\Scripts\python.exe src\generate_executive_deck.py
.\.venv\Scripts\pytest.exe tests\test_revops.py -v

.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements-dev.txt
python src/generate_data.py --seed 42 --audit && \
  python src/run_sql_analytics.py && \
  python src/train_churn_model.py && \
  python src/competitive_intel.py --mode offline && \
  python src/generate_executive_deck.py && \
  pytest tests/test_revops.py -v
streamlit run app.py
```

---

## Verification & Quality Gates

- **11/11 `pytest` Gates Passing:** Byte-identical MD5 determinism, zero executable `date.today()`/`datetime.now()` calls, MRR accounting identity & continuity, zero right-censoring & literal `"None"` preservation, all 6 planted RevOps signals, SQL↔Python metric parity (`<= 1e-4`), champion ML & SHAP additivity integrity, offline scraper determinism, 1:1 `FR → US → UAT` traceability, 6-slide landscape PDF validation, and zero heavy ML imports / hardcoded local paths.
- **5-Tab Live Browser QA:** Verified with `0` Python tracebacks and `0` browser console errors across all 5 tabs, Cohort Heatmap metric toggle, live Account Risk Inspector, and interactive Retention ROI Simulator sliders.
- **Automated CI/CD:** GitHub Actions ([`.github/workflows/revops_ci.yml`](.github/workflows/revops_ci.yml)) rebuilds the full pipeline in offline mode on every push/PR to `main`, executes `pytest`, and archives `revops_executive_deck.pdf`.

---

*Author: **Agnishwar Mandal** · Synthetic case study created for Business Analyst / Data Analyst / BI & RevOps portfolio demonstration. Zero real customer or employee PII is used.*
