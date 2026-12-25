# Business Requirements Document (BRD): B2B RevOps, Churn & Sales Intelligence Platform

| Document Control | Value |
| :--- | :--- |
| **Document ID** | `BRD-REVOPS-2025-01` |
| **Version** | `1.0 (Baseline — Approved for Delivery)` |
| **Organization (Case Study)** | *StratosB2B Solutions* |
| **Data Anchor Date** | `2025-12-01` (`seed=42`, 24-month window `2024-01-01` → `2025-12-01`) |
| **Prepared By** | Agnishwar Mandal — Business & RevOps Analytics |
| **Target Sponsors** | VP Sales · Head of Customer Success · RevOps Lead · Deal Desk & Legal |

---

## 1. Executive Summary

StratosB2B Solutions operates a mid-market B2B SaaS and managed logistics technology portfolio totaling **`$18,373,456` in active ARR** across **`331` active accounts** (as of `2025-12-01`), backed by **`2,400` Bitrix24-style CRM deals** (`$13,790,334` closed-won ARR, `$1,031,453` weighted open pipeline) and **`6,197` support tickets**.

While portfolio-level trailing 12-month (TTM) Net Revenue Retention appears healthy at **`113.3%`** (`GRR = 84.1%`), granular diagnostics expose **four material revenue leaks** that manual spreadsheets and siloed tools fail to catch:

1. **Mid-Funnel Deal Stall (`Proposal → Negotiation`):** Conversion collapses to **`43.5%`** (vs. `75.9%` `Lead → MQL` and `75.5%` `MQL → SQL`) with a **`22.0-day` median Proposal dwell** (`18.0d` SLA target). Of the `572` deals lost specifically at `Proposal`, **`57.7%` cite `Price/Discount Delay`** and **`24.8%` cite `No Decision/Stalled`**.
2. **Segment Retention Divergence:** **Enterprise TTM NRR is `123.7%`** (`GRR = 88.1%`), masking severe SMB leakage in **Starter (`NRR = 84.2%`, `GRR = 74.2%`)** and below-expansion **Growth (`NRR = 94.6%`, `GRR = 76.3%`)**.
3. **Silent High-Value Churn:** Customer Success discovers cancellation risk only after notice arrives, yet accounts with `>= 2` SLA breaches in 60 days, a `>= 25%` MoM usage drop, or NPS `<= 6` churn at **`16.7%` vs. `1.5%` (`11.10×` risk ratio)**. Our leakage-free **XGBoost** model flags **`22` Critical accounts** (`>= 60%` 60-day churn risk) representing **`$1,271,528` active ARR** and **`$945,464` expected ARR at risk**.
4. **AE Execution Dispersion & Reactive Discounting:** Across 12 Account Executives, **top-quartile win rate (`26.1%`)** exceeds **bottom-quartile (`3.1%`) by `22.9` percentage points**, while reps lack structured competitive feature/pricing battlecards against Bitrix24, HubSpot, Pipedrive, and Zoho CRM Plus.

This BRD governs delivery of a **\$0 open-source RevOps, Explainable Churn ML, Competitive Intelligence & Governance Platform** to close these gaps with full auditability (`FR → US → UAT`).

---

## 2. Quantified As-Is Pain Points

| # | Pain Point | Quantified Evidence (`2025-12-01`) | Root Cause | Target To-Be Outcome |
| :-: | :--- | :--- | :--- | :--- |
| **1** | Bitrix24 Proposal Bottleneck | `43.5%` `Prop → Neg` conv · `22.0d` median dwell · `57.7%` Proposal losses = `Price/Discount Delay` | Manual email legal reviews & ad-hoc discount approvals | Automated discount tiers + 48h Deal Desk SLA (`>= 54%` conv, `<= 14d` dwell) |
| **2** | Reactive Churn Management | `22` Critical (`$945K` exp. risk) + `4` High (`$143K` exp. risk) · `11.10×` leading-signal risk ratio | Disconnected CRM, billing, and ticket SLA logs | Weekly SHAP churn score + automated 60-day CSM playbooks |
| **3** | Segmented Retention Blindness | `Enterprise NRR 123.7%` vs. `Starter 84.2%` · `81` RFM `At-Risk High-Value` accts (`$10.21M` ARR) | Portfolio-only average reporting | Automated DuckDB cohort NRR/GRR & `NTILE(5)` RFM triage |
| **4** | AE Performance Spread | `22.9 pp` spread (`Marcus Chen 30.0%` vs. `Lucas Novak 1.8%`) | No rep-level dwell/conversion coaching scorecard | Live AE Scorecard + stage-dwell coaching benchmarks |
| **5** | Unstructured Competitive Intel | Reactive discounting vs. HubSpot (`$150/seat`), Zoho (`$57/seat`), Bitrix24 (`$79/seat`), Pipedrive (`$59/seat`) | No repeatable pricing/feature benchmark | Automated BeautifulSoup4 benchmark matrix & battlecards |

---

## 3. Scope & Assumptions

### In Scope
- Deterministic 24-month synthetic B2B dataset (`seed=42`, `500` accounts, `2,400` deals, `9,325` MRR rows, `6,197` tickets) anchored to `2025-12-01`.
- Embedded DuckDB analytical SQL layer (`5` production views), Parquet artifacts, and `9`-file Tableau Public CSV kit.
- Leakage-free out-of-time churn ML arena (`Logistic_Regression`, `Random_Forest`, `XGBoost`) with `shap.TreeExplainer` global & per-account top-3 risk drivers and Retention ROI simulator.
- Polite `BeautifulSoup4` competitive pricing scraper (`--mode offline` default, optional `--mode live`).
- Automated 6-slide landscape 16:9 executive PDF deck, 5-tab interactive Streamlit hub, Tableau build guide, full BA pack, Pytest suite, and GitHub Actions CI.

### Out of Scope
- Live production write-back into external Bitrix24/Stripe/Zendesk APIs (target workflow defined in BPMN To-Be; MVP delivers analytics, scoring, and governance artifacts).
- Paid cloud data warehouses, commercial BI licenses, or external LLM API dependencies (strict **`$0`** free-stack constraint).
- Automated customer-facing emails without CSM approval (human-in-the-loop outreach only).

### Key Assumptions
1. Case-study data uses deterministic synthetic records reflecting realistic mid-market B2B SaaS economics; **zero real PII** is stored.
2. Default Retention ROI assumptions are `save_rate = 30%` and `outreach_cost_usd = $450/account`, adjustable interactively in Streamlit.
3. Competitor HTML snapshots represent normalized mid-market per-seat equivalents archived at `2025-12-01` for deterministic CI reproducibility.

---

## 4. Stakeholder RACI Matrix

*(R = Responsible · A = Accountable · C = Consulted · I = Informed)*

| Deliverable / Workstream | VP Sales | Head of CS | RevOps Lead | Finance | Deal Desk / Legal | Data / BI Eng | Business Analyst |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| BRD, Scope & FR/NFR Sign-Off | C | C | **A** | C | C | C | **R** |
| Bitrix24 Funnel & Approval SLA Redesign | **A** | I | **R** | C | **R** | C | **R** |
| MRR/NRR/GRR Accounting Definition | I | C | **R** | **A** | I | **R** | C |
| DuckDB SQL Layer & Tableau CSV Kit | I | I | **A** | C | I | **R** | C |
| SHAP Churn Model & Save Playbooks | I | **A** | C | C | I | **R** | C |
| Competitive Pricing Benchmark & Battlecards | **A** | I | **R** | C | I | **R** | C |
| UAT Execution & Go-Live Sign-Off | C | C | **A** | C | C | C | **R** |
| Executive Deck & Quarterly Board Review | **A** | C | **R** | I | I | C | **R** |

---

## 5. Functional Requirements (`FR-01` .. `FR-15`)

| FR ID | Domain | Functional Requirement | Priority |
| :--- | :--- | :--- | :-: |
| **`FR-01`** | Funnel Analytics | System shall compute a strictly monotonic 6-stage Bitrix24 funnel (`Lead → MQL → SQL → Proposal → Negotiation → Closed Won`) segmented by `All`, `Enterprise`, `Growth`, and `Starter` with step and cumulative conversion %. | Must |
| **`FR-02`** | Funnel Analytics | System shall compute average and median stage dwell days excluding `NULL` unreached stages and flag stages breaching the `18-day` Proposal bottleneck SLA. | Must |
| **`FR-03`** | Pipeline Automation | To-Be CRM workflow shall enforce automated discount-tier routing (AE self-approve `<= 10%`, RevOps `11–20%`, Finance/VP `> 20%`) and a `48-hour` Deal Desk legal SLA escalation timer. | Must |
| **`FR-04`** | Sales Performance | System shall produce a 12-AE Rep Scorecard displaying deals worked, won/lost/open counts, win rate % (excluding open deals), avg deal ARR, avg won cycle days, median Proposal dwell, and stage-weighted open pipeline USD. | Must |
| **`FR-05`** | Retention Analytics | System shall calculate a cohort-anchored Monthly Retention Matrix (`M0..M12`) reporting Logo Retention %, NRR %, and GRR % (strictly capped `<= 100%`). | Must |
| **`FR-06`** | Data Integrity | System shall enforce the exact MRR accounting identity (`ending = starting + expansion - contraction - churned`, `atol=0.01`), cross-month continuity, zero post-churn zombie rows, and literal `"None"` preservation in `loss_reason`. | Must |
| **`FR-07`** | RFM Segmentation | System shall classify all active accounts as of `2025-12-01` into deterministic `NTILE(5)` R/F/M quintiles mapped cleanly to 6 named segments (`Champions`, `Loyal`, `Potential Loyalists`, `Need Attention`, `At-Risk High-Value`, `Dormant / Low-Value`). | Must |
| **`FR-08`** | BI Export | System shall export clean flat UTF-8 CSVs for all views and core facts into `tableau/data/` accompanied by a documented Tableau Public build guide with matching calculated fields. | Should |
| **`FR-09`** | Churn ML | System shall build a strictly point-in-time feature panel (`<= t`, zero `FOLLOWING` frames, `churn_next_60d` strictly `NULL` for `2025-11` and `2025-12`) and train `Logistic_Regression`, `Random_Forest`, and `XGBoost` on disjoint out-of-time splits. | Must |
| **`FR-10`** | Explainability | System shall compute global and per-account `shap.TreeExplainer` values for the live `2025-12-01` portfolio (`331` accounts), verify additivity error `< 1e-3`, and emit top-3 human-readable risk drivers per account. | Must |
| **`FR-11`** | Action Playbooks | System shall classify live accounts into `Critical`, `High`, `Medium`, and `Low` risk tiers and recommend a specific CSM playbook (`Executive Sponsor Escalation`, `SLA Recovery Call`, `Adoption Workshop`, `Standard QBR`). | Must |
| **`FR-12`** | ROI Simulation | System shall provide an interactive Retention ROI Simulator computing `SUM(targeted_arr * churn_prob * save_rate) - (n_targeted * outreach_cost_usd)` dynamically across adjustable threshold, save rate %, and outreach cost `$` sliders. | Must |
| **`FR-13`** | Competitive Intel | System shall parse 4 semantic competitor HTML snapshots (`Bitrix24`, `HubSpot`, `Pipedrive`, `Zoho CRM Plus`) offline by default (with polite `--mode live` fallback), score features on a `0–100` rubric, compute `value_index`, and render a positioning quadrant. | Should |
| **`FR-14`** | Executive Hub | System shall deliver a 5-tab interactive Streamlit Executive Hub with Segment/Region/Industry filters, zero heavy ML imports, PDF download button, and clean light executive styling. | Must |
| **`FR-15`** | Governance & Deck | System shall automatically generate a 6-slide widescreen landscape (`960 × 540 pt`) Executive Deck PDF dynamically sourced from computed Parquets, backed by traceable BRD, BPMN, User Stories, and a 20-case UAT Matrix. | Must |

---

## 6. Non-Functional Requirements (`NFR-01` .. `NFR-08`)

| NFR ID | Category | Requirement & Verification Threshold |
| :--- | :--- | :--- |
| **`NFR-01`** | Determinism | Re-running `src/generate_data.py --seed 42` produces byte-identical MD5 hashes across all 4 raw CSVs; zero `date.today()` / `datetime.now()` calls. |
| **`NFR-02`** | Leakage Safety | Zero temporal leakage, zero right-censoring in `2025-11`/`2025-12`, zero `FOLLOWING` SQL frames, Train-only preprocessing, and SHAP additivity error `< 1e-3`. |
| **`NFR-03`** | Performance | Streamlit Executive Hub (`app.py`) reads pre-computed Parquets with zero ML/SQL/PDF imports, achieving cold boot `< 2s` on free cloud hosting. |
| **`NFR-04`** | Cost Constraint | **Strict `$0` open-source stack** — Python 3.12, DuckDB, XGBoost, SHAP, BeautifulSoup4, ReportLab, Streamlit Community Cloud, Tableau Public, GitHub Actions. |
| **`NFR-05`** | Security & Privacy | Synthetic company/rep data only (zero real PII); zero hardcoded API keys, credentials, or absolute local OS user/workspace paths in code or docs. |
| **`NFR-06`** | Auditability | Exact single-source-of-truth formulas in `src/metrics.py` verified via SQL↔Python parity (`<= 1e-3 pp` funnel/AE, `<= 1e-2 pp` cohort M12). |
| **`NFR-07`** | Usability & Layout | All 300-DPI PNG charts, 6 PDF slides, and 5 Streamlit tabs render with zero text clipping, zero overlapping labels, and zero console tracebacks. |
| **`NFR-08`** | CI Reproducibility | GitHub Actions workflow installs `requirements-dev.txt`, executes the full pipeline in offline mode, runs `pytest` at `100%` pass, and uploads the PDF artifact. |

---

## 7. Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation Strategy | Owner |
| :--- | :--- | :-: | :-: | :--- | :--- |
| **`RSK-01`** | Sales reps bypass automated Bitrix24 discount guardrails via email side-channels. | Medium | High | Lock quote-PDF generation behind CRM approval status; audit exception count weekly. | VP Sales |
| **`RSK-02`** | Finite-sample imbalance (`n_test_pos = 21`) causes PR-AUC ranking volatility across months. | Medium | Medium | Enforce dual eligibility gates (`ROC-AUC >= 0.80`, `Lift >= 2.5×`), track Brier calibration (`0.0571`), and retrain quarterly on expanding window. | Data / BI Eng |
| **`RSK-03`** | Live competitor websites block automated scrapers (`403`/`429`) or change DOM markup. | High | Low | Default `--mode offline` against archived HTML5 snapshots; check `robots.txt` and fall back gracefully in `--mode live`. | Data / BI Eng |
| **`RSK-04`** | CSM team experiences alert fatigue from too many low-probability churn flags. | Medium | Medium | Tier strictly by calibrated probability (`22 Critical` + `4 High` = `26` priority accounts, top ~8% of portfolio) with explicit top-3 SHAP drivers. | Head of CS |
| **`RSK-05`** | `xgboost` / `shap` wheel incompatibility breaks builds on Windows or Linux CI. | Low | High | Pin `xgboost>=2.1,<3.0` and `shap>=0.46,<1.0`; run binary-wheel smoke test in CI. | Data / BI Eng |

---

## 8. 12-Month ROI Business Case

Grounded in the verified `2025-12-01` portfolio (`$18,373,456` active ARR, `$1,031,453` weighted pipeline, `26` Critical/High accounts holding `$1,550,532` ARR, and `$1,088,435` expected ARR at risk):

| Value Lever | Conservative (Base-Low) | Base Case (Target) | Upside Case |
| :--- | :---: | :---: | :---: |
| **Proactive Churn Save (26 Critical/High accts, `$1.09M` exp. risk)** | `20%` save → `+$217,687` | `30%` save → `+$326,531` | `40%` save → `+$435,374` |
| **Proposal→Negotiation Lift (`+6` to `+12 pp` on `$1.03M` weighted / annual flow)** | `+$180,000` | `+$360,000` | `+$540,000` |
| **Gross Annual ARR Protected / Added** | **`$397,687`** | **`$686,531`** | **`$975,374`** |
| **Less: CSM Outreach Cost (`26 accts × $450 × 4 qtrs`)** | `($46,800)` | `($46,800)` | `($46,800)` |
| **Less: Internal Analytics & Workflow Config (1-time, \$0 licenses)** | `($65,000)` | `($65,000)` | `($65,000)` |
| **Net 12-Month Financial Benefit** | **`$285,887`** | **`$574,731`** | **`$863,574`** |
| **12-Month ROI Multiple (vs. `$111.8K` total cost)** | **`2.6×`** | **`5.1×`** | **`7.7×`** |

> **Governance Sign-Off:** Baseline requirements `FR-01`..`FR-15` and `NFR-01`..`NFR-08` map 1:1 to Agile User Stories ([03_Agile_User_Stories_Backlog.md](03_Agile_User_Stories_Backlog.md)) and the 20-case UAT Matrix ([04_UAT_Test_Matrix.csv](04_UAT_Test_Matrix.csv)).
