# User Acceptance Testing (UAT) Governance Plan

| Document Control | Value |
| :--- | :--- |
| **Document ID** | `UAT-PLAN-REVOPS-2025-04` |
| **Linked Artifacts** | [01_BRD_RevOps_Churn_Platform.md](01_BRD_RevOps_Churn_Platform.md) · [03_Agile_User_Stories_Backlog.md](03_Agile_User_Stories_Backlog.md) · [04_UAT_Test_Matrix.csv](04_UAT_Test_Matrix.csv) |
| **Test Snapshot** | `2025-12-01` (`seed=42`, offline deterministic CI mode) |
| **Total Test Cases** | **20** (`UAT-01` .. `UAT-20` — 100% coverage of `FR-01..15` and `US-01..12`) |

---

## 1. UAT Scope & Objectives

User Acceptance Testing validates that the **StratosB2B RevOps, Churn & Sales Intelligence Platform** satisfies all 15 functional requirements (`FR-01..FR-15`), 8 non-functional requirements (`NFR-01..NFR-08`), and 12 Agile User Stories (`US-01..US-12`) prior to executive release and Tableau Public / Streamlit Community Cloud publication.

- **In Scope:** Data integrity & determinism, DuckDB SQL parity, leakage-free churn ML & SHAP explainability, offline competitive scraper, Tableau CSV export kit, 6-slide landscape executive PDF deck, and all 5 Streamlit Executive Hub tabs (including interactive filters and Retention ROI Simulator).
- **Out of Scope:** External third-party CRM write-back APIs (Bitrix24/Stripe/Zendesk) and live external website scraping rate-limit stress tests.

---

## 2. Entry & Exit Criteria

| Gate | Mandatory Criteria |
| :--- | :--- |
| **Entry Criteria** | 1. All 4 raw CSVs pass `generate_data.py --audit` (`6/6` signals).<br>2. DuckDB runner produces 5 Parquets, 9 Tableau CSVs, and 2 300-DPI PNGs.<br>3. Champion ML model passes `Test ROC-AUC >= 0.80`, `Lift >= 2.5×`, and SHAP additivity `< 1e-3`.<br>4. Competitive scraper completes in `--mode offline` with 4 rival + 1 benchmark rows.<br>5. 6-slide PDF deck generated with zero clipping. |
| **Exit Criteria** | 1. **`100%` of `S1 Critical` and `S2 High` defects closed.**<br>2. **`>= 95%` pass rate across `UAT-01..UAT-20`** (100% on `Must` priority cases).<br>3. `pytest tests/test_revops.py -v` passes 100% locally and in GitHub Actions CI.<br>4. Headless browser QA verifies 0 tracebacks and 0 console errors across all 5 Streamlit tabs. |

---

## 3. UAT Participant Roles

| Role | Responsibility |
| :--- | :--- |
| **Business Analyst (Test Lead)** | Coordinates UAT execution, verifies `FR → US → UAT` traceability, logs defects, compiles sign-off report. |
| **RevOps Lead / VP Sales Rep** | Validates Bitrix24 funnel conversions, dwell SLA logic, AE scorecard, and Deal-Desk To-Be workflow (`UAT-01..04`, `UAT-16`). |
| **Finance Controller** | Audits MRR accounting identity, cohort NRR/GRR caps, and 12-month ROI assumptions (`UAT-05..06`, `UAT-17`). |
| **Head of Customer Success** | Validates RFM segments, SHAP risk drivers, CSM playbook mappings, and ROI Simulator UX (`UAT-07`, `UAT-10..12`, `UAT-19`). |
| **Data / BI Engineer** | Confirms zero-leakage temporal split, offline scraper determinism, PDF output, and CI green status (`UAT-08..09`, `UAT-13..15`, `UAT-18`, `UAT-20`). |

---

## 4. Defect Severity & SLA Matrix

| Severity | Definition | Resolution SLA | Release Impact |
| :-: | :--- | :-: | :--- |
| **`S1 — Critical`** | Data corruption, MRR identity breach, temporal/label leakage, app crash/traceback, or broken PDF build. | `4 hours` | **Blocks release** |
| **`S2 — High`** | Wrong metric formula, missing `FR`/`US` feature, broken filter or slider math, failed parity gate. | `1 business day` | **Blocks release** |
| **`S3 — Medium`** | Minor chart overlap, truncated KPI label, formatting glitch with correct underlying numbers. | `3 business days` | Release w/ waiver |
| **`S4 — Low`** | Cosmetic copy polish, minor spacing preference, or future enhancement suggestion. | Next sprint backlog | Does not block |

---

## 5. Formal UAT Sign-Off Block

| Stakeholder Role | Representative | Decision | Date |
| :--- | :--- | :---: | :---: |
| **Sponsor — RevOps Lead** | *Synthetic Case Study Role* | `QA Verified (20/20 Pass)` | `2025-12-01` |
| **VP Sales** | *Synthetic Case Study Role* | `QA Verified (20/20 Pass)` | `2025-12-01` |
| **Head of Customer Success** | *Synthetic Case Study Role* | `QA Verified (20/20 Pass)` | `2025-12-01` |
| **Finance Controller** | *Synthetic Case Study Role* | `QA Verified (20/20 Pass)` | `2025-12-01` |
| **Test Lead / Business Analyst** | Agnishwar Mandal | `Signed Off (20/20 Pass)` | `2025-12-01` |
