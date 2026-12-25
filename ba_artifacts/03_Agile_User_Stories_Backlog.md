# Agile User Stories & Product Backlog (4 Epics · 12 Stories)

| Backlog Metadata | Value |
| :--- | :--- |
| **Document ID** | `BACKLOG-REVOPS-2025-03` |
| **Total Stories / Points** | **12 User Stories** · **60 Story Points** (Fibonacci scale) |
| **FR Coverage** | **100% (`FR-01` .. `FR-15`)** |
| **Prioritization Framework** | MoSCoW (`Must` = 9 · `Should` = 3 · `Could` = 0) |

---

## Epic Summary

| Epic ID | Epic Title | Stories | Total Points | Linked FRs |
| :--- | :--- | :---: | :---: | :--- |
| **`EP-1`** | Funnel & Pipeline Automation | `US-01`, `US-02`, `US-03` | `16` | `FR-01`, `FR-02`, `FR-03`, `FR-04` |
| **`EP-2`** | Retention & RFM Analytics | `US-04`, `US-05`, `US-06` | `16` | `FR-05`, `FR-06`, `FR-07`, `FR-08` |
| **`EP-3`** | Explainable Churn & Save Playbooks | `US-07`, `US-08`, `US-09` | `18` | `FR-09`, `FR-10`, `FR-11`, `FR-12` |
| **`EP-4`** | Competitive Intel & Executive Governance | `US-10`, `US-11`, `US-12` | `10` | `FR-13`, `FR-14`, `FR-15` |

---

## EP-1: Funnel & Pipeline Automation

### `US-01` — Bitrix24 6-Stage Funnel & Proposal Dwell Diagnostics
- **Epic:** `EP-1` · **MoSCoW:** `Must` · **Story Points:** `5` · **Linked FR(s):** `FR-01`, `FR-02`
- **Story:** *As a* **VP of Sales**, *I want* to view the 6-stage Bitrix24 funnel with exact stage conversions and non-null median dwell days by segment, *so that* I can quantify where deals stall before approving workflow changes.
- **Acceptance Criteria (Gherkin):**
  - **Given** `fact_crm_deals.csv` is loaded into DuckDB with `nullstr=''`,
  - **When** I query `vw_bitrix_funnel_conversion` for `segment = 'All'`,
  - **Then** counts are strictly monotonic (`2400 >= 1821 >= 1375 >= 1049 >= 456 >= 289`), `Proposal → Negotiation` conversion is `43.47%` (within `35%–48%`), and median `Proposal` dwell is `22.0` days (excluding `NULL` unreached rows).

### `US-02` — Automated Discount Guardrails & 48-Hour Deal Desk SLA
- **Epic:** `EP-1` · **MoSCoW:** `Must` · **Story Points:** `8` · **Linked FR(s):** `FR-03`
- **Story:** *As a* **Deal Desk Manager**, *I want* tiered discount approvals (`<= 10%` auto-approve, `11–20%` RevOps, `> 20%` VP/Finance) and a 48-hour legal SLA escalation workflow documented and enforced, *so that* Proposal dwell drops below `14 days` and `Price/Discount Delay` losses fall.
- **Acceptance Criteria (Gherkin):**
  - **Given** the To-Be BPMN approval flow in `02_BPMN_AsIs_ToBe_Process_Maps.md`,
  - **When** an AE submits a Proposal with a discount of `8%` vs. `15%` vs. `25%`,
  - **Then** the `8%` quote auto-approves immediately, `15%` routes to the 48-hour Deal Desk SLA queue, and `25%` escalates to Finance/VP with margin check.

### `US-03` — 12-AE Rep Coaching Scorecard & Weighted Pipeline
- **Epic:** `EP-1` · **MoSCoW:** `Must` · **Story Points:** `3` · **Linked FR(s):** `FR-04`
- **Story:** *As a* **Sales Manager**, *I want* a rep-level scorecard comparing win rate (excluding open deals), cycle time, median Proposal dwell, and stage-weighted open pipeline across all 12 AEs, *so that* I can coach bottom-quartile reps using top-quartile habits.
- **Acceptance Criteria (Gherkin):**
  - **Given** `vw_ae_rep_scorecard` is built from `fact_crm_deals`,
  - **When** I sort reps by `win_rate_pct` descending,
  - **Then** all `12` AEs appear, open deals are excluded from the win-rate denominator, SQL↔Python parity holds within `0.001 pp`, and top-quartile exceeds bottom-quartile by `>= 12 pp` (`22.9 pp` observed).

---

## EP-2: Retention & RFM Analytics

### `US-04` — Monthly Cohort Retention Matrix & Strict MRR Identity
- **Epic:** `EP-2` · **MoSCoW:** `Must` · **Story Points:** `8` · **Linked FR(s):** `FR-05`, `FR-06`
- **Story:** *As a* **Finance Controller**, *I want* a cohort-anchored `M0..M12` Logo/NRR/GRR matrix backed by verified MRR accounting continuity, *so that* board-reported retention numbers reconcile to the penny.
- **Acceptance Criteria (Gherkin):**
  - **Given** `fact_monthly_mrr.csv` (`9,325` rows) and `vw_cohort_retention_matrix`,
  - **When** automated accounting audits run,
  - **Then** every row satisfies `|ending - (starting + expansion - contraction - churned)| <= $0.01`, `grr_pct <= 100.0%` everywhere, zero post-churn zombie rows exist, and `2024-01` M12 NRR (`108.27%`) / GRR (`80.72%`) match `src/metrics.py`.

### `US-05` — Deterministic `NTILE(5)` RFM Portfolio Segmentation
- **Epic:** `EP-2` · **MoSCoW:** `Must` · **Story Points:** `5` · **Linked FR(s):** `FR-07`
- **Story:** *As a* **Head of Customer Success**, *I want* every active account ranked into deterministic `R/F/M` quintiles and 6 named segments, *so that* CS capacity focuses first on `At-Risk High-Value` ARR rather than low-impact accounts.
- **Acceptance Criteria (Gherkin):**
  - **Given** the `331` active accounts as of `2025-12-01`,
  - **When** `vw_rfm_segmentation` executes with tie-breaking `ORDER BY metric, account_id`,
  - **Then** all `6` segments (`Champions`, `Loyal`, `Potential Loyalists`, `Need Attention`, `At-Risk High-Value`, `Dormant / Low-Value`) are populated and repeated runs yield identical assignments.

### `US-06` — Tableau Public Flat CSV Export Kit & Build Guide
- **Epic:** `EP-2` · **MoSCoW:** `Should` · **Story Points:** `3` · **Linked FR(s):** `FR-08`
- **Story:** *As a* **BI Analyst**, *I want* pre-cleaned flat CSVs in `tableau/data/` plus exact Tableau Public calculated field formulas, *so that* I can publish an executive dashboard in under 30 minutes with zero manual Excel cleanup.
- **Acceptance Criteria (Gherkin):**
  - **Given** `src/run_sql_analytics.py`, `src/train_churn_model.py`, and `src/competitive_intel.py` have run,
  - **When** I inspect `tableau/data/` and `tableau/tableau_build_guide.md`,
  - **Then** all `9` UTF-8 CSVs exist and are non-empty, literal `"None"` is preserved in `fact_crm_deals.csv`, and calculated field formulas match `src/metrics.py`.

---

## EP-3: Explainable Churn & Save Playbooks

### `US-07` — Leakage-Free Out-of-Time Churn Modeling Arena
- **Epic:** `EP-3` · **MoSCoW:** `Must` · **Story Points:** `8` · **Linked FR(s):** `FR-09`
- **Story:** *As a* **Lead Data Analyst**, *I want* three competing models trained strictly on past months (`2024-03..2025-06`) and evaluated on a disjoint future test window (`2025-09..2025-10`) with zero right-censoring leakage, *so that* executive leadership trusts the champion's forward lift.
- **Acceptance Criteria (Gherkin):**
  - **Given** `vw_account_churn_features.parquet` (`9,156` rows, `11` point-in-time features),
  - **When** `src/train_churn_model.py` runs,
  - **Then** `2025-11` and `2025-12` targets are strictly `NULL`, zero banned IDs/MRR leak into `X`, preprocessing fits on Train only, and Champion **`XGBoost`** achieves `Test ROC-AUC >= 0.80` (`0.8019`) and `Top-Decile Lift >= 2.5×` (`6.65×`).

### `US-08` — Per-Account Top-3 SHAP Risk Drivers & CSM Playbooks
- **Epic:** `EP-3` · **MoSCoW:** `Must` · **Story Points:** `5` · **Linked FR(s):** `FR-10`, `FR-11`
- **Story:** *As a* **Customer Success Manager**, *I want* each live account's churn probability, risk tier, exact top-3 SHAP drivers, and recommended save playbook, *so that* I open every retention call with specific evidence rather than a black-box score.
- **Acceptance Criteria (Gherkin):**
  - **Given** `churn_scored_accounts.parquet` (`331` live `2025-12-01` accounts),
  - **When** SHAP values are audited on `n = 10` sample accounts,
  - **Then** additivity error is `< 1e-3` (`1.40e-06` observed), every row has non-null `top_driver_1..3` with signed SHAP values, and `recommended_csm_action` belongs strictly to the 4 valid playbooks.

### `US-09` — Interactive Retention ROI Simulator
- **Epic:** `EP-3` · **MoSCoW:** `Must` · **Story Points:** `5` · **Linked FR(s):** `FR-12`
- **Story:** *As a* **RevOps Director**, *I want* interactive sliders for `Save Rate %`, `Outreach Cost $`, and `Risk Threshold` in the Streamlit hub, *so that* I can model quarterly retention budgets and expected net ROI `$` live in exec reviews.
- **Acceptance Criteria (Gherkin):**
  - **Given** Tab 3 of `app.py` is loaded with default `Save Rate = 30%` and `Outreach Cost = $450`,
  - **When** I adjust any slider value,
  - **Then** targeted account count, expected saved ARR, outreach cost, and net ROI `$` recompute instantaneously using `src.metrics.compute_retention_roi` with zero errors.

---

## EP-4: Competitive Intel & Executive Governance

### `US-10` — Polite Competitive Pricing Scraper & Positioning Matrix
- **Epic:** `EP-4` · **MoSCoW:** `Should` · **Story Points:** `3` · **Linked FR(s):** `FR-13`
- **Story:** *As a* **Product Marketing Manager**, *I want* an offline-deterministic BeautifulSoup4 scraper parsing 4 rival pricing snapshots into a weighted feature score and positioning chart, *so that* sales reps defend value against HubSpot, Zoho, Bitrix24, and Pipedrive.
- **Acceptance Criteria (Gherkin):**
  - **Given** the 4 semantic HTML snapshots in `data/competitor_snapshots/`,
  - **When** `python src/competitive_intel.py --mode offline` runs,
  - **Then** zero network requests occur, `competitive_benchmark.parquet` contains `4` rival rows + `1` internal benchmark row with positive prices and `feature_score ∈ [0, 100]`, and `competitive_positioning.png` renders cleanly.

### `US-11` — 5-Tab Lightweight Streamlit Executive Hub
- **Epic:** `EP-4` · **MoSCoW:** `Must` · **Story Points:** `5` · **Linked FR(s):** `FR-14`
- **Story:** *As an* **Executive Sponsor**, *I want* a fast 5-tab Streamlit web app with Segment/Region/Industry filters, a PDF download button, and zero live ML training overhead, *so that* leadership can inspect insights from any browser in `< 2s`.
- **Acceptance Criteria (Gherkin):**
  - **Given** `app.py` is checked via AST parsing and headless browser QA,
  - **When** all 5 tabs and sidebar filters are exercised,
  - **Then** zero banned ML/SQL/PDF imports exist in `app.py`, zero tracebacks or browser console errors occur, and the PDF download button streams `reports/revops_executive_deck.pdf`.

### `US-12` — Automated 6-Slide Landscape Executive Deck PDF & Governance Pack
- **Epic:** `EP-4` · **MoSCoW:** `Should` · **Story Points:** `2` · **Linked FR(s):** `FR-15`
- **Story:** *As a* **Chief Revenue Officer**, *I want* a single Python command to build a board-ready 6-slide 16:9 landscape PDF synced dynamically to Parquet KPIs plus traceable BA documentation, *so that* quarterly board packets never drift from underlying data.
- **Acceptance Criteria (Gherkin):**
  - **Given** all M2–M5 Parquets and 300-DPI PNG charts exist,
  - **When** `python src/generate_executive_deck.py` runs,
  - **Then** `reports/revops_executive_deck.pdf` has exactly `6` landscape pages (`960 × 540 pt`), `> 120` extracted characters per slide, zero clipping, and `04_UAT_Test_Matrix.csv` maps `100%` of `FR-01..15` and `US-01..12`.
