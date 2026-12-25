# Technical Methodology — B2B RevOps, Churn & Sales Intelligence Platform

This document describes the statistical formulas, causal data simulation, embedded DuckDB SQL architecture, zero-leakage churn modeling protocol, SHAP explainability verification, offline-default scraper governance, and BA traceability framework powering the **StratosB2B Solutions** platform (`anchor = 2025-12-01`, `seed = 42`).

---

## 1. RevOps Metric Definitions (`src/metrics.py`)

All downstream scripts, DuckDB parity checks, the 6-slide Executive Deck PDF, and the 5-tab Streamlit Hub import canonical formulas from `src/metrics.py` (pure Python stdlib + `numpy` + `pandas`, zero ML/SQL/plotting dependencies).

- **Annualized Recurring Revenue (ARR):**
  $$\text{ARR} = \text{ending\_mrr\_usd} \times 12$$
- **Single-Period GRR & NRR:**
  $$\text{GRR}_t = \min\!\left(1.0,\ \frac{\text{starting} - \text{contraction} - \text{churned}}{\text{starting}}\right), \qquad \text{NRR}_t = \frac{\text{starting} + \text{expansion} - \text{contraction} - \text{churned}}{\text{starting}}$$
  Both return `np.nan` if `starting <= 0`.
- **Cohort-Anchored Trailing 12-Month (TTM) Retention:**
  Summing 12 monthly MRR rows into the single-period formula yields a *1-month average*, **not** an annual TTM metric. Instead, `compute_ttm_retention` anchors strictly to accounts active entering `base_month = end_month - 12 months` (`2024-12-01` → `2025-12-01`):
  $$\text{TTM NRR} = \frac{\sum_{i \in \mathcal{B}} \text{ending\_mrr}_{i,t}}{\sum_{i \in \mathcal{B}} \text{starting\_mrr}_{i,t-12}}, \qquad \text{TTM GRR} = \frac{\sum_{i \in \mathcal{B}} \min(\text{ending\_mrr}_{i,t},\ \text{starting\_mrr}_{i,t-12})}{\sum_{i \in \mathcal{B}} \text{starting\_mrr}_{i,t-12}}$$
  Accounts that churned or vanished before `end_month` contribute `0.0` to the numerator. Per-account capping guarantees **`TTM GRR <= 1.0`** identically.
- **Stage Conversion & Win Rate:** `reached_next / NULLIF(reached_current, 0)` (monotonic funnel invariant) and `closed_won / NULLIF(closed_won + closed_lost, 0)` (open/in-progress deals excluded).
- **Top-Decile Lift:** churn rate among the highest-risk `ceil(0.10 × n)` accounts (stable mergesort tie-break) divided by overall churn rate.
- **Expected Retention ROI (\$):**
  $$\text{Net ROI} = \sum_{i \in \mathcal{T}} \left(\text{ARR}_i \cdot \hat{p}_i \cdot s\right) - \left(|\mathcal{T}| \cdot c\right)$$
  with default save rate $s = 0.30$ and outreach cost $c = \$450$ (interactive sliders in Streamlit Tab 3).

---

## 2. Deterministic Synthetic Data & 6 Planted Signals (`src/generate_data.py`)

- **RNG & Anchor:** `np.random.default_rng(42)`, fixed 24-month grid (`2024-01-01`..`2025-12-01`), zero executable `date.today()` / `datetime.now()` calls, UTF-8 + `lineterminator="\n"`, deterministic row sorting — byte-identical MD5 across consecutive runs.
- **Causal Forward Panel Simulation:** Account health evolves month-by-month. When an account enters a distress episode at month $t$, observable friction (`active_users_pct` drops, lower `nps_score`, elevated `High`/`Critical` tickets, SLA breaches, moderate contraction) occurs *before* the churn hazard evaluated in $t+1$ / $t+2$. A non-linear compounding boost triggers when `sla_breaches_60d >= 2` coincides with usage drop or detractor NPS.
- **CSV Hygiene (`"None"` Guardrail):** Literal `"None"` in `fact_crm_deals.csv` (`loss_reason` for Won/Open deals) is preserved on every read via `keep_default_na=False, na_values=[""]` in pandas and `nullstr=''` in DuckDB, while empty cells (`days_in_proposal`, `days_in_negotiation`, `churn_next_60d`) parse cleanly as true `NaN` / `NULL`.
- **Six Programmatically Audited Signals (`--audit`):**
  1. Bitrix24 `Proposal → Negotiation` bottleneck (`43.5%` conv, `22.0d` median dwell vs. `75.9%`/`75.5%` early stages).
  2. Segment NRR divergence (`Enterprise 123.7%` vs. `Growth 94.6%` vs. `Starter 84.2%`, `max GRR = 100.0%`).
  3. Leading churn predictor risk ratio (`16.7%` warning vs. `1.5%` healthy = **`11.10×`**).
  4. RFM ARR concentration (top 20% hold `68.9%` of `$18.37M` active ARR; `At-Risk High-Value` pool `>> $250K`).
  5. AE win-rate dispersion (`26.1%` top-Q vs. `3.1%` bottom-Q = **`22.9 pp`** spread across 12 AEs).
  6. Exact accounting (`mrr_err = $0.0000`, `cont_err = $0.0000`, zero zombie months, zero right-censoring).

---

## 3. DuckDB Analytical SQL Layer (`sql/revops_views.sql`)

All 5 views run in an in-memory DuckDB `1.5.6` engine using CTEs and **strictly backward-looking window frames** (`ROWS BETWEEN 1 PRECEDING AND CURRENT ROW`, `LAG`, zero `FOLLOWING` frames):

| View | Grain / Scope | Key Engineering Choice |
| :--- | :--- | :--- |
| `vw_bitrix_funnel_conversion` | `segment` × `6` stages (`24` rows) | `Closed Won` dwell left `NULL` for apples-to-apples stage dwell comparison. |
| `vw_cohort_retention_matrix` | `cohort_month` × `M0..M12` (`130` rows) | Explicit offset spine (`RANGE(0, 13)`) + `LEAST()` GRR cap `<= 100%`. |
| `vw_rfm_segmentation` | Active `2025-12-01` (`331` rows) | Deterministic `NTILE(5)` tie-breaking (`ORDER BY metric, account_id`), `6` named segments. |
| `vw_ae_rep_scorecard` | `12` AEs | Open-deal probability weights (`5% / 15% / 30% / 50% / 75%`); excludes open deals from win rate. |
| `vw_account_churn_features` | Active account-months (`9,156` rows) | Ticket-weighted `avg_csat_60d` (`NULL` when `tickets_60d = 0`), `11` causal features, `2025-11`/`12` labels strictly `NULL`. |

---

## 4. Out-of-Time Churn Modeling & Zero-Leakage Protocol (`src/train_churn_model.py`)

### Strict Temporal Splits
| Split | Months | Rows | Positives (`churn_next_60d`) | Purpose |
| :--- | :--- | ---: | ---: | :--- |
| **Train** | `2024-03-01` .. `2025-06-01` | `6,419` | `271` (`4.22%`) | Fits imputers, scalers, encoders, `scale_pos_weight = 22.69`, models. |
| **Validation** | `2025-07-01` .. `2025-08-01` | `713` | `25` (`3.51%`) | Sanity check; zero hyperparameter tuning against Test. |
| **Out-of-Time Test** | `2025-09-01` .. `2025-10-01` | `688` | `21` (`3.05%`) | Final unbiased evaluation (last months with observed 60d outcome). |
| **Excluded (Censored)** | `2025-11-01` | — | `NULL` | 60-day outcome unobserved — excluded from train/eval. |
| **Live Scoring** | `2025-12-01` | `331` | Unlabeled | Active portfolio scored for **Q1 2026 churn risk** (no refit drift). |

### Feature Allowlist & Anti-Leakage Safeguards
- **Allowed (11):** `active_users_pct_t`, `usage_mom_delta`, `usage_3m_slope`, `sla_breaches_60d`, `tickets_60d`, `avg_csat_60d`, `nps_score_t`, `mrr_mom_delta`, `tenure_months`, `segment`, `region`.
- **Hard-Banned from `X`:** `account_id`, `account_name`, `billing_month`, `ending_mrr_usd`, `is_churned_this_month`, `churned_mrr_usd`, `churn_next_60d`.

### Transparent Champion Selection Trade-Off
With `n_test_pos = 21` finite-sample positives, a single rank swap near the top shifts `PR-AUC` by ~`0.04`. Without peeking at Test to tune hyperparameters, **`XGBoost`** was selected as Champion because it is the **only candidate clearing both mandatory eligibility gates (`Test ROC-AUC >= 0.80` and `Top-Decile Lift >= 2.5×`)** while delivering by far the best probability calibration (`Brier = 0.0571` vs. `Random_Forest 0.0813` and `Logistic_Regression 0.0892`). All three models tied at **`6.65×` Top-Decile Lift**.

### SHAP Explainability & Driver Nuance
- `shap.TreeExplainer(xgb_model)` computes exact log-odds attributions on the `331` live `2025-12-01` accounts.
- **Additivity Gate:** $\max_i \left|\sum_j \phi_{ij} + \phi_0 - \text{margin}_i\right| = \mathbf{1.40 \times 10^{-6}}$ (`n = 10`, threshold `1e-3`).
- **Global Ranking Note:** `Tenure (Months)` ranks #1 globally (`mean |SHAP| = 0.792`, *mixed/non-linear effect*) because depth-4 gradient-boosted trees capture survival-time/cohort effects across the 24-month panel, immediately followed by actionable leading indicators: `Active Users (%)` (`0.530`), `Usage MoM Delta` (`0.437`), `NPS Score` (`0.398`), `Usage 3M Slope` (`0.380`), and `SLA Breaches (60d)` (`0.364`).
- **CSM Playbook Mapping:** Maps risk tier (`Critical >= 60%`, `High 35–59%`, `Medium 15–34%`, `Low < 15%`) + top drivers into `Executive Sponsor Escalation`, `SLA Recovery Call`, `Adoption Workshop`, or `Standard QBR`.

---

## 5. Competitive Intelligence Governance (`src/competitive_intel.py`)

- **Offline-Default Determinism:** `--mode offline` parses 4 semantic HTML5 snapshots (`bitrix24_tier.html`, `hubspot_revops.html`, `pipedrive_scale.html`, `zoho_crm_plus.html`) via `BeautifulSoup4` with zero network I/O and fixed `snapshot_date = 2025-12-01`.
- **Polite `--mode live`:** Checks `robots.txt` via `urllib.robotparser`, sends a descriptive `User-Agent`, enforces `timeout=10` and `1.5s` delay, and gracefully falls back to offline snapshots on HTTP `403`/`429`/network errors (never evades anti-bot controls).
- **Deterministic Value Rubric (Sums to 100):** Workflow (`15`), CPQ (`15`), AI Churn (`16`), SHAP (`14`), SLA Helpdesk (`12`), Cohort BI (`12`), API (`8`), Custom Roles (`8`). `value_index = feature_score / annual_price_per_seat_usd × 100`.

---

## 6. BA Governance & Traceability Architecture

Every requirement flows **1:1 and bidirectionally** through delivery artifacts (enforced by `tests/test_revops.py`):

```text
BRD (FR-01..15, NFR-01..08)  <-->  Agile Backlog (4 Epics, 12 Stories, 60 pts)  <-->  UAT Matrix (UAT-01..20)
```

All BPMN swimlane diagrams use valid GitHub-native Mermaid `flowchart LR` syntax with double-quoted special-character labels and zero HTML tags inside labels. The automated 6-slide landscape Executive Deck PDF (`960 × 540 pt`) reads every KPI dynamically from processed Parquets so board decks never drift from underlying data.
