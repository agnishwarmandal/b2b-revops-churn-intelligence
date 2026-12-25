# Tableau Public Build Guide — StratosB2B RevOps Executive Dashboard

This guide transforms the **9 pre-cleaned flat CSVs** in `tableau/data/` into a polished, interactive 4-sheet **Tableau Public** dashboard mirroring the formulas in `src/metrics.py`.

---

## 1. Source CSV Inventory (`tableau/data/`)

| File | Rows | Primary Key / Grain | Primary Dashboard Use |
| :--- | :---: | :--- | :--- |
| `vw_bitrix_funnel_conversion.csv` | `24` | `segment` × `stage_order` | Sheet 1: 6-Stage Funnel & Dwell Bottleneck |
| `vw_cohort_retention_matrix.csv` | `130` | `cohort_month` × `month_offset` | Sheet 2: M0–M12 Cohort NRR/GRR Heatmap |
| `vw_rfm_segmentation.csv` | `331` | `account_id` (active `2025-12-01`) | Sheet 2: RFM Treemap & At-Risk Table |
| `vw_ae_rep_scorecard.csv` | `12` | `owner_rep_id` | Sheet 3: AE Win-Rate vs. Cycle Scorecard |
| `vw_account_churn_features.csv` | `9,156` | `billing_month` × `account_id` | Optional drill-down trend sparklines |
| `fact_monthly_mrr_summary.csv` | `72` | `billing_month` × `segment` | Sheet 2: Monthly MRR Bridge / NRR Trend |
| `fact_crm_deals.csv` | `2,400` | `deal_id` | Sheet 1/3: Loss Reason Breakdown & Drill-Down |
| `churn_scored_accounts.csv` | `331` | `account_id` (live `2025-12-01`) | Sheet 4: Critical/High SHAP Risk Watchlist |
| `competitive_benchmark.csv` | `5` | `vendor_name` | Sheet 4: Price-vs-Feature Positioning Matrix |

---

## 2. Import & Data Relationship Setup (Tableau Desktop Public Edition)

1. Open **Tableau Public** → **Connect → To a File → Text File**.
2. Load `fact_crm_deals.csv` first. Ensure **`loss_reason`** stays string (literal `"None"` is valid — do **not** replace with NULL).
3. Add **Relationships** (logical layer, not row-multiplying joins) as needed:
   - `vw_rfm_segmentation.csv` ↔ `churn_scored_accounts.csv` on **`account_id = account_id`** (1:1 live `2025-12-01` portfolio).
   - `fact_crm_deals.csv` ↔ `vw_ae_rep_scorecard.csv` on **`owner_rep_id = owner_rep_id`** (many:1 AE rollup).
   - Keep `vw_bitrix_funnel_conversion.csv`, `vw_cohort_retention_matrix.csv`, `fact_monthly_mrr_summary.csv`, and `competitive_benchmark.csv` as clean standalone data sources for their dedicated sheets (avoids unintended aggregation fan-out).
4. Set data types explicitly:
   - `billing_month`, `cohort_month`, `created_date` → **Date**.
   - `churn_prob`, `active_arr_usd`, `ending_mrr_usd`, `annual_price_per_seat_usd` → **Number (decimal)**.

---

## 3. Exact Calculated Fields (Mirroring `src/metrics.py`)

Create these calculated fields in the corresponding data source:

### Active ARR (`fact_monthly_mrr_summary.csv`)
```tableau
SUM([ending_mrr_usd]) * 12
```

### Period NRR % (`fact_monthly_mrr_summary.csv`)
```tableau
(SUM([starting_mrr_usd]) + SUM([expansion_mrr_usd]) - SUM([contraction_mrr_usd]) - SUM([churned_mrr_usd]))
/ NULLIF(SUM([starting_mrr_usd]), 0)
```
*(Format: Percentage, 1 decimal place — can exceed `100.0%`.)*

### Period GRR % — Capped ≤ 100% (`fact_monthly_mrr_summary.csv`)
```tableau
MIN(
  1.0,
  (SUM([starting_mrr_usd]) - SUM([contraction_mrr_usd]) - SUM([churned_mrr_usd]))
  / NULLIF(SUM([starting_mrr_usd]), 0)
)
```
*(Format: Percentage, 1 decimal place — strictly capped at `100.0%`.)*

### Win Rate % — Excluding Open Deals (`fact_crm_deals.csv`)
```tableau
SUM([closed_won]) / NULLIF(SUM([closed_won]) + SUM([closed_lost]), 0)
```

### Proposal Bottleneck Flag (`vw_bitrix_funnel_conversion.csv`)
```tableau
IF [stage_name] = "Proposal" AND [median_dwell_days] >= 18 THEN "Bottleneck (>18d)"
ELSE "Within SLA"
END
```

### Expected ARR at Risk (`churn_scored_accounts.csv`)
```tableau
[active_arr_usd] * [churn_prob]
```

### Dynamic Loss Reason Filter Label (`fact_crm_deals.csv`)
```tableau
IF [loss_reason] = "None" THEN "Won / Open (No Loss)" ELSE [loss_reason] END
```

---

## 4. 4-Sheet Interactive Dashboard Blueprint

Create a **Desktop (`1366 × 768` px)** or **Widescreen (`1600 × 900` px)** dashboard titled **`StratosB2B RevOps, Churn & Sales Intelligence`**:

1. **Sheet 1 — Bitrix24 Funnel & Proposal Dwell Bottleneck**
   - Source: `vw_bitrix_funnel_conversion.csv` (filter `segment = 'All'` default, expose Segment dropdown).
   - Visual: Side-by-side horizontal bar chart (`deals_reached` + `stage_conversion_pct` label) and vertical dwell bar chart (`median_dwell_days` colored by *Proposal Bottleneck Flag* + `18d` constant Reference Line).
2. **Sheet 2 — Cohort Retention (NRR %) Heatmap & RFM Treemap**
   - Source: `vw_cohort_retention_matrix.csv` (square heatmap: Rows = `cohort_month`, Cols = `month_offset`, Color = `AVG(nrr_pct)` diverging Red–Yellow–Green centered at `100`) paired with `vw_rfm_segmentation.csv` treemap (Size = `SUM(active_arr_usd)`, Color = `rfm_segment`).
3. **Sheet 3 — AE Rep Scorecard**
   - Source: `vw_ae_rep_scorecard.csv`.
   - Visual: Scatter plot (X = `avg_cycle_days`, Y = `win_rate_pct`, Size = `won_arr_usd`, Label = `owner_rep_name`) showing top-quartile reps (`Marcus Chen`, `Elena Rostova`) vs. coaching opportunities (`Lucas Novak`, `Ethan Morales`).
4. **Sheet 4 — SHAP Churn Watchlist & Competitive Quadrant**
   - Source: `churn_scored_accounts.csv` (sorted table filtered to `Critical` + `High` showing `account_name`, `active_arr_usd`, `churn_prob`, `top_driver_1..3`, `recommended_csm_action`) paired with `competitive_benchmark.csv` Price-vs-Feature scatter (`annual_price_per_seat_usd` vs. `feature_score`, Shape = `is_internal_benchmark`).

### Cross-Sheet Filter Actions
- **Dashboard → Actions → Add Action → Filter:**
  1. Selecting an **AE Rep** on Sheet 3 filters *Loss Reasons* tooltip/panel (`fact_crm_deals.csv`).
  2. Selecting an **RFM Segment** on Sheet 2 highlights matching accounts in the Sheet 4 *SHAP Watchlist* (`account_id`).
  3. Hover tooltips display exact human-readable SHAP drivers and sales battlecard notes.

---

## 5. Publishing Checklist
- Save workbook as **Tableau Public → Save to Tableau Public As...** (creates a free public URL for `README.md`).
- Add a clean subtitle footer: *`Snapshot: 2025-12-01 | Seed: 42 | Synthetic Case Study — StratosB2B Solutions`*.
- Verify zero truncated labels at `100%` browser zoom before embedding the live link.
