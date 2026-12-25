-- =============================================================================
-- StratosB2B Solutions — Analytical RevOps SQL Layer (DuckDB / ANSI SQL)
-- Anchor Date: 2025-12-01 (no CURRENT_DATE / date.today() calls)
-- Leakage Guarantee: Strictly backward-looking window frames only (zero FOLLOWING)
-- Views:
--   1. vw_bitrix_funnel_conversion
--   2. vw_cohort_retention_matrix
--   3. vw_rfm_segmentation
--   4. vw_ae_rep_scorecard
--   5. vw_account_churn_features
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Bitrix24 6-Stage Funnel Conversion & Dwell Bottleneck
--    Grain: segment ('All', 'Starter', 'Growth', 'Enterprise') x stage_order (1..6)
--    Note: Closed Won stage_dwell is NULL so stage-dwell bars remain apples-to-apples.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_bitrix_funnel_conversion AS
WITH deals_with_rollup AS (
    SELECT
        'All' AS segment,
        deal_value_arr_usd,
        reached_lead,
        reached_mql,
        reached_sql,
        reached_proposal,
        reached_negotiation,
        closed_won,
        days_in_lead,
        days_in_mql,
        days_in_sql,
        days_in_proposal,
        days_in_negotiation
    FROM fact_crm_deals
    UNION ALL
    SELECT
        segment,
        deal_value_arr_usd,
        reached_lead,
        reached_mql,
        reached_sql,
        reached_proposal,
        reached_negotiation,
        closed_won,
        days_in_lead,
        days_in_mql,
        days_in_sql,
        days_in_proposal,
        days_in_negotiation
    FROM fact_crm_deals
),
stage_counts AS (
    SELECT
        segment,
        1 AS stage_order,
        'Lead' AS stage_name,
        COUNT(*) FILTER (WHERE reached_lead = 1) AS deals_reached,
        AVG(days_in_lead) FILTER (WHERE reached_lead = 1) AS avg_dwell_days,
        MEDIAN(days_in_lead) FILTER (WHERE reached_lead = 1) AS median_dwell_days,
        COALESCE(SUM(deal_value_arr_usd) FILTER (WHERE reached_lead = 1), 0.0) AS total_arr_value_usd
    FROM deals_with_rollup
    GROUP BY segment

    UNION ALL

    SELECT
        segment,
        2 AS stage_order,
        'MQL' AS stage_name,
        COUNT(*) FILTER (WHERE reached_mql = 1) AS deals_reached,
        AVG(days_in_mql) FILTER (WHERE reached_mql = 1) AS avg_dwell_days,
        MEDIAN(days_in_mql) FILTER (WHERE reached_mql = 1) AS median_dwell_days,
        COALESCE(SUM(deal_value_arr_usd) FILTER (WHERE reached_mql = 1), 0.0) AS total_arr_value_usd
    FROM deals_with_rollup
    GROUP BY segment

    UNION ALL

    SELECT
        segment,
        3 AS stage_order,
        'SQL' AS stage_name,
        COUNT(*) FILTER (WHERE reached_sql = 1) AS deals_reached,
        AVG(days_in_sql) FILTER (WHERE reached_sql = 1) AS avg_dwell_days,
        MEDIAN(days_in_sql) FILTER (WHERE reached_sql = 1) AS median_dwell_days,
        COALESCE(SUM(deal_value_arr_usd) FILTER (WHERE reached_sql = 1), 0.0) AS total_arr_value_usd
    FROM deals_with_rollup
    GROUP BY segment

    UNION ALL

    SELECT
        segment,
        4 AS stage_order,
        'Proposal' AS stage_name,
        COUNT(*) FILTER (WHERE reached_proposal = 1) AS deals_reached,
        AVG(days_in_proposal) FILTER (WHERE reached_proposal = 1) AS avg_dwell_days,
        MEDIAN(days_in_proposal) FILTER (WHERE reached_proposal = 1) AS median_dwell_days,
        COALESCE(SUM(deal_value_arr_usd) FILTER (WHERE reached_proposal = 1), 0.0) AS total_arr_value_usd
    FROM deals_with_rollup
    GROUP BY segment

    UNION ALL

    SELECT
        segment,
        5 AS stage_order,
        'Negotiation' AS stage_name,
        COUNT(*) FILTER (WHERE reached_negotiation = 1) AS deals_reached,
        AVG(days_in_negotiation) FILTER (WHERE reached_negotiation = 1) AS avg_dwell_days,
        MEDIAN(days_in_negotiation) FILTER (WHERE reached_negotiation = 1) AS median_dwell_days,
        COALESCE(SUM(deal_value_arr_usd) FILTER (WHERE reached_negotiation = 1), 0.0) AS total_arr_value_usd
    FROM deals_with_rollup
    GROUP BY segment

    UNION ALL

    SELECT
        segment,
        6 AS stage_order,
        'Closed Won' AS stage_name,
        COUNT(*) FILTER (WHERE closed_won = 1) AS deals_reached,
        CAST(NULL AS DOUBLE) AS avg_dwell_days,
        CAST(NULL AS DOUBLE) AS median_dwell_days,
        COALESCE(SUM(deal_value_arr_usd) FILTER (WHERE closed_won = 1), 0.0) AS total_arr_value_usd
    FROM deals_with_rollup
    GROUP BY segment
),
with_lags AS (
    SELECT
        segment,
        stage_order,
        stage_name,
        deals_reached,
        LAG(deals_reached, 1) OVER (PARTITION BY segment ORDER BY stage_order) AS prev_deals,
        FIRST_VALUE(deals_reached) OVER (
            PARTITION BY segment ORDER BY stage_order
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS lead_deals,
        avg_dwell_days,
        median_dwell_days,
        total_arr_value_usd
    FROM stage_counts
)
SELECT
    segment,
    stage_order,
    stage_name,
    deals_reached,
    CASE
        WHEN stage_order = 1 THEN 100.0
        ELSE ROUND(deals_reached * 100.0 / NULLIF(prev_deals, 0), 4)
    END AS stage_conversion_pct,
    ROUND(deals_reached * 100.0 / NULLIF(lead_deals, 0), 4) AS cumulative_conversion_pct,
    ROUND(avg_dwell_days, 2) AS avg_dwell_days,
    ROUND(median_dwell_days, 2) AS median_dwell_days,
    ROUND(total_arr_value_usd, 2) AS total_arr_value_usd
FROM with_lags
ORDER BY
    CASE segment
        WHEN 'All' THEN 0
        WHEN 'Enterprise' THEN 1
        WHEN 'Growth' THEN 2
        WHEN 'Starter' THEN 3
        ELSE 4
    END,
    stage_order;


-- -----------------------------------------------------------------------------
-- 2. Monthly Cohort Retention Matrix (M0..M12: Logo Retention %, NRR %, GRR %)
--    GRR is strictly capped <= 100.0 via per-account LEAST(ending_mrr, initial_mrr).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_cohort_retention_matrix AS
WITH cohort_base AS (
    SELECT
        signup_month AS cohort_month,
        COUNT(*) AS cohort_accounts,
        SUM(initial_mrr_usd) AS cohort_initial_mrr_usd
    FROM dim_account
    GROUP BY signup_month
),
offsets AS (
    SELECT UNNEST(RANGE(0, 13)) AS month_offset
),
cohort_spine AS (
    SELECT
        cb.cohort_month,
        o.month_offset,
        cb.cohort_accounts,
        cb.cohort_initial_mrr_usd
    FROM cohort_base cb
    CROSS JOIN offsets o
    WHERE (cb.cohort_month + (o.month_offset * INTERVAL '1 month'))::DATE <= DATE '2025-12-01'
),
active_by_offset AS (
    SELECT
        a.signup_month AS cohort_month,
        DATEDIFF('month', a.signup_month, m.billing_month) AS month_offset,
        COUNT(*) FILTER (WHERE m.ending_mrr_usd > 0) AS active_accounts,
        SUM(m.ending_mrr_usd) AS ending_mrr_usd,
        SUM(LEAST(m.ending_mrr_usd, a.initial_mrr_usd)) AS capped_ending_mrr_usd
    FROM dim_account a
    INNER JOIN fact_monthly_mrr m
        ON a.account_id = m.account_id
    WHERE DATEDIFF('month', a.signup_month, m.billing_month) BETWEEN 0 AND 12
    GROUP BY a.signup_month, DATEDIFF('month', a.signup_month, m.billing_month)
)
SELECT
    cs.cohort_month,
    cs.month_offset,
    cs.cohort_accounts,
    COALESCE(abo.active_accounts, 0) AS active_accounts,
    ROUND(COALESCE(abo.active_accounts, 0) * 100.0 / NULLIF(cs.cohort_accounts, 0), 4) AS logo_retention_pct,
    ROUND(cs.cohort_initial_mrr_usd, 2) AS cohort_initial_mrr_usd,
    ROUND(COALESCE(abo.ending_mrr_usd, 0.0), 2) AS ending_mrr_usd,
    ROUND(COALESCE(abo.ending_mrr_usd, 0.0) * 100.0 / NULLIF(cs.cohort_initial_mrr_usd, 0), 4) AS nrr_pct,
    ROUND(
        LEAST(
            COALESCE(abo.capped_ending_mrr_usd, 0.0) * 100.0 / NULLIF(cs.cohort_initial_mrr_usd, 0),
            100.0
        ),
        4
    ) AS grr_pct
FROM cohort_spine cs
LEFT JOIN active_by_offset abo
    ON cs.cohort_month = abo.cohort_month
   AND cs.month_offset = abo.month_offset
ORDER BY cs.cohort_month, cs.month_offset;


-- -----------------------------------------------------------------------------
-- 3. RFM Segmentation (Active Portfolio as of 2025-12-01, Deterministic NTILE(5))
--    R = engagement-health recency index (higher = fresher/healthier engagement)
--    F = login frequency + adoption breadth index
--    M = active ARR (ending_mrr_usd * 12)
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_rfm_segmentation AS
WITH tickets_monthly AS (
    SELECT
        account_id,
        created_month AS billing_month,
        SUM(CASE WHEN sla_breached THEN 1 ELSE 0 END) AS sla_breaches_t
    FROM fact_support_tickets
    GROUP BY account_id, created_month
),
mrr_enriched AS (
    SELECT
        m.billing_month,
        m.account_id,
        m.ending_mrr_usd,
        m.active_users_pct,
        m.active_users_pct - LAG(m.active_users_pct, 1) OVER (
            PARTITION BY m.account_id ORDER BY m.billing_month
        ) AS usage_mom_delta,
        m.feature_adoption_score,
        m.nps_score,
        m.login_frequency_weekly,
        SUM(COALESCE(tm.sla_breaches_t, 0)) OVER (
            PARTITION BY m.account_id ORDER BY m.billing_month
            ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
        ) AS sla_breaches_60d
    FROM fact_monthly_mrr m
    LEFT JOIN tickets_monthly tm
        ON m.account_id = tm.account_id
       AND m.billing_month = tm.billing_month
),
live_base AS (
    SELECT
        e.account_id,
        a.account_name,
        a.segment,
        a.industry,
        a.region,
        e.ending_mrr_usd * 12.0 AS active_arr_usd,
        (
            e.active_users_pct * 0.55
            + (e.nps_score * 10.0) * 0.30
            - e.sla_breaches_60d * 12.0
            + COALESCE(e.usage_mom_delta, 0.0) * 0.40
        ) AS recency_metric,
        (
            e.login_frequency_weekly * 0.70
            + (e.feature_adoption_score / 20.0) * 0.30
        ) AS frequency_metric,
        e.ending_mrr_usd * 12.0 AS monetary_metric
    FROM mrr_enriched e
    INNER JOIN dim_account a
        ON e.account_id = a.account_id
    WHERE e.billing_month = DATE '2025-12-01'
      AND e.ending_mrr_usd > 0
),
scored AS (
    SELECT
        account_id,
        account_name,
        segment,
        industry,
        region,
        active_arr_usd,
        recency_metric,
        frequency_metric,
        monetary_metric,
        NTILE(5) OVER (ORDER BY recency_metric ASC, account_id ASC) AS r_score,
        NTILE(5) OVER (ORDER BY frequency_metric ASC, account_id ASC) AS f_score,
        NTILE(5) OVER (ORDER BY monetary_metric ASC, account_id ASC) AS m_score,
        PERCENT_RANK() OVER (ORDER BY active_arr_usd ASC, account_id ASC) * 100.0 AS arr_percentile
    FROM live_base
)
SELECT
    account_id,
    account_name,
    segment,
    industry,
    region,
    ROUND(active_arr_usd, 2) AS active_arr_usd,
    ROUND(recency_metric, 2) AS recency_metric,
    ROUND(frequency_metric, 2) AS frequency_metric,
    ROUND(monetary_metric, 2) AS monetary_metric,
    r_score,
    f_score,
    m_score,
    ROUND((r_score + f_score + m_score) / 3.0, 2) AS rfm_composite_score,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
        WHEN m_score >= 4 AND (r_score <= 2 OR f_score <= 2) THEN 'At-Risk High-Value'
        WHEN r_score >= 3 AND f_score >= 3 AND m_score >= 3 THEN 'Loyal'
        WHEN r_score >= 4 AND m_score <= 3 THEN 'Potential Loyalists'
        WHEN r_score <= 2 AND m_score <= 2 THEN 'Dormant / Low-Value'
        ELSE 'Need Attention'
    END AS rfm_segment,
    ROUND(arr_percentile, 2) AS arr_percentile
FROM scored
ORDER BY active_arr_usd DESC, account_id ASC;


-- -----------------------------------------------------------------------------
-- 4. Account Executive (AE) Rep Scorecard (12 AEs)
--    Open-deal probabilities: Lead=5%, MQL=15%, SQL=30%, Proposal=50%, Negotiation=75%
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_ae_rep_scorecard AS
WITH rep_agg AS (
    SELECT
        owner_rep_id,
        owner_rep_name,
        COUNT(*) AS deals_worked,
        SUM(closed_won) AS closed_won,
        SUM(closed_lost) AS closed_lost,
        COUNT(*) FILTER (WHERE closed_won = 0 AND closed_lost = 0) AS open_deals,
        COALESCE(SUM(deal_value_arr_usd) FILTER (WHERE closed_won = 1), 0.0) AS won_arr_usd,
        AVG(deal_value_arr_usd) FILTER (WHERE closed_won = 1) AS avg_deal_arr_usd,
        AVG(total_cycle_days) FILTER (WHERE closed_won = 1) AS avg_cycle_days,
        MEDIAN(days_in_proposal) FILTER (WHERE reached_proposal = 1) AS median_proposal_dwell_days,
        COALESCE(
            SUM(
                deal_value_arr_usd * CASE current_stage
                    WHEN 'Lead' THEN 0.05
                    WHEN 'MQL' THEN 0.15
                    WHEN 'SQL' THEN 0.30
                    WHEN 'Proposal' THEN 0.50
                    WHEN 'Negotiation' THEN 0.75
                    ELSE 0.0
                END
            ) FILTER (WHERE closed_won = 0 AND closed_lost = 0),
            0.0
        ) AS weighted_pipeline_usd
    FROM fact_crm_deals
    GROUP BY owner_rep_id, owner_rep_name
),
with_rate AS (
    SELECT
        owner_rep_id,
        owner_rep_name,
        deals_worked,
        closed_won,
        closed_lost,
        open_deals,
        closed_won * 100.0 / NULLIF(closed_won + closed_lost, 0) AS win_rate_pct_raw,
        won_arr_usd,
        avg_deal_arr_usd,
        avg_cycle_days,
        median_proposal_dwell_days,
        weighted_pipeline_usd
    FROM rep_agg
)
SELECT
    owner_rep_id,
    owner_rep_name,
    deals_worked,
    closed_won,
    closed_lost,
    open_deals,
    ROUND(win_rate_pct_raw, 4) AS win_rate_pct,
    ROUND(won_arr_usd, 2) AS won_arr_usd,
    ROUND(avg_deal_arr_usd, 2) AS avg_deal_arr_usd,
    ROUND(avg_cycle_days, 2) AS avg_cycle_days,
    ROUND(median_proposal_dwell_days, 2) AS median_proposal_dwell_days,
    ROUND(weighted_pipeline_usd, 2) AS weighted_pipeline_usd,
    ROUND(PERCENT_RANK() OVER (ORDER BY win_rate_pct_raw ASC, owner_rep_id ASC) * 100.0, 2) AS win_rate_pct_rank
FROM with_rate
ORDER BY win_rate_pct_raw DESC, owner_rep_id ASC;


-- -----------------------------------------------------------------------------
-- 5. Leakage-Free Point-in-Time Account Churn Features
--    Strictly <= t features on active account-months (is_churned_this_month = 0).
--    11 features + metadata + target churn_next_60d (NULL for 2025-11 & 2025-12).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_account_churn_features AS
WITH tickets_monthly AS (
    SELECT
        account_id,
        created_month AS billing_month,
        COUNT(*) AS tickets_t,
        SUM(CASE WHEN sla_breached THEN 1 ELSE 0 END) AS sla_breaches_t,
        SUM(CAST(csat_score AS DOUBLE)) AS csat_sum_t,
        COUNT(csat_score) AS csat_cnt_t
    FROM fact_support_tickets
    GROUP BY account_id, created_month
),
joined_panel AS (
    SELECT
        m.billing_month,
        m.account_id,
        a.account_name,
        m.ending_mrr_usd,
        a.industry,
        m.is_churned_this_month,
        m.active_users_pct AS active_users_pct_t,
        m.active_users_pct - LAG(m.active_users_pct, 1) OVER (
            PARTITION BY m.account_id ORDER BY m.billing_month
        ) AS usage_mom_delta,
        (
            m.active_users_pct - LAG(m.active_users_pct, 2) OVER (
                PARTITION BY m.account_id ORDER BY m.billing_month
            )
        ) / 2.0 AS usage_3m_slope,
        SUM(COALESCE(tm.sla_breaches_t, 0)) OVER (
            PARTITION BY m.account_id ORDER BY m.billing_month
            ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
        ) AS sla_breaches_60d,
        SUM(COALESCE(tm.tickets_t, 0)) OVER (
            PARTITION BY m.account_id ORDER BY m.billing_month
            ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
        ) AS tickets_60d,
        SUM(COALESCE(tm.csat_sum_t, 0.0)) OVER (
            PARTITION BY m.account_id ORDER BY m.billing_month
            ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
        ) / NULLIF(
            SUM(COALESCE(tm.csat_cnt_t, 0)) OVER (
                PARTITION BY m.account_id ORDER BY m.billing_month
                ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
            ),
            0
        ) AS avg_csat_60d,
        m.nps_score AS nps_score_t,
        m.ending_mrr_usd - LAG(m.ending_mrr_usd, 1) OVER (
            PARTITION BY m.account_id ORDER BY m.billing_month
        ) AS mrr_mom_delta,
        DATEDIFF('month', a.signup_month, m.billing_month) AS tenure_months,
        a.segment,
        a.region,
        m.churn_next_60d
    FROM fact_monthly_mrr m
    INNER JOIN dim_account a
        ON m.account_id = a.account_id
    LEFT JOIN tickets_monthly tm
        ON m.account_id = tm.account_id
       AND m.billing_month = tm.billing_month
)
SELECT
    billing_month,
    account_id,
    account_name,
    ROUND(ending_mrr_usd, 2) AS ending_mrr_usd,
    industry,
    ROUND(active_users_pct_t, 2) AS active_users_pct_t,
    ROUND(usage_mom_delta, 2) AS usage_mom_delta,
    ROUND(usage_3m_slope, 2) AS usage_3m_slope,
    CAST(sla_breaches_60d AS INTEGER) AS sla_breaches_60d,
    CAST(tickets_60d AS INTEGER) AS tickets_60d,
    ROUND(avg_csat_60d, 2) AS avg_csat_60d,
    nps_score_t,
    ROUND(mrr_mom_delta, 2) AS mrr_mom_delta,
    tenure_months,
    segment,
    region,
    churn_next_60d
FROM joined_panel
WHERE is_churned_this_month = 0
ORDER BY billing_month, account_id;
