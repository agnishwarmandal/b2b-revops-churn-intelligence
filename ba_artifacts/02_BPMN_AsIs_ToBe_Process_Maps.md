# BPMN 2.0 As-Is vs. To-Be Process Maps & Bottleneck Impact

| Document Control | Value |
| :--- | :--- |
| **Document ID** | `BPMN-REVOPS-2025-02` |
| **Linked BRD** | [01_BRD_RevOps_Churn_Platform.md](01_BRD_RevOps_Churn_Platform.md) (`FR-01..FR-15`) |
| **Data Anchor** | `2025-12-01` (`seed=42`, `2,400` CRM deals, `331` active accounts) |

---

## 1. As-Is Process Map (Manual Approvals & Reactive Churn)

*Key bottlenecks highlighted: ad-hoc email discount/legal reviews stall Bitrix24 deals for **`22.0 days` median** (`43.5%` `Proposal → Negotiation` conversion; `57.7%` of Proposal losses due to `Price/Discount Delay`), while CSMs engage only **after** cancellation notices arrive.*

```mermaid
flowchart LR
    subgraph SR["Sales Rep"]
        A1["Create Deal in Bitrix24 (Lead to SQL)"]
        A2["Draft Custom Proposal & Ad-Hoc Discount"]
        A3["Wait on Email Approval (No SLA Timer)"]
        A4["Follow Up Stalled Prospect"]
    end

    subgraph DL["Deal Desk & Legal"]
        B1["Manual Email Legal & Pricing Review"]
        B2{"Discount Approved?"}
        B3["Ad-Hoc Redline Back-and-Forth (22d Median)"]
    end

    subgraph RB["RevOps & BI"]
        C1["Static Monthly Spreadsheet Rollup"]
        C2["No Automated Funnel or Churn Alerts"]
    end

    subgraph CS["Customer Success"]
        D1["Unaware of SLA Breaches & Usage Drops"]
        D2["Receive Cancellation Notice (Reactive)"]
        D3["Late Save Attempt (Low Recovery)"]
    end

    subgraph EX["Executive Sponsor"]
        E1["Quarterly Post-Mortem on Missed ARR"]
    end

    A1 --> A2
    A2 --> B1
    B1 --> B2
    B2 -- "No / Revise" --> B3
    B3 --> B1
    B2 -- "Yes (Delayed)" --> A3
    A3 --> A4
    A4 --> C1
    C1 --> C2
    C2 --> E1
    D1 --> D2
    D2 --> D3
    D3 --> E1
```

---

## 2. To-Be Process Map (Automated Guardrails & SHAP Proactive Save)

*Target state: pre-approved discount tiers + 48-hour Deal Desk SLA slash Proposal dwell toward **`<= 14 days`**, while weekly DuckDB + XGBoost/SHAP risk scoring flags Critical/High accounts **60 days ahead of churn** with concrete top-3 risk drivers and tiered CSM playbooks.*

```mermaid
flowchart LR
    subgraph SR["Sales Rep"]
        T1["Qualify Deal with Live Competitive Battlecard"]
        T2["Generate Standard Proposal & Select Discount Tier"]
        T3["Negotiate & Close (No Approval Lag)"]
    end

    subgraph DL["Deal Desk & Legal"]
        U1{"Discount <= 10%?"}
        U2["48h Automated Deal Desk & Legal SLA Queue"]
        U3["Escalate > 20% Discount with Margin Check"]
    end

    subgraph RB["RevOps & BI"]
        V1["Nightly DuckDB Views (Funnel, Cohort, RFM, AE)"]
        V2["Weekly XGBoost + SHAP Risk Scoring (Top-3 Drivers)"]
        V3["Publish 5-Tab Streamlit Hub & 6-Slide PDF Deck"]
    end

    subgraph CS["Customer Success"]
        W1{"Risk Tier Check"}
        W2["Exec Sponsor Escalation (Critical / Ent High)"]
        W3["SLA Recovery Call or Adoption Workshop"]
        W4["Standard QBR (Low Risk)"]
    end

    subgraph EX["Executive Sponsor"]
        X1["Review Live NRR, Pipeline SLA & Retention ROI"]
        X2["Sponsor Strategic Renewal Saves"]
    end

    T1 --> T2
    T2 --> U1
    U1 -- "Yes (Auto-Approve)" --> T3
    U1 -- "No (11-20%)" --> U2
    U1 -- "No (> 20%)" --> U3
    U2 --> T3
    U3 --> T3
    T3 --> V1
    V1 --> V2
    V1 --> V3
    V2 --> W1
    W1 -- "Critical (>= 60%)" --> W2
    W1 -- "High / Med (35-59%)" --> W3
    W1 -- "Low (< 15%)" --> W4
    W2 --> X2
    V3 --> X1
    X2 --> X1
```

---

## 3. Quantified As-Is → To-Be Cycle-Time & Conversion-Lift Bridge

| Process Metric | As-Is Baseline (`2025-12-01`) | To-Be Target (90-Day Rollout) | Expected Operational Impact |
| :--- | :---: | :---: | :--- |
| **Median `Proposal` Dwell Time** | `22.0 days` | **`<= 14.0 days`** | `-8.0 days` (`-36%` cycle compression in bottleneck stage) |
| **Deal Desk Approval SLA** | Unbounded (email) | **`48 hours` (auto-escalate)** | Eliminates silent queue stalls; auto-approves `<= 10%` discounts |
| **`Proposal → Negotiation` Conv. %** | `43.5%` | **`>= 54.0%`** | `+10.5 pp` lift (`~110` incremental deals advancing per 24 mo) |
| **Proposal Loss Rate: `Price/Discount Delay`** | `57.7%` (`330 / 572`) | **`<= 32.0%`** | Structured competitive battlecards replace ad-hoc discounting |
| **Churn Detection Lead Time** | `0 days` (post-notice) | **`60 days` proactive** | `XGBoost` `6.65×` Top-Decile Lift focuses CSMs on top 26 accounts |
| **Explainability of Risk Alerts** | None (gut feel) | **Top-3 SHAP drivers/acct** | Immediate root-cause action (`SLA`, `Usage`, `NPS`) on every call |
| **Portfolio Visibility Cadence** | Monthly spreadsheet | **Real-time Streamlit + PDF** | Zero-cost single source of truth (`src/metrics.py`) |
| **AE Win-Rate Spread (Top-Q vs Bot-Q)** | `22.9 pp` (`26.1%` vs `3.1%`) | **`<= 14.0 pp`** | Rep coaching scorecard benchmarks median Proposal dwell (`19d` vs `26d`) |
