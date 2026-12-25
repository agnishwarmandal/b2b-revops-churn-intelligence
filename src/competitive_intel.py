"""Polite Competitive Intelligence Scraper & Pricing Positioning Benchmark.

Parses 4 archived semantic HTML5 pricing/feature snapshots in `data/competitor_snapshots/`
using BeautifulSoup4 (default `--mode offline` for 100% deterministic CI reproducibility),
with optional `--mode live` mode that checks `robots.txt`, applies polite headers, timeouts,
and rate limiting, and falls back gracefully to offline snapshots on any HTTP/network block.

Exports:
    - data/processed/competitive_benchmark.parquet
    - tableau/data/competitive_benchmark.csv
    - docs/assets/competitive_positioning.png (300 DPI)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.robotparser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.metrics import ANCHOR_MONTH  # noqa: E402

DEFAULT_SNAPSHOTS_DIR = _REPO_ROOT / "data" / "competitor_snapshots"
PROCESSED_DIR = _REPO_ROOT / "data" / "processed"
TABLEAU_DIR = _REPO_ROOT / "tableau" / "data"
ASSETS_DIR = _REPO_ROOT / "docs" / "assets"

EXPECTED_SNAPSHOTS: tuple[str, ...] = (
    "bitrix24_tier.html",
    "hubspot_revops.html",
    "pipedrive_scale.html",
    "zoho_crm_plus.html",
)

# Deterministic weighted feature rubric (sums to exactly 100)
FEATURE_WEIGHTS: dict[str, int] = {
    "workflow_automation": 15,
    "cpq_approvals": 15,
    "ai_churn_scoring": 16,
    "shap_explainability": 14,
    "sla_helpdesk": 12,
    "cohort_bi": 12,
    "api_webhooks": 8,
    "custom_roles": 8,
}
assert sum(FEATURE_WEIGHTS.values()) == 100, "Feature weights must sum to 100"

USER_AGENT = "StratosB2B-RevOps-Benchmark/1.0 (+https://example.org/bot-info; polite research)"
REQUEST_TIMEOUT_SEC = 10
POLITE_DELAY_SEC = 1.5

# Executive chart colors
NAVY = "#1B4965"
TEAL = "#2A9D8F"
BLUE = "#3D7EA6"
AMBER = "#E9C46A"
CORAL = "#D1495B"
SLATE = "#475569"
LIGHT_SLATE = "#CBD5E1"
DARK_TEXT = "#0F172A"
MUTED_TEXT = "#64748B"


def _parse_bool(raw: str | None, field_name: str, source_label: str) -> bool:
    if raw is None:
        raise ValueError(f"Missing boolean attribute for '{field_name}' in {source_label}")
    val = raw.strip().lower()
    if val == "true":
        return True
    if val == "false":
        return False
    raise ValueError(f"Invalid boolean '{raw}' for '{field_name}' in {source_label}")


def _compute_feature_score(flags: dict[str, bool]) -> int:
    return int(sum(weight for feat, weight in FEATURE_WEIGHTS.items() if flags.get(feat, False)))


def parse_snapshot_html(
    html_text: str,
    source_label: str,
    source_mode: str = "offline_snapshot",
) -> dict[str, Any]:
    """Parse one semantic competitor pricing HTML document via BeautifulSoup4."""
    soup = BeautifulSoup(html_text, "html.parser")
    card = soup.select_one("article.pricing-card")
    if card is None:
        raise ValueError(f"Malformed snapshot {source_label}: missing <article class='pricing-card'>")

    vendor_name = (card.get("data-vendor") or "").strip()
    plan_name = (card.get("data-plan") or "").strip()
    target_segment = (card.get("data-target-segment") or "").strip()
    snapshot_date = (card.get("data-snapshot-date") or ANCHOR_MONTH).strip()
    if not vendor_name or not plan_name or not target_segment:
        raise ValueError(f"Malformed snapshot {source_label}: missing required data-vendor/plan/segment attributes")

    def _get_float(field_key: str) -> float:
        el = card.select_one(f"[data-field='{field_key}']")
        if el is None or not el.get_text(strip=True):
            raise ValueError(f"Malformed snapshot {source_label}: missing data-field='{field_key}'")
        cleaned = el.get_text(strip=True).replace("$", "").replace(",", "")
        try:
            val = float(cleaned)
        except ValueError as exc:
            raise ValueError(f"Non-numeric '{cleaned}' for {field_key} in {source_label}") from exc
        if val <= 0.0:
            raise ValueError(f"Non-positive value {val} for {field_key} in {source_label}")
        return round(val, 2)

    monthly_price = _get_float("monthly_price")
    annual_price = _get_float("annual_price")
    min_seats = int(round(_get_float("min_seats")))

    flags: dict[str, bool] = {}
    for feat_key in FEATURE_WEIGHTS:
        li = card.select_one(f"li[data-feature='{feat_key}']")
        if li is None:
            raise ValueError(f"Malformed snapshot {source_label}: missing feature item '{feat_key}'")
        flags[feat_key] = _parse_bool(li.get("data-supported"), feat_key, source_label)

    note_el = card.select_one(".battlecard-note")
    if note_el is None or not note_el.get_text(strip=True):
        raise ValueError(f"Malformed snapshot {source_label}: missing .battlecard-note")
    battlecard_note = " ".join(note_el.get_text(strip=True).split())

    feature_score = _compute_feature_score(flags)
    value_index = round((feature_score / annual_price) * 100.0, 2)

    return {
        "vendor_name": vendor_name,
        "plan_name": plan_name,
        "is_internal_benchmark": False,
        "monthly_price_per_seat_usd": monthly_price,
        "annual_price_per_seat_usd": annual_price,
        "min_seats": min_seats,
        "has_workflow_automation": flags["workflow_automation"],
        "has_cpq_approvals": flags["cpq_approvals"],
        "has_ai_churn_scoring": flags["ai_churn_scoring"],
        "has_shap_explainability": flags["shap_explainability"],
        "has_sla_helpdesk": flags["sla_helpdesk"],
        "has_cohort_bi": flags["cohort_bi"],
        "has_api_webhooks": flags["api_webhooks"],
        "has_custom_roles": flags["custom_roles"],
        "feature_score": feature_score,
        "value_index": value_index,
        "target_segment": target_segment,
        "source_mode": source_mode,
        "snapshot_date": snapshot_date,
        "source_file_or_url": source_label,
        "sales_battlecard_note": battlecard_note,
    }


def _extract_live_url(html_text: str) -> str | None:
    soup = BeautifulSoup(html_text, "html.parser")
    card = soup.select_one("article.pricing-card")
    if card is None:
        return None
    url = card.get("data-live-url")
    return str(url).strip() if url else None


def _robots_allows(url: str) -> bool:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(robots_url)
    try:
        resp = requests.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SEC)
        if resp.status_code != 200:
            return False
        rp.parse(resp.text.splitlines())
        return rp.can_fetch(USER_AGENT, url)
    except requests.RequestException:
        return False


def _try_live_fetch(url: str) -> str | None:
    """Politely fetch live pricing page if allowed by robots.txt; return None on any error/block."""
    if not _robots_allows(url):
        print(f"[WARN] robots.txt disallows or unavailable for {url}; falling back to offline snapshot.")
        return None
    try:
        time.sleep(POLITE_DELAY_SEC)
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SEC)
        if resp.status_code in (403, 429) or resp.status_code != 200:
            print(f"[WARN] HTTP {resp.status_code} for {url}; falling back to offline snapshot.")
            return None
        return resp.text
    except requests.RequestException as exc:
        print(f"[WARN] Network error for {url} ({exc}); falling back to offline snapshot.")
        return None


def _build_internal_benchmark() -> dict[str, Any]:
    """Reference row for StratosB2B Solutions (To-Be RevOps Intelligence Suite)."""
    flags = {
        "workflow_automation": True,
        "cpq_approvals": True,
        "ai_churn_scoring": True,
        "shap_explainability": True,
        "sla_helpdesk": True,
        "cohort_bi": True,
        "api_webhooks": True,
        "custom_roles": True,
    }
    feature_score = _compute_feature_score(flags)
    annual_price = 89.00
    return {
        "vendor_name": "StratosB2B Solutions",
        "plan_name": "RevOps Intelligence Pro (Target)",
        "is_internal_benchmark": True,
        "monthly_price_per_seat_usd": 109.00,
        "annual_price_per_seat_usd": annual_price,
        "min_seats": 10,
        "has_workflow_automation": flags["workflow_automation"],
        "has_cpq_approvals": flags["cpq_approvals"],
        "has_ai_churn_scoring": flags["ai_churn_scoring"],
        "has_shap_explainability": flags["shap_explainability"],
        "has_sla_helpdesk": flags["sla_helpdesk"],
        "has_cohort_bi": flags["cohort_bi"],
        "has_api_webhooks": flags["api_webhooks"],
        "has_custom_roles": flags["custom_roles"],
        "feature_score": feature_score,
        "value_index": round((feature_score / annual_price) * 100.0, 2),
        "target_segment": "Mid-Market B2B SaaS",
        "source_mode": "internal_benchmark",
        "snapshot_date": ANCHOR_MONTH,
        "source_file_or_url": "internal_reference",
        "sales_battlecard_note": (
            "Unified target platform pairing automated CPQ approvals, DuckDB cohort NRR/GRR BI, "
            "and SHAP-explainable churn scoring at 41% lower annual seat price than HubSpot."
        ),
    }


def _plot_competitive_positioning(df: pd.DataFrame) -> Path:
    """Render 300-DPI Price-vs-Feature Value Quadrant scatter chart."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rivals = df[~df["is_internal_benchmark"]].copy()
    internal = df[df["is_internal_benchmark"]].copy()

    med_price = float(rivals["annual_price_per_seat_usd"].median())
    med_score = float(rivals["feature_score"].median())

    fig, ax = plt.subplots(figsize=(12.2, 6.4), dpi=300, facecolor="white")
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.10, right=0.95)

    x_min, x_max = 38.0, 174.0
    y_min, y_max = 15.0, 114.0
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # Subtle shaded High-Value Leader quadrant (lower/mid price, high feature score)
    ax.axvspan(x_min, med_price, ymin=(med_score - y_min) / (y_max - y_min), ymax=1.0, color="#E6F4F1", alpha=0.55, zorder=0)

    # Median crosshairs
    ax.axvline(med_price, color=LIGHT_SLATE, linestyle="--", linewidth=1.4, zorder=1)
    ax.axhline(med_score, color=LIGHT_SLATE, linestyle="--", linewidth=1.4, zorder=1)

    # Quadrant corner watermarks
    q_style = {"fontsize": 8.6, "fontweight": "bold", "alpha": 0.72}
    ax.text(x_min + 2.5, y_max - 4.0, "HIGH VALUE / CHALLENGERS", color=TEAL, ha="left", va="top", **q_style)
    ax.text(x_max - 2.5, y_max - 4.0, "PREMIUM ENTERPRISE", color=NAVY, ha="right", va="top", **q_style)
    ax.text(x_min + 2.5, y_min + 3.0, "BUDGET / BASIC CRM", color=MUTED_TEXT, ha="left", va="bottom", **q_style)
    ax.text(x_max - 2.5, y_min + 3.0, "OVERPRICED / GAPS", color=CORAL, ha="right", va="bottom", **q_style)

    # Plot competitors (bubble size scaled softly by value_index)
    rival_colors = {
        "Bitrix24": CORAL,
        "HubSpot": NAVY,
        "Pipedrive": "#64748B",
        "Zoho CRM Plus": BLUE,
    }
    for row in rivals.itertuples(index=False):
        color = rival_colors.get(row.vendor_name, SLATE)
        size = max(240.0, float(row.value_index) * 4.2)
        ax.scatter(
            row.annual_price_per_seat_usd,
            row.feature_score,
            s=size,
            color=color,
            edgecolors="white",
            linewidth=2.0,
            alpha=0.92,
            zorder=4,
        )

    # Plot StratosB2B internal benchmark with star/highlight ring
    for row in internal.itertuples(index=False):
        ax.scatter(
            row.annual_price_per_seat_usd,
            row.feature_score,
            s=560,
            color=TEAL,
            edgecolors=NAVY,
            linewidth=2.4,
            marker="*",
            zorder=5,
            label="StratosB2B (Internal Benchmark)",
        )

    # Hand-tuned non-overlapping label offsets (points)
    offsets: dict[str, tuple[float, float, str]] = {
        "StratosB2B Solutions": (16, -2, "left"),
        "HubSpot": (-14, -22, "right"),
        "Zoho CRM Plus": (14, 12, "left"),
        "Bitrix24": (14, -14, "left"),
        "Pipedrive": (14, -2, "left"),
    }
    for row in df.itertuples(index=False):
        dx, dy, ha = offsets.get(row.vendor_name, (12, 8, "left"))
        title = (
            f"{row.vendor_name}\n"
            f"${row.annual_price_per_seat_usd:.0f}/seat/mo  ·  Score {row.feature_score}/100  ·  ValIdx {row.value_index:.0f}"
        )
        txt_color = TEAL if row.is_internal_benchmark else (CORAL if row.vendor_name == "Bitrix24" else DARK_TEXT)
        ax.annotate(
            title,
            xy=(row.annual_price_per_seat_usd, row.feature_score),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.6,
            fontweight="bold" if row.is_internal_benchmark else "normal",
            color=txt_color,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": TEAL if row.is_internal_benchmark else LIGHT_SLATE,
                "alpha": 0.94,
                "linewidth": 1.4 if row.is_internal_benchmark else 0.9,
            },
            arrowprops={"arrowstyle": "-", "color": LIGHT_SLATE, "lw": 0.9} if not row.is_internal_benchmark else {
                "arrowstyle": "-", "color": TEAL, "lw": 1.1
            },
            zorder=6,
        )

    ax.set_xlabel("Annualized Price per Seat ($ USD / Month, Billed Annually)", fontsize=10.2, fontweight="bold", color=SLATE, labelpad=8)
    ax.set_ylabel("Weighted RevOps Feature Score (0–100)", fontsize=10.2, fontweight="bold", color=SLATE, labelpad=8)
    ax.grid(True, linestyle=":", alpha=0.45, color=LIGHT_SLATE, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(LIGHT_SLATE)
    ax.spines["bottom"].set_color(LIGHT_SLATE)

    fig.suptitle(
        "Competitive Pricing & RevOps Feature Positioning Matrix",
        fontsize=15,
        fontweight="bold",
        color=NAVY,
        y=0.945,
    )
    fig.text(
        0.5,
        0.878,
        f"4 parsed competitor snapshots vs. StratosB2B target benchmark  |  "
        f"Rival Medians: ${med_price:.0f}/seat & Score {med_score:.0f}/100  |  Bubble size = Value Index",
        ha="center",
        fontsize=10,
        color=MUTED_TEXT,
    )
    fig.text(
        0.95,
        0.025,
        "Source: BeautifulSoup4 parsed HTML snapshots (offline deterministic mode) | Anchor: 2025-12-01",
        ha="right",
        fontsize=7.8,
        color=MUTED_TEXT,
    )

    out_path = ASSETS_DIR / "competitive_positioning.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse competitor HTML snapshots into benchmark matrix.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline", help="Scraping mode.")
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=DEFAULT_SNAPSHOTS_DIR,
        help="Directory holding the 4 competitor HTML snapshots.",
    )
    args = parser.parse_args()

    snap_dir: Path = args.snapshots_dir
    rows: list[dict[str, Any]] = []

    for fname in EXPECTED_SNAPSHOTS:
        fpath = snap_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required snapshot file: {fpath}")
        local_html = fpath.read_text(encoding="utf-8")

        if args.mode == "live":
            live_url = _extract_live_url(local_html)
            live_html = _try_live_fetch(live_url) if live_url else None
            if live_html is not None:
                try:
                    rows.append(parse_snapshot_html(live_html, str(live_url), source_mode="live_http"))
                    continue
                except ValueError as exc:
                    print(f"[WARN] Live HTML structure differed for {live_url} ({exc}); using offline snapshot.")

        rel_label = f"data/competitor_snapshots/{fname}"
        rows.append(parse_snapshot_html(local_html, rel_label, source_mode="offline_snapshot"))

    rows.append(_build_internal_benchmark())

    df = pd.DataFrame(rows).sort_values(
        ["is_internal_benchmark", "value_index", "vendor_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    # Validate output schema invariants
    assert (df["is_internal_benchmark"] == False).sum() == 4, "Expected exactly 4 scraped competitors"  # noqa: E712
    assert (df["is_internal_benchmark"] == True).sum() == 1, "Expected exactly 1 internal benchmark row"  # noqa: E712
    assert (df["monthly_price_per_seat_usd"] > 0).all() and (df["annual_price_per_seat_usd"] > 0).all()
    assert df["feature_score"].between(0, 100).all()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLEAU_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_DIR / "competitive_benchmark.parquet", index=False)
    df.to_csv(TABLEAU_DIR / "competitive_benchmark.csv", index=False, encoding="utf-8", lineterminator="\n")

    chart_path = _plot_competitive_positioning(df)

    print(f"=== COMPETITIVE BENCHMARK ({args.mode.upper()} MODE) ===")
    cols_show = [
        "vendor_name",
        "plan_name",
        "is_internal_benchmark",
        "monthly_price_per_seat_usd",
        "annual_price_per_seat_usd",
        "feature_score",
        "value_index",
        "source_mode",
    ]
    print(df[cols_show].to_string(index=False))
    print(f"\nChart saved: {chart_path.relative_to(_REPO_ROOT)} ({chart_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
