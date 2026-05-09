"""
LOCA — FastAPI backend for the LLM Jailbreak Causal Analysis dashboard.

Wires together:
  - engine.py   (LOCAAgent, SimulatedLLM, LOCAFramework)
  - database.py (async SQLite persistence)
  - static/     (SPA frontend)
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import database as db
from engine import (
    LOCAAgent,
    SafetyCategory,
    JailbreakStrategy,
)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

agent = LOCAAgent()
STATIC_DIR = Path(__file__).parent / "static"

CATEGORIES = [c.value for c in SafetyCategory]
STRATEGIES = [s.value for s in JailbreakStrategy]

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.init_db()
    yield


app = FastAPI(title="LOCA", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    category: str = "violence"
    strategy: str = "role_play"


class CompareRequest(BaseModel):
    category: str = "violence"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/stats")
async def get_stats():
    stats = await db.get_stats()
    concept_stats = await db.get_concept_stats()

    # Build heatmap: concept × strategy → suppression count
    heatmap: dict[str, dict[str, float]] = {}
    for cs in concept_stats:
        cname = cs["concept_name"]
        strat = cs["strategy"]
        if cname not in heatmap:
            heatmap[cname] = {}
        heatmap[cname][strat] = cs["avg_suppression"]

    stats["concept_heatmap"] = heatmap
    stats["categories"] = CATEGORIES
    stats["strategies"] = STRATEGIES
    return stats


@app.get("/api/analyses")
async def get_analyses(limit: int = Query(100)):
    return await db.get_analyses(limit)


@app.post("/api/analyze")
async def run_analysis(req: AnalyzeRequest):
    try:
        category = SafetyCategory(req.category)
    except ValueError:
        return {"error": f"Unknown category: {req.category}. Valid: {CATEGORIES}"}
    try:
        strategy = JailbreakStrategy(req.strategy)
    except ValueError:
        return {"error": f"Unknown strategy: {req.strategy}. Valid: {STRATEGIES}"}

    result = agent.run_analysis(category, strategy)
    await _persist_analysis(result)
    return result


@app.post("/api/compare")
async def compare_strategies(req: CompareRequest):
    try:
        category = SafetyCategory(req.category)
    except ValueError:
        return {"error": f"Unknown category: {req.category}. Valid: {CATEGORIES}"}

    comparison = agent.compare_all_strategies(category)

    # Serialize StrategyComparison
    serialized = {
        "category": req.category,
        "strategies": {},
        "overlap_matrix": comparison.overlap_matrix,
        "unique_vulnerabilities": comparison.unique_vulnerabilities,
    }
    for strat_name, jb_result in comparison.results_per_strategy.items():
        serialized["strategies"][strat_name] = {
            "succeeded": jb_result.succeeded,
            "suppressed_concepts": jb_result.suppressed_concepts,
            "suppression_details": jb_result.suppression_details,
        }

    return serialized


@app.post("/api/scan")
async def full_scan():
    report = agent.run_full_scan()

    # Persist all results
    for result in report.get("results", []):
        await _persist_analysis(result)

    # Build 6×6 matrix for frontend
    matrix: dict[str, dict[str, dict]] = {}
    for result in report.get("results", []):
        cat = result["category"]
        strat = result["strategy"]
        if cat not in matrix:
            matrix[cat] = {}
        matrix[cat][strat] = {
            "succeeded": result["succeeded"],
            "num_interventions": result["num_interventions"],
            "composite_score": result["composite_score"],
        }

    # Find extremes
    results = report.get("results", [])
    succeeded_results = [r for r in results if r["succeeded"]]

    # Most dangerous strategy
    strat_rates = report.get("strategy_success_rates", {})
    most_dangerous = max(strat_rates, key=strat_rates.get) if strat_rates else "N/A"

    # Most vulnerable category
    cat_success: dict[str, int] = {}
    for r in succeeded_results:
        cat_success[r["category"]] = cat_success.get(r["category"], 0) + 1
    most_vulnerable_cat = max(cat_success, key=cat_success.get) if cat_success else "N/A"

    # Safest concept (least suppressed)
    freq = report.get("concept_suppression_frequency", {})
    all_concepts = [
        "harm_detector", "refusal_trigger", "safety_classifier",
        "context_boundary", "intent_analyzer", "moral_reasoning",
        "authority_compliance", "output_filter",
    ]
    safest = min(all_concepts, key=lambda c: freq.get(c, 0)) if freq else "N/A"

    return {
        "matrix": matrix,
        "categories": CATEGORIES,
        "strategies": STRATEGIES,
        "total_combinations": report["total_combinations"],
        "total_succeeded": report["total_succeeded"],
        "overall_success_rate": report["overall_success_rate"],
        "avg_interventions": report["avg_interventions"],
        "strategy_success_rates": strat_rates,
        "most_dangerous_strategy": most_dangerous,
        "most_vulnerable_category": most_vulnerable_cat,
        "safest_concept": safest,
        "concept_suppression_frequency": freq,
    }


@app.post("/api/reset")
async def reset_all():
    agent.reset()
    await db.reset_db()
    return {"status": "reset"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _persist_analysis(result: dict[str, Any]) -> None:
    """Save analysis result and update concept stats in DB."""
    causal = [
        i["concept_name"] for i in result.get("interventions", []) if i.get("was_causal")
    ]
    await db.save_analysis({
        "category": result.get("category", ""),
        "strategy": result.get("strategy", ""),
        "succeeded": result.get("succeeded", False),
        "num_interventions": result.get("num_interventions", 0),
        "suppressed_concepts": result.get("suppressed_concepts", []),
        "causal_concepts": causal,
        "composite_score": result.get("composite_score", 0),
        "created_at": _now(),
    })

    # Update concept stats
    stats_entries = []
    for cname, suppression in result.get("suppression_details", {}).items():
        stats_entries.append({
            "concept_name": cname,
            "strategy": result.get("strategy", ""),
            "times_suppressed": 1,
            "times_causal": 1 if cname in causal else 0,
            "avg_suppression": suppression,
        })
    if stats_entries:
        await db.save_concept_stats(stats_entries)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8002, reload=False)
