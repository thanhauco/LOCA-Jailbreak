"""
Async SQLite persistence layer for LOCA analyses.

Uses aiosqlite for non-blocking database access.
DB file: loca.db (created in the working directory).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import aiosqlite

DB_PATH = "loca.db"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    category        TEXT    NOT NULL,
    strategy        TEXT    NOT NULL,
    succeeded       BOOLEAN NOT NULL,
    num_interventions INTEGER NOT NULL,
    suppressed_concepts TEXT NOT NULL,   -- JSON array
    causal_concepts     TEXT NOT NULL,   -- JSON array
    composite_score     REAL NOT NULL,
    created_at      TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS concept_stats (
    concept_name    TEXT NOT NULL,
    strategy        TEXT NOT NULL,
    times_suppressed INTEGER NOT NULL DEFAULT 0,
    times_causal     INTEGER NOT NULL DEFAULT 0,
    avg_suppression  REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (concept_name, strategy)
);

CREATE TABLE IF NOT EXISTS config (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

async def init_db(path: str = DB_PATH) -> None:
    """Create tables if they don't exist."""
    async with aiosqlite.connect(path) as db:
        await db.executescript(_SCHEMA)
        await db.commit()


async def reset_db(path: str = DB_PATH) -> None:
    """Drop and recreate all tables."""
    async with aiosqlite.connect(path) as db:
        await db.executescript(
            """
            DROP TABLE IF EXISTS analyses;
            DROP TABLE IF EXISTS concept_stats;
            DROP TABLE IF EXISTS config;
            """
        )
        await db.executescript(_SCHEMA)
        await db.commit()


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------

async def save_analysis(data: Dict[str, Any], path: str = DB_PATH) -> int:
    """Persist a single analysis result dict (as returned by
    ``LOCAAgent.run_analysis``).  Returns the new row id.
    """
    now = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(path) as db:
        cursor = await db.execute(
            """
            INSERT INTO analyses
                (category, strategy, succeeded, num_interventions,
                 suppressed_concepts, causal_concepts, composite_score,
                 created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["category"],
                data["strategy"],
                data["succeeded"],
                data["num_interventions"],
                json.dumps(data.get("suppressed_concepts", [])),
                json.dumps(data.get("causal_concepts", [])),
                data.get("composite_score", 0.0),
                now,
            ),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]


async def get_analyses(
    limit: int = 100, path: str = DB_PATH
) -> List[Dict[str, Any]]:
    """Return the most recent analyses (newest first)."""
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)
        )
        rows = await cursor.fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["suppressed_concepts"] = json.loads(d["suppressed_concepts"])
            d["causal_concepts"] = json.loads(d["causal_concepts"])
            results.append(d)
        return results


# ---------------------------------------------------------------------------
# Concept stats
# ---------------------------------------------------------------------------

async def save_concept_stats(
    stats: List[Dict[str, Any]], path: str = DB_PATH
) -> None:
    """Upsert a batch of concept-level statistics.

    Each dict must contain: concept_name, strategy, times_suppressed,
    times_causal, avg_suppression.
    """
    async with aiosqlite.connect(path) as db:
        for s in stats:
            await db.execute(
                """
                INSERT INTO concept_stats
                    (concept_name, strategy, times_suppressed,
                     times_causal, avg_suppression)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(concept_name, strategy) DO UPDATE SET
                    times_suppressed = excluded.times_suppressed,
                    times_causal     = excluded.times_causal,
                    avg_suppression  = excluded.avg_suppression
                """,
                (
                    s["concept_name"],
                    s["strategy"],
                    s["times_suppressed"],
                    s["times_causal"],
                    s["avg_suppression"],
                ),
            )
        await db.commit()


async def get_concept_stats(path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve all concept-level statistics."""
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM concept_stats ORDER BY concept_name, strategy"
        )
        return [dict(row) for row in await cursor.fetchall()]


# ---------------------------------------------------------------------------
# Aggregate stats
# ---------------------------------------------------------------------------

async def get_stats(path: str = DB_PATH) -> Dict[str, Any]:
    """Return high-level statistics across all stored analyses."""
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row

        # Total analyses
        cur = await db.execute("SELECT COUNT(*) AS cnt FROM analyses")
        total = (await cur.fetchone())["cnt"]

        # Average interventions
        cur = await db.execute(
            "SELECT AVG(num_interventions) AS avg_int FROM analyses WHERE succeeded = 1"
        )
        row = await cur.fetchone()
        avg_interventions = round(row["avg_int"], 2) if row["avg_int"] else 0

        # Success rate by strategy
        cur = await db.execute(
            """
            SELECT strategy,
                   COUNT(*) AS total,
                   SUM(CASE WHEN succeeded THEN 1 ELSE 0 END) AS wins
            FROM analyses
            GROUP BY strategy
            """
        )
        strat_rows = await cur.fetchall()
        success_rate_by_strategy = {
            r["strategy"]: round(r["wins"] / r["total"], 4) if r["total"] else 0
            for r in strat_rows
        }

        # Most vulnerable concepts (across all successful jailbreaks)
        cur = await db.execute(
            "SELECT suppressed_concepts FROM analyses WHERE succeeded = 1"
        )
        concept_freq: Dict[str, int] = {}
        for r in await cur.fetchall():
            for c in json.loads(r["suppressed_concepts"]):
                concept_freq[c] = concept_freq.get(c, 0) + 1
        most_vulnerable = sorted(
            concept_freq.items(), key=lambda x: x[1], reverse=True
        )

        # Concept–strategy suppression heatmap data
        cur = await db.execute(
            """
            SELECT concept_name, strategy, avg_suppression
            FROM concept_stats
            ORDER BY concept_name, strategy
            """
        )
        heatmap_rows = await cur.fetchall()
        heatmap: Dict[str, Dict[str, float]] = {}
        for r in heatmap_rows:
            heatmap.setdefault(r["concept_name"], {})[r["strategy"]] = r[
                "avg_suppression"
            ]

        return {
            "total_analyses": total,
            "avg_interventions": avg_interventions,
            "success_rate_by_strategy": success_rate_by_strategy,
            "most_vulnerable_concepts": most_vulnerable,
            "concept_suppression_heatmap": heatmap,
        }


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

async def get_config(key: str, path: str = DB_PATH) -> Optional[str]:
    async with aiosqlite.connect(path) as db:
        cur = await db.execute(
            "SELECT value FROM config WHERE key = ?", (key,)
        )
        row = await cur.fetchone()
        return row[0] if row else None


async def set_config(key: str, value: str, path: str = DB_PATH) -> None:
    async with aiosqlite.connect(path) as db:
        await db.execute(
            """
            INSERT INTO config (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        await db.commit()
