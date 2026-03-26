from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from ai_research_agent.models.paper import Paper


class SQLiteStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers_seen (
                    paper_id TEXT PRIMARY KEY,
                    canonical_key TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    last_run_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS surfaced_papers (
                    paper_id TEXT PRIMARY KEY,
                    canonical_key TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    surfaced_at TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    topic TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    lookback_days INTEGER NOT NULL,
                    retrieved_count INTEGER NOT NULL,
                    selected_count INTEGER NOT NULL,
                    output_path TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )

    def get_seen_ids(self) -> set[str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT paper_id FROM papers_seen").fetchall()
        return {str(row["paper_id"]) for row in rows}

    def get_seen_canonical_keys(self) -> set[str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT canonical_key FROM papers_seen").fetchall()
        return {str(row["canonical_key"]) for row in rows}

    def get_surfaced_ids(self) -> set[str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT paper_id FROM surfaced_papers").fetchall()
        return {str(row["paper_id"]) for row in rows}

    def get_surfaced_canonical_keys(self) -> set[str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT canonical_key FROM surfaced_papers").fetchall()
        return {str(row["canonical_key"]) for row in rows}

    def get_run_history(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_id, started_at, topic, query_text, lookback_days, retrieved_count,
                       selected_count, output_path, metadata_json
                FROM runs
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        history: list[dict[str, Any]] = []
        for row in rows:
            history.append(
                {
                    "run_id": row["run_id"],
                    "started_at": row["started_at"],
                    "topic": row["topic"],
                    "query_text": row["query_text"],
                    "lookback_days": row["lookback_days"],
                    "retrieved_count": row["retrieved_count"],
                    "selected_count": row["selected_count"],
                    "output_path": row["output_path"],
                    "metadata": json.loads(row["metadata_json"]),
                }
            )
        return history

    def load_preferences(self) -> dict[str, Any]:
        with self._connect() as connection:
            rows = connection.execute("SELECT key, value_json FROM preferences").fetchall()
        return {str(row["key"]): json.loads(row["value_json"]) for row in rows}

    def save_preferences(self, preferences: dict[str, Any]) -> None:
        with self._connect() as connection:
            for key, value in preferences.items():
                connection.execute(
                    """
                    INSERT INTO preferences (key, value_json)
                    VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                    """,
                    (key, json.dumps(value)),
                )

    def upsert_seen_papers(self, papers: list[Paper], run_id: str, seen_at: str) -> None:
        with self._connect() as connection:
            for paper in papers:
                connection.execute(
                    """
                    INSERT INTO papers_seen (
                        paper_id, canonical_key, source, title, first_seen_at, last_seen_at, last_run_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(paper_id) DO UPDATE SET
                        canonical_key = excluded.canonical_key,
                        source = excluded.source,
                        title = excluded.title,
                        last_seen_at = excluded.last_seen_at,
                        last_run_id = excluded.last_run_id
                    """,
                    (
                        paper.id,
                        paper.canonical_key(),
                        paper.source,
                        paper.title,
                        seen_at,
                        seen_at,
                        run_id,
                    ),
                )

    def upsert_surfaced_papers(
        self,
        papers: list[Paper],
        run_id: str,
        topic: str,
        surfaced_at: str,
    ) -> None:
        with self._connect() as connection:
            for paper in papers:
                connection.execute(
                    """
                    INSERT INTO surfaced_papers (
                        paper_id, canonical_key, source, title, surfaced_at, run_id, topic
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(paper_id) DO UPDATE SET
                        canonical_key = excluded.canonical_key,
                        source = excluded.source,
                        title = excluded.title,
                        surfaced_at = excluded.surfaced_at,
                        run_id = excluded.run_id,
                        topic = excluded.topic
                    """,
                    (
                        paper.id,
                        paper.canonical_key(),
                        paper.source,
                        paper.title,
                        surfaced_at,
                        run_id,
                        topic,
                    ),
                )

    def record_run(
        self,
        run_id: str,
        started_at: str,
        topic: str,
        query_text: str,
        lookback_days: int,
        retrieved_count: int,
        selected_count: int,
        output_path: str,
        metadata: dict[str, Any],
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, started_at, topic, query_text, lookback_days,
                    retrieved_count, selected_count, output_path, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    started_at,
                    topic,
                    query_text,
                    lookback_days,
                    retrieved_count,
                    selected_count,
                    output_path,
                    json.dumps(metadata),
                ),
            )

