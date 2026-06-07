from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..models import UIElement


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AgentDB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.migrate()

    def close(self) -> None:
        self.conn.close()

    def migrate(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                package TEXT NOT NULL,
                serial TEXT,
                mode TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS states (
                session_id TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                activity TEXT NOT NULL,
                orientation TEXT NOT NULL,
                depth INTEGER NOT NULL,
                first_seen_at TEXT NOT NULL,
                element_count INTEGER NOT NULL,
                PRIMARY KEY (session_id, fingerprint)
            );

            CREATE TABLE IF NOT EXISTS elements (
                session_id TEXT NOT NULL,
                state_fp TEXT NOT NULL,
                element_id TEXT NOT NULL,
                label TEXT NOT NULL,
                class_name TEXT NOT NULL,
                resource_id TEXT NOT NULL,
                package TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (session_id, state_fp, element_id)
            );

            CREATE TABLE IF NOT EXISTS actions (
                triple_key TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                state_fp TEXT NOT NULL,
                element_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                details_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS transitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                from_fp TEXT NOT NULL,
                to_fp TEXT NOT NULL,
                element_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def create_session(self, package: str, serial: str | None, mode: str) -> str:
        session_id = uuid4().hex
        self.conn.execute(
            "INSERT INTO sessions (id, package, serial, mode, started_at, status) VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, package, serial, mode, utc_now(), "running"),
        )
        self.conn.commit()
        return session_id

    def finish_session(self, session_id: str, status: str) -> None:
        self.conn.execute(
            "UPDATE sessions SET ended_at = ?, status = ? WHERE id = ?",
            (utc_now(), status, session_id),
        )
        self.conn.commit()

    def insert_state(
        self,
        session_id: str,
        fingerprint: str,
        activity: str,
        orientation: str,
        depth: int,
        elements: list[UIElement],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO states
            (session_id, fingerprint, activity, orientation, depth, first_seen_at, element_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, fingerprint, activity, orientation, depth, utc_now(), len(elements)),
        )
        self.conn.commit()

    def insert_elements(self, session_id: str, state_fp: str, elements: list[UIElement]) -> None:
        rows = [
            (
                session_id,
                state_fp,
                element.element_id,
                element.label,
                element.class_name,
                element.resource_id,
                element.package,
                json.dumps(element.to_dict(), sort_keys=True),
            )
            for element in elements
        ]
        self.conn.executemany(
            """
            INSERT OR IGNORE INTO elements
            (session_id, state_fp, element_id, label, class_name, resource_id, package, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()

    def action_exists(self, triple_key: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM actions WHERE triple_key = ?", (triple_key,)).fetchone()
        return row is not None

    def mark_action(
        self,
        triple_key: str,
        session_id: str,
        state_fp: str,
        element_id: str,
        action_type: str,
        status: str,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        details_json = json.dumps(details or {}, sort_keys=True)
        self.conn.execute(
            """
            INSERT INTO actions
            (triple_key, session_id, state_fp, element_id, action_type, status, reason, details_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(triple_key) DO UPDATE SET
                status = excluded.status,
                reason = excluded.reason,
                details_json = excluded.details_json,
                updated_at = excluded.updated_at
            """,
            (triple_key, session_id, state_fp, element_id, action_type, status, reason, details_json, now, now),
        )
        self.conn.commit()

    def add_transition(
        self,
        session_id: str,
        from_fp: str,
        to_fp: str,
        element_id: str,
        action_type: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO transitions (session_id, from_fp, to_fp, element_id, action_type, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, from_fp, to_fp, element_id, action_type, utc_now()),
        )
        self.conn.commit()

    def summary(self, session_id: str) -> dict[str, Any]:
        action_rows = self.conn.execute(
            "SELECT status FROM actions WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        state_count = self.conn.execute(
            "SELECT COUNT(*) AS count FROM states WHERE session_id = ?",
            (session_id,),
        ).fetchone()["count"]
        element_count = self.conn.execute(
            "SELECT COUNT(*) AS count FROM elements WHERE session_id = ?",
            (session_id,),
        ).fetchone()["count"]
        transition_count = self.conn.execute(
            "SELECT COUNT(*) AS count FROM transitions WHERE session_id = ?",
            (session_id,),
        ).fetchone()["count"]
        statuses = Counter(row["status"] for row in action_rows)
        total_actions = sum(statuses.values())
        covered = total_actions - statuses.get("dead", 0) - statuses.get("invisible", 0)
        return {
            "session_id": session_id,
            "states": state_count,
            "elements": element_count,
            "transitions": transition_count,
            "actions": total_actions,
            "covered_actions": covered,
            "coverage_percent": round((covered / total_actions) * 100, 2) if total_actions else 0.0,
            "statuses": dict(sorted(statuses.items())),
        }

    def list_recent_actions(self, session_id: str, limit: int = 200) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT state_fp, element_id, action_type, status, reason, updated_at
            FROM actions
            WHERE session_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_states(self, session_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT fingerprint, activity, orientation, depth, element_count
            FROM states
            WHERE session_id = ?
            ORDER BY depth, first_seen_at
            """,
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_transitions(self, session_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT from_fp, to_fp, element_id, action_type
            FROM transitions
            WHERE session_id = ?
            ORDER BY id
            """,
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def coverage_memory(self, session_id: str, current_state_fp: str, recent_limit: int = 12) -> dict[str, Any]:
        summary = self.summary(session_id)
        current_status_rows = self.conn.execute(
            """
            SELECT status, COUNT(*) AS count
            FROM actions
            WHERE session_id = ? AND state_fp = ?
            GROUP BY status
            ORDER BY status
            """,
            (session_id, current_state_fp),
        ).fetchall()
        action_type_rows = self.conn.execute(
            """
            SELECT action_type, status, COUNT(*) AS count
            FROM actions
            WHERE session_id = ?
            GROUP BY action_type, status
            ORDER BY action_type, status
            """,
            (session_id,),
        ).fetchall()
        activity_rows = self.conn.execute(
            """
            SELECT activity, MIN(depth) AS min_depth, COUNT(*) AS state_count
            FROM states
            WHERE session_id = ?
            GROUP BY activity
            ORDER BY min_depth, activity
            LIMIT 16
            """,
            (session_id,),
        ).fetchall()
        recent_rows = self.conn.execute(
            """
            SELECT state_fp, element_id, action_type, status, reason
            FROM actions
            WHERE session_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (session_id, recent_limit),
        ).fetchall()
        return {
            "full_history": {
                "source": "sqlite",
                "retained": True,
                "note": "LLM receives this bounded summary; exact triple dedupe is enforced by SQLite.",
            },
            "global_coverage": summary,
            "current_state": {
                "fingerprint": current_state_fp,
                "status_counts": {row["status"]: row["count"] for row in current_status_rows},
            },
            "action_type_status_counts": [
                {"action_type": row["action_type"], "status": row["status"], "count": row["count"]}
                for row in action_type_rows
            ],
            "visited_activities": [
                {
                    "activity": row["activity"].rsplit("/", 1)[-1],
                    "min_depth": row["min_depth"],
                    "state_count": row["state_count"],
                }
                for row in activity_rows
            ],
            "recent_tests": [
                {
                    "state": row["state_fp"][:8],
                    "element_id": row["element_id"][:48],
                    "action": row["action_type"],
                    "status": row["status"],
                    "reason": (row["reason"] or "")[:80],
                }
                for row in recent_rows
            ],
        }
