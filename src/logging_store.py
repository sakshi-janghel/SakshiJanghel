"""Persistent, append-only decision records with per-run reconciliation."""
from contextlib import closing
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class DecisionLogStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS decisions (
                decision_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, timestamp TEXT NOT NULL,
                ticket_id TEXT NOT NULL, action_taken TEXT NOT NULL, payload_json TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_decisions_run ON decisions(run_id)")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def log_decision(self, record: dict[str, Any]) -> None:
        with self._lock, closing(self._connect()) as db, db:
            db.execute("INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?)",
                       (record["decision_id"], record["run_id"], record["timestamp"],
                        record["ticket_id"], record["action_taken"], json.dumps(record, ensure_ascii=False)))

    def count_for_run(self, run_id: str) -> int:
        with closing(self._connect()) as db:
            row = db.execute("SELECT COUNT(*) FROM decisions WHERE run_id=?", (run_id,)).fetchone()
            return int(row[0])

    def list_for_run(self, run_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT payload_json FROM decisions WHERE run_id=? ORDER BY timestamp", (run_id,)).fetchall()
        return [json.loads(row[0]) for row in rows]
