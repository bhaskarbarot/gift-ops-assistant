"""SQLite storage for work orders and conversations. The file sits on a Docker volume."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .data import IST

SCHEMA = """
CREATE TABLE IF NOT EXISTS work_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL, session_id TEXT NOT NULL,
    building_id TEXT NOT NULL, issue TEXT NOT NULL, sop_id TEXT,
    priority TEXT NOT NULL, team TEXT NOT NULL, description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    dedupe_key TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL, user TEXT NOT NULL, assistant TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns (session_id, id);
CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, findings TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: str) -> None:
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commit on success, roll back on error
                yield db
        finally:
            db.close()

    # --- work orders -----------------------------------------------------------
    @staticmethod
    def _order(row: sqlite3.Row) -> dict:
        order = dict(row)
        order.pop("dedupe_key")
        return {**order, "id": f"WO-{order['id']:04d}"}

    def create_work_order(self, *, dedupe_key: str, **fields) -> tuple[dict, bool]:
        """Returns (order, created). The same incident never gets two work orders."""
        fields = {"created_at": datetime.now(IST).isoformat(timespec="seconds"), **fields,
                  "dedupe_key": dedupe_key}
        with self._db() as db:
            cursor = db.execute(
                f"INSERT OR IGNORE INTO work_orders ({', '.join(fields)}) "
                f"VALUES ({', '.join('?' * len(fields))})", list(fields.values()))
            row = db.execute("SELECT * FROM work_orders WHERE dedupe_key = ?", (dedupe_key,)).fetchone()
            return self._order(row), cursor.rowcount == 1

    def list_work_orders(self, building_id: str | None = None) -> list[dict]:
        query, args = "SELECT * FROM work_orders", ()
        if building_id:
            query, args = query + " WHERE building_id = ?", (building_id,)
        with self._db() as db:
            return [self._order(r) for r in db.execute(query + " ORDER BY id", args)]

    # --- conversations ---------------------------------------------------------
    def load_session(self, session_id: str) -> tuple[list[dict], list[dict]]:
        """Returns (recent turns oldest first, findings from the latest turn that had any)."""
        with self._db() as db:
            turns = db.execute("SELECT user, assistant FROM turns WHERE session_id = ? "
                               "ORDER BY id DESC LIMIT 20", (session_id,)).fetchall()
            row = db.execute("SELECT findings FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return [dict(t) for t in reversed(turns)], json.loads(row["findings"]) if row else []

    def save_turn(self, session_id: str, user: str, assistant: str, findings: list[dict]) -> None:
        with self._db() as db:
            db.execute("INSERT INTO turns (session_id, user, assistant) VALUES (?, ?, ?)",
                       (session_id, user, assistant))
            db.execute("INSERT INTO sessions VALUES (?, ?) ON CONFLICT (session_id) "
                       "DO UPDATE SET findings = excluded.findings", (session_id, json.dumps(findings)))
