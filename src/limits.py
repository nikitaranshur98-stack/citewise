"""Daily question limit for the public demo, kept in SQLite so a refresh does not reset it."""
import sqlite3
import time
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "usage.db"
DAY = 24 * 60 * 60


def try_consume_question(limit):
    """Count one question. Returns False if `limit` were already asked in the last 24 hours."""
    now = time.time()
    with closing(sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS usage (at REAL NOT NULL)")
        # The write lock makes check-then-insert atomic across simultaneous users.
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM usage WHERE at < ?", (now - DAY,))
        allowed = conn.execute("SELECT COUNT(*) FROM usage").fetchone()[0] < limit
        if allowed:
            conn.execute("INSERT INTO usage VALUES (?)", (now,))
        conn.execute("COMMIT")
    return allowed
