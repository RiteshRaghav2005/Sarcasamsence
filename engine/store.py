"""PART 4 - Tiny SQLite store for history + user feedback (self-learning)."""
import sqlite3, time, os

DB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sarcasmsense.db")


def _conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


def init():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT,
            verdict TEXT, score REAL, emotion TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT, label INTEGER)""")


def add_history(text, verdict, score, emotion):
    with _conn() as c:
        cur = c.execute("INSERT INTO history(ts,text,verdict,score,emotion) VALUES(?,?,?,?,?)",
                        (time.time(), text, verdict, score, emotion))
        return cur.lastrowid


def history(limit=100):
    with _conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM history ORDER BY id DESC LIMIT ?", (limit,))]


def clear_history():
    with _conn() as c:
        c.execute("DELETE FROM history")


def add_feedback(text, label):
    with _conn() as c:
        c.execute("INSERT INTO feedback(ts,text,label) VALUES(?,?,?)",
                  (time.time(), text, int(label)))


def feedback_rows():
    with _conn() as c:
        return [(r["text"], r["label"]) for r in c.execute("SELECT text,label FROM feedback")]


def feedback_count():
    with _conn() as c:
        return c.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
