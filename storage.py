"""SQLite stores conversation titles and extracted documents.

LangGraph stores message history in its own SQLite tables.
"""
import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

DATA_DIR = Path(__file__).resolve().parent / "data"
DATABASE = DATA_DIR / "chat_history.db"


@contextmanager
def connect():
    DATA_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DATABASE, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize():
    with connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS chats (
            id TEXT PRIMARY KEY, title TEXT NOT NULL,
            updated_at TEXT DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS documents (
            chat_id TEXT PRIMARY KEY, name TEXT NOT NULL, chunks TEXT NOT NULL
        )""")


def new_chat():
    chat_id = str(uuid4())
    with connect() as conn:
        conn.execute("INSERT INTO chats (id, title) VALUES (?, ?)",
                     (chat_id, "New chat"))
    return chat_id


def list_chats():
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM chats ORDER BY updated_at DESC, rowid DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def make_title(question):
    """A free, predictable title; no extra Gemini API call."""
    title = re.sub(r"\s+", " ", question).strip()
    title = re.sub(r"^(please\s+|can you\s+|could you\s+)+", "", title,
                   flags=re.IGNORECASE)
    words = title.split()
    short = " ".join(words[:8]).strip(" ?!.")
    if len(words) > 8 or len(short) > 55:
        short = short[:52].rstrip() + "…"
    return short[0].upper() + short[1:] if short else "Conversation"


def touch_chat(chat_id, question):
    with connect() as conn:
        conn.execute("""UPDATE chats SET
            title = CASE WHEN title = 'New chat' THEN ? ELSE title END,
            updated_at = strftime('%Y-%m-%d %H:%M:%f', 'now') WHERE id = ?""",
                     (make_title(question), chat_id))


def rename_chat(chat_id, title):
    title = title.strip()[:80]
    if title:
        with connect() as conn:
            conn.execute("UPDATE chats SET title = ? WHERE id = ?",
                         (title, chat_id))


def save_document(chat_id, name, chunks):
    with connect() as conn:
        conn.execute("INSERT OR REPLACE INTO documents VALUES (?, ?, ?)",
                     (chat_id, name, json.dumps(chunks, ensure_ascii=False)))


def has_document(chat_id):
    with connect() as conn:
        return conn.execute("SELECT 1 FROM documents WHERE chat_id = ?",
                            (chat_id,)).fetchone() is not None


def get_document(chat_id):
    with connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE chat_id = ?",
                           (chat_id,)).fetchone()
    if row:
        return {"name": row["name"], "chunks": json.loads(row["chunks"])}
    return None


def remove_document(chat_id):
    with connect() as conn:
        conn.execute("DELETE FROM documents WHERE chat_id = ?", (chat_id,))


def delete_chat(chat_id):
    with connect() as conn:
        conn.execute("DELETE FROM documents WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
