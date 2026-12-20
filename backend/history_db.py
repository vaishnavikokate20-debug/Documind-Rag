from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "pdf_history.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection():
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL;")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS pdf_history (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                pages INTEGER NOT NULL,
                chunks INTEGER NOT NULL
            )
        """)

        # Migrate existing databases created before user_id was added.
        # Legacy rows keep user_id = '' so they are never exposed to users.
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(pdf_history)").fetchall()
        }
        if "user_id" not in columns:
            connection.execute(
                "ALTER TABLE pdf_history ADD COLUMN user_id TEXT NOT NULL DEFAULT ''"
            )

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_pdf_history_user_uploaded
            ON pdf_history (user_id, uploaded_at DESC)
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                pdf_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_chat_messages_user_pdf
            ON chat_messages (user_id, pdf_id, id ASC)
        """)


def add_pdf(record):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO pdf_history
            (id, user_id, filename, stored_path, uploaded_at, pages, chunks)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            record["id"],
            record["user_id"],
            record["filename"],
            record["stored_path"],
            record["uploaded_at"],
            record["pages"],
            record["chunks"],
        ))


def list_pdfs(user_id):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT id, filename, uploaded_at, pages, chunks
            FROM pdf_history
            WHERE user_id = ?
            ORDER BY uploaded_at DESC
        """, (user_id,)).fetchall()

    return [dict(row) for row in rows]


def get_pdf(pdf_id, user_id):
    with get_connection() as connection:
        row = connection.execute("""
            SELECT *
            FROM pdf_history
            WHERE id = ? AND user_id = ?
        """, (pdf_id, user_id)).fetchone()

    return dict(row) if row else None


def delete_pdf(pdf_id, user_id):
    with get_connection() as connection:
        cursor = connection.execute("""
            DELETE FROM pdf_history
            WHERE id = ? AND user_id = ?
        """, (pdf_id, user_id))

        if cursor.rowcount > 0:
            connection.execute("""
                DELETE FROM chat_messages
                WHERE pdf_id = ? AND user_id = ?
            """, (pdf_id, user_id))
            return True

        return False


def update_pdf_stats(pdf_id, user_id, pages, chunks):
    with get_connection() as connection:
        connection.execute("""
            UPDATE pdf_history
            SET pages = ?, chunks = ?
            WHERE id = ? AND user_id = ?
        """, (pages, chunks, pdf_id, user_id))


def add_chat_message(user_id, pdf_id, role, content, sources=None):
    created_at = datetime.now(timezone.utc).isoformat()
    sources_json = json.dumps(sources or [])

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO chat_messages
            (user_id, pdf_id, role, content, sources_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (user_id, pdf_id, role, content, sources_json, created_at))

        return {
            "id": cursor.lastrowid,
            "role": role,
            "content": content,
            "sources": sources or [],
            "created_at": created_at,
        }


def list_chat_messages(user_id, pdf_id):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT id, role, content, sources_json, created_at
            FROM chat_messages
            WHERE user_id = ? AND pdf_id = ?
            ORDER BY id ASC
        """, (user_id, pdf_id)).fetchall()

    messages = []
    for row in rows:
        try:
            sources = json.loads(row["sources_json"] or "[]")
        except json.JSONDecodeError:
            sources = []
        messages.append({
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "sources": sources,
            "created_at": row["created_at"],
        })
    return messages


def get_recent_chat_messages(user_id, pdf_id, limit=6):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT role, content
            FROM chat_messages
            WHERE user_id = ? AND pdf_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (user_id, pdf_id, limit)).fetchall()

    return [dict(row) for row in reversed(rows)]


def clear_chat_messages(user_id, pdf_id):
    with get_connection() as connection:
        cursor = connection.execute("""
            DELETE FROM chat_messages
            WHERE user_id = ? AND pdf_id = ?
        """, (user_id, pdf_id))
        return cursor.rowcount
