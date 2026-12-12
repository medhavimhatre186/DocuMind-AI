
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATABASE_DIR / "documind.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():

    with get_connection() as conn:

        # Document library
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                vector_path TEXT NOT NULL,
                page_count INTEGER DEFAULT 0,
                word_count INTEGER DEFAULT 0,
                character_count INTEGER DEFAULT 0,
                file_size INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Conversations
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Messages belonging to conversations
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)

        # Documents selected for each conversation
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversation_documents (
                conversation_id INTEGER NOT NULL,
                document_id TEXT NOT NULL,
                PRIMARY KEY (conversation_id, document_id),
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE,
                FOREIGN KEY (document_id)
                    REFERENCES documents(id)
                    ON DELETE CASCADE
            )
        """)


# ---------------------------------
# DOCUMENT FUNCTIONS
# ---------------------------------

def add_document(document):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO documents (
                id, filename, file_path, vector_path,
                page_count, word_count, character_count, file_size
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            document["id"],
            document["filename"],
            document["file_path"],
            document["vector_path"],
            document["page_count"],
            document["word_count"],
            document["character_count"],
            document["file_size"]
        ))


def get_all_documents():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT * FROM documents
            ORDER BY created_at DESC
        """).fetchall()

        return [dict(row) for row in rows]


def get_document(document_id):

    with get_connection() as conn:

        row = conn.execute("""
            SELECT * FROM documents WHERE id = ?
        """, (document_id,)).fetchone()

        return dict(row) if row else None


def delete_document_record(document_id):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM documents WHERE id = ?
        """, (document_id,))


# ---------------------------------
# CONVERSATION FUNCTIONS
# ---------------------------------

def create_conversation(title="New Conversation"):

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO conversations (title)
            VALUES (?)
        """, (title,))

        return cursor.lastrowid


def get_all_conversations():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT * FROM conversations
            ORDER BY created_at DESC, id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def update_conversation_title(conversation_id, title):

    with get_connection() as conn:

        conn.execute("""
            UPDATE conversations
            SET title = ?
            WHERE id = ?
        """, (title[:70], conversation_id))


def save_message(conversation_id, role, content):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO messages (
                conversation_id, role, content
            )
            VALUES (?, ?, ?)
        """, (conversation_id, role, str(content)))


def get_conversation_messages(conversation_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (conversation_id,)).fetchall()

        return [dict(row) for row in rows]


def delete_conversation(conversation_id):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (conversation_id,))


# ---------------------------------
# CONVERSATION DOCUMENT SELECTION
# ---------------------------------

def set_conversation_documents(conversation_id, document_ids):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM conversation_documents
            WHERE conversation_id = ?
        """, (conversation_id,))

        for document_id in document_ids:

            conn.execute("""
                INSERT OR IGNORE INTO conversation_documents (
                    conversation_id, document_id
                )
                VALUES (?, ?)
            """, (conversation_id, document_id))


def get_conversation_documents(conversation_id):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT document_id
            FROM conversation_documents
            WHERE conversation_id = ?
        """, (conversation_id,)).fetchall()

        return [row["document_id"] for row in rows]
