
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "data"
DB_PATH = DB_DIR / "chat_history.db"

DB_DIR.mkdir(parents=True, exist_ok=True)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    identifier TEXT NOT NULL UNIQUE,
    createdAt TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    createdAt TEXT,
    name TEXT,
    userId TEXT,
    userIdentifier TEXT,
    tags TEXT,
    metadata TEXT
);

CREATE TABLE IF NOT EXISTS steps (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    type TEXT NOT NULL,
    threadId TEXT NOT NULL,
    parentId TEXT,
    command TEXT,
    modes TEXT,
    streaming INTEGER,
    waitForAnswer INTEGER,
    isError INTEGER,
    metadata TEXT,
    tags TEXT,
    input TEXT,
    output TEXT,
    createdAt TEXT,
    start TEXT,
    end TEXT,
    generation TEXT,
    showInput TEXT,
    defaultOpen INTEGER,
    autoCollapse INTEGER,
    language TEXT,
    icon TEXT
);

CREATE TABLE IF NOT EXISTS elements (
    id TEXT PRIMARY KEY,
    threadId TEXT,
    type TEXT,
    chainlitKey TEXT,
    path TEXT,
    url TEXT,
    objectKey TEXT,
    name TEXT NOT NULL,
    display TEXT,
    size TEXT,
    language TEXT,
    page INTEGER,
    props TEXT,
    autoPlay INTEGER,
    playerConfig TEXT,
    forId TEXT,
    mime TEXT
);

CREATE TABLE IF NOT EXISTS feedbacks (
    id TEXT PRIMARY KEY,
    forId TEXT NOT NULL,
    threadId TEXT,
    value INTEGER NOT NULL,
    comment TEXT
);

CREATE INDEX IF NOT EXISTS idx_threads_userId
ON threads(userId);

CREATE INDEX IF NOT EXISTS idx_steps_threadId
ON steps(threadId);

CREATE INDEX IF NOT EXISTS idx_elements_threadId
ON elements(threadId);

CREATE INDEX IF NOT EXISTS idx_feedbacks_forId
ON feedbacks(forId);
"""

def initialize_database():
    with sqlite3.connect(DB_PATH) as connection:
        connection.executescript(SCHEMA)

    print("NephroMind AI chat database initialized.")
    print(f"Database location: {DB_PATH}")

if __name__ == "__main__":
    initialize_database()
