"""Sightings, kept in one SQLite file."""
import os
import sqlite3
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY,
    filename TEXT NOT NULL,
    camera TEXT NOT NULL,
    taken_at TEXT,
    predicted TEXT NOT NULL,
    confidence REAL NOT NULL,
    species TEXT,            -- NULL until the model is sure or a person decides
    checked INTEGER NOT NULL DEFAULT 0,
    thumbnail BLOB NOT NULL
)"""
COLUMNS = "id, filename, camera, taken_at, predicted, confidence, species, checked"


@contextmanager
def connect():
    db = sqlite3.connect(os.getenv("WILDTRACK_DB", "sightings.db"))
    db.row_factory = sqlite3.Row
    try:
        db.execute(SCHEMA)
        with db:
            yield db
    finally:
        db.close()


def add(**values) -> int:
    with connect() as db:
        names = ", ".join(values)
        marks = ", ".join("?" * len(values))
        return db.execute(f"INSERT INTO sightings ({names}) VALUES ({marks})", tuple(values.values())).lastrowid


def get(sighting_id: int) -> dict | None:
    with connect() as db:
        row = db.execute(f"SELECT {COLUMNS} FROM sightings WHERE id = ?", (sighting_id,)).fetchone()
        return dict(row) if row else None


def all_sightings() -> list[dict]:
    """Photos that need a person come first, then the newest."""
    with connect() as db:
        rows = db.execute(f"SELECT {COLUMNS} FROM sightings ORDER BY species IS NOT NULL, id DESC")
        return [dict(row) for row in rows]


def thumbnail(sighting_id: int) -> bytes | None:
    with connect() as db:
        row = db.execute("SELECT thumbnail FROM sightings WHERE id = ?", (sighting_id,)).fetchone()
        return row["thumbnail"] if row else None


def set_species(sighting_id: int, species: str) -> bool:
    with connect() as db:
        done = db.execute("UPDATE sightings SET species = ?, checked = 1 WHERE id = ?", (species, sighting_id))
        return done.rowcount == 1


def delete(sighting_id: int) -> bool:
    with connect() as db:
        return db.execute("DELETE FROM sightings WHERE id = ?", (sighting_id,)).rowcount == 1


def counts() -> list[dict]:
    """How often each animal was seen at each camera."""
    with connect() as db:
        rows = db.execute(
            "SELECT species, camera, COUNT(*) AS photos, MAX(taken_at) AS last_seen FROM sightings "
            "WHERE species IS NOT NULL AND species NOT IN ('empty', 'car') "
            "GROUP BY species, camera ORDER BY photos DESC, species, camera"
        )
        return [dict(row) for row in rows]
