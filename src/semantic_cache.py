import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from src.config import CACHE_DB


class SemanticCache:
    def __init__(self, embeddings, threshold=0.90):
        self.embeddings = embeddings
        self.threshold = threshold
        CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        return sqlite3.connect(str(CACHE_DB))

    def _initialize(self):
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS cache_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    response TEXT NOT NULL,
                    category TEXT NOT NULL,
                    retrieval_metadata TEXT,
                    created_at REAL NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS cache_stats (
                    key TEXT PRIMARY KEY,
                    value INTEGER NOT NULL
                )"""
            )
            for key in ("hits", "misses"):
                connection.execute(
                    "INSERT OR IGNORE INTO cache_stats(key, value) VALUES (?, 0)", (key,)
                )

    def _vector(self, text):
        return np.array(self.embeddings.embed_query(text), dtype=np.float32)

    def lookup(self, query):
        started = time.perf_counter()
        query_vector = self._vector(query)
        best = None
        closest_score = 0.0
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, query, embedding, response, category, retrieval_metadata, created_at FROM cache_entries"
            ).fetchall()
        for row in rows:
            candidate = np.array(json.loads(row[2]), dtype=np.float32)
            denominator = np.linalg.norm(query_vector) * np.linalg.norm(candidate)
            score = float(np.dot(query_vector, candidate) / denominator) if denominator else 0.0
            if score > closest_score:
                closest_score = score
                best = row
        hit = best is not None and closest_score >= self.threshold
        key = "hits" if hit else "misses"
        with self._connect() as connection:
            connection.execute(
                "UPDATE cache_stats SET value = value + 1 WHERE key = ?", (key,)
            )
        if hit:
            return {
                "hit": True,
                "score": closest_score,
                "response": best[3],
                "category": best[4],
                "entry_id": best[0],
                "latency": time.perf_counter() - started,
            }
        return {"hit": False, "score": closest_score, "latency": time.perf_counter() - started}

    def add(self, query, response, category, retrieval_metadata=None):
        vector = self._vector(query)
        with self._connect() as connection:
            cursor = connection.execute(
                """INSERT INTO cache_entries
                   (query, embedding, response, category, retrieval_metadata, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    query,
                    json.dumps(vector.tolist()),
                    response,
                    category,
                    json.dumps(retrieval_metadata or {}),
                    time.time(),
                ),
            )
            entry_id = cursor.lastrowid
        return entry_id

    def stats(self):
        with self._connect() as connection:
            entries = connection.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]
            counters = dict(connection.execute("SELECT key, value FROM cache_stats").fetchall())
        hits = counters.get("hits", 0)
        misses = counters.get("misses", 0)
        total = hits + misses
        return {
            "entries": entries,
            "hits": hits,
            "misses": misses,
            "hit_ratio": (hits / total) if total else 0.0,
        }

    def list_entries(self, limit=50):
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT id, query, response, category, created_at
                   FROM cache_entries ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {"id": row[0], "query": row[1], "response": row[2], "category": row[3], "created_at": row[4]}
            for row in rows
        ]
