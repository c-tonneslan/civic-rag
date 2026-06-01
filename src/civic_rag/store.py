"""Storage layer. SQLite file with three tables:

- documents:    one row per Matter/Event
- chunks_fts:   FTS5 virtual table over chunk text (BM25)
- chunks_vec:   sqlite-vec virtual table holding embeddings

Chunks themselves live in a regular `chunks` table; the two virtual tables
reference chunk rowids so a chunk_id lookup hits both.
"""

from __future__ import annotations

import sqlite3
import struct
from collections.abc import Iterable
from pathlib import Path

import sqlite_vec

from civic_rag.models import Chunk, Document


def _serialize_vec(v: list[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


class Store:
    def __init__(self, path: str | Path, dim: int) -> None:
        self.path = str(path)
        self.dim = dim
        self.conn = sqlite3.connect(self.path)
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)
        self._migrate()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _migrate(self) -> None:
        c = self.conn
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                jurisdiction TEXT NOT NULL,
                identifier TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                source_url TEXT,
                introduced_date TEXT,
                status TEXT,
                sponsors_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                ord INTEGER NOT NULL,
                text TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks(document_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                content='chunks',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );
            """
        )
        c.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                embedding float[{self.dim}]
            )
            """
        )
        c.commit()

    def upsert_documents(self, docs: Iterable[Document]) -> int:
        import json

        n = 0
        with self.conn:
            for d in docs:
                self.conn.execute(
                    """
                    INSERT INTO documents (
                        id, source_id, kind, jurisdiction, identifier, title,
                        body, source_url, introduced_date, status, sponsors_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        title=excluded.title,
                        body=excluded.body,
                        status=excluded.status,
                        introduced_date=excluded.introduced_date,
                        sponsors_json=excluded.sponsors_json,
                        source_url=excluded.source_url
                    """,
                    (
                        d.id,
                        d.source_id,
                        d.kind,
                        d.jurisdiction,
                        d.identifier,
                        d.title,
                        d.body,
                        d.source_url,
                        d.introduced_date,
                        d.status,
                        json.dumps(d.sponsors),
                    ),
                )
                n += 1
        return n

    def upsert_chunks(
        self, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> int:
        assert len(chunks) == len(embeddings)
        with self.conn:
            for ch, vec in zip(chunks, embeddings, strict=True):
                # delete any prior version so the FTS + vec rowids stay aligned
                row = self.conn.execute(
                    "SELECT rowid FROM chunks WHERE id = ?", (ch.id,)
                ).fetchone()
                if row is not None:
                    old = row[0]
                    self.conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (old,))
                    self.conn.execute("DELETE FROM chunks_vec WHERE rowid = ?", (old,))
                    self.conn.execute("DELETE FROM chunks WHERE rowid = ?", (old,))

                cur = self.conn.execute(
                    "INSERT INTO chunks (id, document_id, ord, text) VALUES (?, ?, ?, ?)",
                    (ch.id, ch.document_id, ch.ord, ch.text),
                )
                rowid = cur.lastrowid
                self.conn.execute(
                    "INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)",
                    (rowid, ch.text),
                )
                self.conn.execute(
                    "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                    (rowid, _serialize_vec(vec)),
                )
        return len(chunks)

    def search_bm25(self, query: str, k: int) -> list[tuple[str, float]]:
        """Return (chunk_id, score) in descending score order. Lower bm25 == better,
        so we flip the sign so callers can sort high-first like other rankers.
        """
        # FTS5 needs a few characters to behave; strip pure-punctuation queries.
        q = query.strip()
        if not q:
            return []
        try:
            rows = self.conn.execute(
                """
                SELECT c.id, bm25(chunks_fts) AS s
                FROM chunks_fts
                JOIN chunks c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY s
                LIMIT ?
                """,
                (q, k),
            ).fetchall()
        except sqlite3.OperationalError:
            # MATCH syntax error from odd punctuation. Fall back to a phrase query.
            safe = '"' + q.replace('"', "") + '"'
            rows = self.conn.execute(
                """
                SELECT c.id, bm25(chunks_fts) AS s
                FROM chunks_fts
                JOIN chunks c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY s
                LIMIT ?
                """,
                (safe, k),
            ).fetchall()
        return [(cid, -float(s)) for cid, s in rows]

    def search_vec(self, embedding: list[float], k: int) -> list[tuple[str, float]]:
        # vec0 wants the kNN cap as `k = ?` in the WHERE clause, not LIMIT.
        rows = self.conn.execute(
            """
            SELECT c.id, distance
            FROM chunks_vec
            JOIN chunks c ON c.rowid = chunks_vec.rowid
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance
            """,
            (_serialize_vec(embedding), k),
        ).fetchall()
        # sqlite-vec returns L2 distance; flip so higher == better.
        return [(cid, -float(d)) for cid, d in rows]

    def get_chunk(self, chunk_id: str) -> tuple[Chunk, Document] | None:
        row = self.conn.execute(
            """
            SELECT c.id, c.document_id, c.ord, c.text,
                   d.id, d.source_id, d.kind, d.jurisdiction, d.identifier,
                   d.title, d.body, d.source_url, d.introduced_date, d.status,
                   d.sponsors_json
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        import json

        ch = Chunk(id=row[0], document_id=row[1], ord=row[2], text=row[3])
        doc = Document(
            id=row[4],
            source_id=row[5],
            kind=row[6],
            jurisdiction=row[7],
            identifier=row[8],
            title=row[9],
            body=row[10],
            source_url=row[11],
            introduced_date=row[12],
            status=row[13],
            sponsors=json.loads(row[14]),
        )
        return ch, doc

    def count(self) -> tuple[int, int]:
        d = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        c = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return d, c

    def count_by(self, column: str) -> list[tuple[str, int]]:
        """Group document count by one of {'kind', 'jurisdiction'}.

        Restricted to known columns so the call site can't smuggle in
        arbitrary SQL.
        """
        if column not in {"kind", "jurisdiction"}:
            raise ValueError(f"count_by only groups by kind or jurisdiction, got {column!r}")
        rows = self.conn.execute(
            f"SELECT {column}, COUNT(*) FROM documents GROUP BY {column} ORDER BY 2 DESC"
        ).fetchall()
        return [(r[0] or "", r[1]) for r in rows]

    def date_range(self) -> tuple[str | None, str | None]:
        """Min and max introduced_date over indexed documents, or (None, None)
        when no document carries one."""
        row = self.conn.execute(
            "SELECT MIN(introduced_date), MAX(introduced_date) FROM documents "
            "WHERE introduced_date IS NOT NULL AND introduced_date != ''"
        ).fetchone()
        if row is None or row[0] is None:
            return None, None
        return row[0], row[1]
