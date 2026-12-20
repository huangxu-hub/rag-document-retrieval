"""Optional pgvector store. Requires an existing PostgreSQL server and extension rights."""
from __future__ import annotations
from typing import Sequence
from rag import Chunk, Hit, DIMENSIONS


class PgStore:
    def __init__(self, dsn: str, collection: str, chunks: Sequence[Chunk],
                 vectors: Sequence[Sequence[float]]):
        try:
            import numpy as np
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise RuntimeError("Install requirements-postgres.txt for pgvector.") from exc
        self.np = np
        self.psycopg = psycopg
        self.register_vector = register_vector
        self.dsn = dsn
        self.collection = collection
        # A distinct collection fingerprint keeps different corpora and embeddings separate.
        with self.psycopg.connect(dsn) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self.register_vector(conn)
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS rag_practice_chunks (
                    collection TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    embedding VECTOR({DIMENSIONS}) NOT NULL,
                    PRIMARY KEY (collection, chunk_id)
                )
            """)
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO rag_practice_chunks
                    (collection, chunk_id, title, body, embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (collection, chunk_id) DO UPDATE SET
                    title=EXCLUDED.title, body=EXCLUDED.body, embedding=EXCLUDED.embedding""",
                    [(collection, c.id, c.title, c.text, np.asarray(v, dtype=np.float32))
                     for c, v in zip(chunks, vectors)]
                )
            conn.execute("""CREATE INDEX IF NOT EXISTS rag_practice_cosine_hnsw
                ON rag_practice_chunks USING hnsw (embedding vector_cosine_ops)""")

    def search(self, vector: Sequence[float], k: int) -> list[Hit]:
        arr = self.np.asarray(vector, dtype=self.np.float32)
        with self.psycopg.connect(self.dsn) as conn:
            self.register_vector(conn)
            # Exact search for reproducible tutorial results; the HNSW index is
            # installed for later approximate-search experimentation.
            conn.execute("SET LOCAL enable_indexscan = off")
            rows = conn.execute("""SELECT chunk_id, title, body,
                1 - (embedding <=> %s) AS similarity
                FROM rag_practice_chunks WHERE collection = %s
                ORDER BY similarity DESC, chunk_id ASC LIMIT %s""",
                (arr, self.collection, k)).fetchall()
        return [Hit(Chunk(cid, title, body), float(score)) for cid, title, body, score in rows]
