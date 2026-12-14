"""
Postgres + pgvector vector store (replaces vectorstore/azure_ai_search.py).

Keeps the same shape as the old module:
    PgVectorStore.upload_chunks(chunks, embeddings, company, year, source_file)
    Retriever(vector_store).invoke(query, company, year, top_k) -> [obj.page_content]

The table and indexes are created by vectorstore/create_index.py.

Retrieval is hybrid: semantic (pgvector cosine distance) + keyword (Postgres
full-text search), merged with Reciprocal Rank Fusion. The old Azure retriever
was keyword-only; this keeps that behaviour and adds real semantic search.

Env vars:
    EMBEDDING_DIM       vector size, must match the embedding model (default 384,
                        which is BAAI/bge-small-en-v1.5)
    VECTOR_TABLE_NAME   table name (default: document_chunks)
"""

import os
import re
import uuid
from types import SimpleNamespace

from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, MetaData, Table, Text, delete, insert, text
from sqlalchemy.dialects.postgresql import UUID

from database.postgres_sql import get_engine

load_dotenv()

DEFAULT_TABLE = "document_chunks"
RRF_K = 60            # standard Reciprocal Rank Fusion constant
INSERT_BATCH = 500    # rows per INSERT round trip

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_WORD = re.compile(r"[a-z0-9]+")


def get_embedding_dim() -> int:
    return int(os.getenv("EMBEDDING_DIM", "384"))


def get_table_name() -> str:
    name = os.getenv("VECTOR_TABLE_NAME", DEFAULT_TABLE)
    if not _IDENTIFIER.match(name):
        raise ValueError(f"Invalid VECTOR_TABLE_NAME: {name!r}")
    return name


def _to_tsquery(query: str) -> str:
    """
    Turn free text into an OR-joined tsquery string, e.g. 'revenue | income'.

    Only [a-z0-9] tokens are kept, so the result can never be a syntax error.
    Postgres drops English stop words itself.
    """
    words: list[str] = []
    seen: set[str] = set()
    for word in _WORD.findall(query.lower()):
        if len(word) > 2 and word not in seen:
            seen.add(word)
            words.append(word)
    return " | ".join(words)


class PgVectorStore:
    """Postgres + pgvector chunk store."""

    def __init__(self, embeddings=None) -> None:
        """
        Args:
            embeddings: LangChain Embeddings used to embed search queries.
                        Defaults to the shared fastembed instance.
        """
        self.engine = get_engine()
        self.table_name = get_table_name()
        self._embeddings = embeddings
        self.table = Table(
            self.table_name,
            MetaData(),
            Column("id", UUID(as_uuid=True), primary_key=True),
            Column("company", Text, nullable=False),
            Column("year", Text, nullable=False),
            Column("source_file", Text),
            Column("content", Text, nullable=False),
            Column("embedding", Vector(get_embedding_dim()), nullable=False),
        )

    @property
    def embeddings(self):
        if self._embeddings is None:
            from embeddings.fastembed_embeddings import get_embeddings
            self._embeddings = get_embeddings()
        return self._embeddings

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company: str,
        year: str,
        source_file: str
    ) -> None:
        """
        Embed and store chunks. Re-ingesting the same file replaces its old chunks.
        """
        texts = [chunk.page_content for chunk in chunks]

        if not texts:
            print("No chunks to upload.")
            return

        # One batched call instead of one call per chunk
        vectors = embeddings.embed_documents(texts)

        expected = get_embedding_dim()
        if len(vectors[0]) != expected:
            raise ValueError(
                f"Embedding model returns {len(vectors[0])}-dimension vectors but "
                f"EMBEDDING_DIM={expected}. Set EMBEDDING_DIM to match the model "
                f"and recreate the table."
            )

        rows = [
            {
                "id": uuid.uuid4(),
                "company": company,
                "year": str(year),
                "source_file": source_file,
                "content": content,
                "embedding": vector,
            }
            for content, vector in zip(texts, vectors)
        ]

        with self.engine.begin() as conn:
            conn.execute(
                delete(self.table).where(
                    self.table.c.company == company,
                    self.table.c.year == str(year),
                    self.table.c.source_file == source_file,
                )
            )
            for start in range(0, len(rows), INSERT_BATCH):
                conn.execute(insert(self.table), rows[start:start + INSERT_BATCH])

        print(f"Uploaded {len(rows)}/{len(rows)} chunks.")

    def search(
        self,
        query: str,
        company: str | None = None,
        year: int | str | None = None,
        top_k: int = 20
    ) -> list:
        """
        Hybrid search: pgvector similarity + full-text, merged with RRF.

        Filters apply independently: company only, year only, or both.
        """
        if not query or not query.strip():
            return []

        filters: list[str] = []
        params: dict = {}

        if company:
            filters.append("company = :company")
            params["company"] = company
        if year not in (None, ""):
            filters.append("year = :year")
            params["year"] = str(year)

        where = "".join(f" AND {clause}" for clause in filters)
        candidates = max(top_k * 2, 20)
        t = self.table_name

        query_vector = self.embeddings.embed_query(query)
        vector_literal = "[" + ",".join(repr(float(x)) for x in query_vector) + "]"

        vector_sql = text(
            f"SELECT id, content, source_file FROM {t} WHERE 1=1{where} "
            f"ORDER BY embedding <=> CAST(:qvec AS vector) LIMIT :n"
        )
        fts_sql = text(
            f"SELECT id, content, source_file FROM {t} WHERE 1=1{where} "
            f"AND to_tsvector('english', content) @@ to_tsquery('english', :tsq) "
            f"ORDER BY ts_rank(to_tsvector('english', content), "
            f"to_tsquery('english', :tsq)) DESC LIMIT :n"
        )

        tsquery = _to_tsquery(query)

        with self.engine.connect() as conn:
            vector_rows = conn.execute(
                vector_sql, {**params, "qvec": vector_literal, "n": candidates}
            ).all()
            fts_rows = (
                conn.execute(fts_sql, {**params, "tsq": tsquery, "n": candidates}).all()
                if tsquery
                else []
            )

        scores: dict = {}
        rows_by_id: dict = {}

        for ranked_rows in (vector_rows, fts_rows):
            for rank, row in enumerate(ranked_rows):
                scores[row.id] = scores.get(row.id, 0.0) + 1.0 / (RRF_K + rank + 1)
                rows_by_id[row.id] = row

        best = sorted(scores, key=scores.get, reverse=True)[:top_k]

        return [
            SimpleNamespace(
                page_content=rows_by_id[row_id].content,
                source_file=rows_by_id[row_id].source_file,
                score=scores[row_id],
            )
            for row_id in best
        ]


class Retriever:
    """
    Thin wrapper kept for compatibility with the old call sites.

    Old:  Retriever(vector_store.client)
    New:  Retriever(vector_store)
    """

    def __init__(self, vector_store: PgVectorStore) -> None:
        self.vector_store = vector_store

    def invoke(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        top_k: int = 20
    ) -> list:
        """Return a list of objects with `page_content`."""
        return self.vector_store.search(
            query=query,
            company=company,
            year=year,
            top_k=top_k
        )