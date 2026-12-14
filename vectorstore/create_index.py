"""
Create the pgvector extension, chunk table and indexes (replaces the Azure AI
Search index creation). Safe to run repeatedly.

    python -m vectorstore.create_index
"""

from sqlalchemy import text

from database.postgres_sql import get_engine
from vectorstore.pgvector_store import get_embedding_dim, get_table_name


def create_index() -> None:
    """
    Create the chunk table and its indexes if they do not exist.

    Raises:
        RuntimeError: if the table already exists with a different vector size
        (the embedding model was changed without re-creating the table).
    """
    dim = get_embedding_dim()
    table = get_table_name()
    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                id UUID PRIMARY KEY,
                company TEXT NOT NULL,
                year TEXT NOT NULL,
                source_file TEXT,
                content TEXT NOT NULL,
                embedding vector({dim}) NOT NULL
            )
        """))
        conn.execute(text(
            f"CREATE INDEX IF NOT EXISTS {table}_company_year_idx "
            f"ON {table} (company, year)"
        ))
        conn.execute(text(
            f"CREATE INDEX IF NOT EXISTS {table}_fts_idx "
            f"ON {table} USING gin (to_tsvector('english', content))"
        ))
        # No ANN (HNSW/IVF) index on purpose: searches are filtered by
        # company/year and exact search is fast at this scale, with perfect recall.

        existing_dim = conn.execute(
            text(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = CAST(:t AS regclass) AND attname = 'embedding'"
            ),
            {"t": table}
        ).scalar()

    if existing_dim is not None and existing_dim != dim:
        raise RuntimeError(
            f"Table '{table}' stores {existing_dim}-dimension vectors but "
            f"EMBEDDING_DIM={dim}. Use the same embedding model as before, or "
            f"drop the table (DROP TABLE {table};) and re-ingest your PDFs."
        )

    print(f"Vector table '{table}' is ready ({dim} dimensions).")


if __name__ == "__main__":
    create_index()