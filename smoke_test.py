"""
Smoke test for the new free stack (Postgres + pgvector + fastembed).
Does NOT need Gemini or any API key.

Run from the project root:
    python smoke_test.py                              # uses the first PDF in data/raw_pdfs
    python smoke_test.py data/raw_pdfs/2024_Apple.pdf # or a specific PDF
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def step(message: str) -> None:
    print(f"\n=== {message}")


def parse_company_year(pdf_file: Path) -> tuple[str, str]:
    """Same naming rules as ingestion/ingest_documents.py."""
    parts = pdf_file.stem.split("_")
    if parts and parts[0].isdigit():
        return parts[-1], parts[0]
    if len(parts) >= 2:
        return parts[0], parts[1]
    return pdf_file.stem, ""


def main() -> None:
    # ------------------------------------------------------------------ 1
    step("1/5  Database connection")
    from sqlalchemy import text
    from database.postgres_sql import create_database, get_engine

    create_database()
    with get_engine().connect() as conn:
        version = conn.execute(text("SELECT version()")).scalar()
    print("Connected:", version.split(",")[0])

    # ------------------------------------------------------------------ 2
    step("2/5  pgvector extension and chunk table")
    from vectorstore.pgvector_store import PgVectorStore, Retriever
    from vectorstore.create_index import create_index

    create_index()
    print("OK")

    # ------------------------------------------------------------------ 3
    step("3/5  Embeddings (the first run downloads a ~130 MB model, please wait)")
    from embeddings.fastembed_embeddings import get_embeddings

    started = time.time()
    embeddings = get_embeddings()
    vectors = embeddings.embed_documents(["revenue grew", "supply chain risk"])
    expected = int(os.getenv("EMBEDDING_DIM", "384"))
    print(f"Model: {embeddings.model_name} | dimension: {len(vectors[0])} "
          f"| took {time.time() - started:.1f}s")
    if len(vectors[0]) != expected:
        sys.exit(f"FAIL: model gives {len(vectors[0])} dims but EMBEDDING_DIM={expected}")

    # ------------------------------------------------------------------ 4
    step("4/5  PDF -> markdown -> semantic chunks -> pgvector")
    pdf_arg = sys.argv[1] if len(sys.argv) > 1 else None
    if pdf_arg:
        pdf_file = Path(pdf_arg)
    else:
        pdfs = sorted(Path("data/raw_pdfs").glob("*.pdf"))
        if not pdfs:
            sys.exit("Put a PDF named like 2024_Apple.pdf in data/raw_pdfs/ and run again.")
        pdf_file = pdfs[0]

    from ingestion.pdf_to_markdown import PDFToMarkdownConverter
    from ingestion.semantic_chunker import chunk_markdown

    company, year = parse_company_year(pdf_file)
    print(f"PDF: {pdf_file.name} -> company={company!r}, year={year!r}")

    started = time.time()
    markdown_file = PDFToMarkdownConverter().convert_pdf(str(pdf_file), "data/markdown")
    print(f"Converted to markdown in {time.time() - started:.1f}s")

    started = time.time()
    chunks = chunk_markdown(markdown_file=markdown_file, embeddings=embeddings)
    print(f"Created {len(chunks)} chunks in {time.time() - started:.1f}s")
    if not chunks:
        sys.exit("FAIL: no chunks were produced (is the PDF scanned images only?)")

    store = PgVectorStore(embeddings=embeddings)
    store.upload_chunks(chunks=chunks, embeddings=embeddings, company=company,
                        year=year, source_file=pdf_file.name)

    with get_engine().connect() as conn:
        stored = conn.execute(
            text("SELECT count(*) FROM " + store.table_name +
                 " WHERE company = :c AND year = :y"),
            {"c": company, "y": year}
        ).scalar()
    print(f"Rows in database for {company} {year}: {stored}")
    if stored != len(chunks):
        sys.exit(f"FAIL: expected {len(chunks)} rows, found {stored}")

    # ------------------------------------------------------------------ 5
    step("5/5  Search")
    retriever = Retriever(store)
    for query in ["total net sales revenue", "net income", "main risk factors"]:
        results = retriever.invoke(query=query, company=company,
                                   year=int(year) if year.isdigit() else None, top_k=2)
        print(f"\nQuery: {query!r} -> {len(results)} result(s)")
        for rank, doc in enumerate(results, start=1):
            snippet = " ".join(doc.page_content.split())[:160]
            print(f"  {rank}. {snippet}...")
        if not results:
            sys.exit("FAIL: search returned nothing")

    print("\nALL CHECKS PASSED. Embeddings, chunking, pgvector storage and search all work.")


if __name__ == "__main__":
    main()