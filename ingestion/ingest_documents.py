import time
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

from embeddings.fastembed_embeddings import get_embeddings
from ingestion.pdf_to_markdown import PDFToMarkdownConverter
from ingestion.semantic_chunker import chunk_markdown
from vectorstore.pgvector_store import PgVectorStore, Retriever
from vectorstore.create_index import create_index
from rag.kpi_extractor_rag import extract_financial_metrics
from database.save_metrics import save_metrics

load_dotenv()


@contextmanager
def timed(stage: str):
    """Print how long a stage took, so slow steps are easy to spot in the log."""
    started = time.perf_counter()
    try:
        yield
    finally:
        print(f"[timing] {stage}: {time.perf_counter() - started:.1f}s")


def parse_company_year(pdf_file: Path) -> tuple[str, str]:
    """Parse company and year from a PDF filename.

    Supports names like `2024_Apple.pdf` and `2024_AnnualReport_Apple.pdf`.
    """
    stem = pdf_file.stem
    parts = stem.split("_")

    if parts and parts[0].isdigit():
        year = parts[0]
        company = parts[-1]
    elif len(parts) >= 2:
        company = parts[0]
        year = parts[1]
    else:
        company = stem
        year = ""

    return company, year


def ingest_document(
    pdf_path: str,
    embeddings,
    vector_store
) -> None:
    """
    Ingest a single PDF document.
    """
    pdf_file = Path(pdf_path)

    company, year = parse_company_year(pdf_file)
    print(f"Ingesting {pdf_file.name} as company={company!r}, year={year!r}")

    total_started = time.perf_counter()

    converter = PDFToMarkdownConverter()

    with timed("1/5 PDF to markdown"):
        markdown_file = converter.convert_pdf(
            pdf_path=pdf_path,
            output_dir="data/markdown"
        )

    with timed("2/5 chunking"):
        chunks = chunk_markdown(
            markdown_file=markdown_file,
            embeddings=embeddings
        )

    print(f"Generated {len(chunks)} chunks for {pdf_file.name}")

    with timed("3/5 embeddings + store in database"):
        vector_store.upload_chunks(
            chunks=chunks,
            embeddings=embeddings,
            company=company,
            year=year,
            source_file=pdf_file.name
        )

    # Extract financial metrics using the newly ingested data
    with timed("4/5 KPI extraction (search + Gemini)"):
        metrics = extract_financial_metrics(
            retriever=Retriever(vector_store),
            company=company,
            year=int(year) if year.isdigit() else None
        )

    # Persist metrics to PostgreSQL
    if metrics:
        with timed("5/5 save KPIs"):
            save_metrics(company=company, year=int(year) if str(year).isdigit() else None, metrics=metrics)

    print(f"[timing] total for {pdf_file.name}: {time.perf_counter() - total_started:.1f}s")


def ingest_directory(input_dir: str) -> None:
    """
    Ingest all PDFs from a directory.
    """
    embeddings = get_embeddings()
    vector_store = PgVectorStore(embeddings=embeddings)

    pdf_files = list(Path(input_dir).glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF(s)")

    failed: list[str] = []

    for pdf_file in pdf_files:
        try:
            ingest_document(
                pdf_path=str(pdf_file),
                embeddings=embeddings,
                vector_store=vector_store
            )
        except Exception as exc:
            # One bad file (or a temporary API rate limit) shouldn't stop the rest.
            print(f"Failed to ingest {pdf_file.name}: {exc}")
            failed.append(pdf_file.name)

    if failed:
        print(f"\n{len(failed)} file(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    # Standalone run: make sure the database, tables and vector table exist first
    # (the web app does the same at startup).
    from database.postgres_sql import create_database
    from database.create_table import create_tables

    create_database()
    create_tables()
    create_index()

    ingest_directory("data/raw_pdfs")
    # ingest_document("data/raw_pdfs/2024_Apple.pdf")