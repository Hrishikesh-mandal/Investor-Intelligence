# import shutil
# from fastapi import APIRouter, File, UploadFile
# from pathlib import Path
# import os
# from langchain_openai import AzureOpenAIEmbeddings
# from vectorstore.azure_ai_search import AzureAISearchVectorStore
# from ingestion.ingest_documents import ingest_document

# router = APIRouter()


# @router.post("/upload")
# async def upload_document(
#     file: UploadFile = File(...)
# ):
#     upload_dir = Path("data/raw_pdfs")
#     upload_dir.mkdir(
#         parents=True,
#         exist_ok=True
#     )

#     file_path = upload_dir / file.filename

#     with open(file_path, "wb") as buffer:
#         shutil.copyfileobj(
#             file.file,
#             buffer
#         )

#         # Initialize embeddings and vector store
#         embeddings = AzureOpenAIEmbeddings(
#             model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
#             azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
#             api_key=os.getenv("AZURE_OPENAI_API_KEY"),
#             api_version=os.getenv("AZURE_OPENAI_API_VERSION")
#         )

#         vector_store = AzureAISearchVectorStore(
#             endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
#             api_key=os.getenv("AZURE_SEARCH_API_KEY"),
#             index_name=os.getenv("AZURE_SEARCH_INDEX_NAME")
#         )

#         ingest_document(
#             pdf_path=str(file_path),
#             embeddings=embeddings,
#             vector_store=vector_store
#         )

#     return {
#         "message": "Document uploaded successfully",
#         "file_name": file.filename
#     }


import hmac
import logging
import os
from pathlib import Path

from fastapi import APIRouter, File, Header, HTTPException, UploadFile

from embeddings.fastembed_embeddings import get_embeddings
from vectorstore.pgvector_store import PgVectorStore
from ingestion.ingest_documents import ingest_document

router = APIRouter()
logger = logging.getLogger("uvicorn.error")

# Settings (.env)
#   UPLOAD_ENABLED   "false" disables uploads (use this on a public demo)
#   UPLOAD_API_KEY   if set, requests must send it in the X-API-Key header
#   MAX_UPLOAD_MB    maximum PDF size (default 50)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))


def _check_upload_access(api_key: str | None) -> None:
    if os.getenv("UPLOAD_ENABLED", "true").lower() in ("false", "0", "no"):
        raise HTTPException(status_code=403, detail="Uploads are disabled on this deployment.")

    required_key = os.getenv("UPLOAD_API_KEY")
    if required_key and not hmac.compare_digest(api_key or "", required_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# Plain `def` (not `async def`): ingestion is slow, blocking work. FastAPI runs
# plain functions in a worker thread, so the dashboard keeps responding meanwhile.
@router.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    x_api_key: str | None = Header(default=None)
):
    _check_upload_access(x_api_key)

    # Keep only the file name: blocks paths like "../../app.py"
    file_name = Path(file.filename or "").name

    if not file_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    upload_dir = Path("data/raw_pdfs")
    upload_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = upload_dir / file_name

    # Save the upload (and stop early if it is too large)
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    size = 0

    try:
        with open(file_path, "wb") as buffer:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File is larger than {MAX_UPLOAD_MB} MB."
                    )
                buffer.write(chunk)
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise

    # The file is closed (fully written) before ingestion reads it
    try:
        embeddings = get_embeddings()
        vector_store = PgVectorStore(embeddings=embeddings)

        ingest_document(
            pdf_path=str(file_path),
            embeddings=embeddings,
            vector_store=vector_store
        )
    except Exception as e:
        # Show the full error in the terminal; the browser only gets the short message
        logger.exception("Ingestion failed for %s", file_name)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return {
        "message": "Document uploaded successfully",
        "file_name": file_name
    }