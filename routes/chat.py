# import os
# from fastapi import APIRouter, HTTPException
# from pydantic import BaseModel

# from vectorstore.azure_ai_search import AzureAISearchVectorStore, Retriever
# from llm.azure_openai import get_openai_client

# router = APIRouter()

# class ChatRequest(BaseModel):
#     question: str
#     company: str | None = None
#     year: int | None = None

# @router.post("/chat")
# async def chat(request: ChatRequest):
#     try:
#         # Initialize vector store and retriever
#         vector_store = AzureAISearchVectorStore(
#             endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
#             api_key=os.getenv("AZURE_SEARCH_API_KEY"),
#             index_name=os.getenv("AZURE_SEARCH_INDEX_NAME")
#         )
#         retriever = Retriever(vector_store.client)

#         # Retrieve relevant context
#         context = ""
#         if request.company and request.year:
#             docs = retriever.invoke(
#                 query=request.question,
#                 company=request.company,
#                 year=request.year
#             )
#         else:
#             docs = retriever.invoke(
#                 query=request.question
#             )
#         context = "\n\n".join(doc.page_content for doc in docs)

#         # Build chat prompt – include retrieved context and the user question
#         prompt = f"You are an expert financial analyst. Use the following context from corporate reports to answer the user's question. If the context does not contain relevant information, politely indicate that you do not have enough data.\n\nContext:\n{context}\n\nUser Question: {request.question}\n\nAnswer:"

#         client = get_openai_client()
#         response = client.chat.completions.create(
#             model=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
#             messages=[{"role": "user", "content": prompt}]
#         )
#         answer = response.choices[0].message.content
#         return {"answer": answer}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


import logging
import os
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from vectorstore.pgvector_store import PgVectorStore, Retriever
from llm.gemini_client import get_chat_completion

router = APIRouter()
logger = logging.getLogger("uvicorn.error")

# Number of report chunks sent to the model per question (.env: CHAT_TOP_K).
# Smaller = faster and friendlier to free-tier token limits.
CHAT_TOP_K = int(os.getenv("CHAT_TOP_K", "8"))

NO_DATA_MESSAGE = (
    "I don't have enough data to answer that. "
    "Please ingest a report for this company first."
)


class ChatRequest(BaseModel):
    question: str
    company: str | None = None
    year: int | None = None


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Create the retriever once and reuse it for every request."""
    return Retriever(PgVectorStore())


# Plain `def`: the work below is blocking (database, embeddings, LLM call), so
# FastAPI runs it in a worker thread instead of freezing the event loop.
@router.post("/chat")
def chat(request: ChatRequest):
    try:
        retriever = get_retriever()

        # Retrieve relevant context
        docs = retriever.invoke(
            query=request.question,
            company=request.company,
            year=request.year,
            top_k=CHAT_TOP_K
        )

        if not docs:
            return {"answer": NO_DATA_MESSAGE}

        context = "\n\n".join(doc.page_content for doc in docs)

        # Build chat prompt – include retrieved context and the user question
        prompt = f"You are an expert financial analyst. Use the following context from corporate reports to answer the user's question. If the context does not contain relevant information, politely indicate that you do not have enough data.\n\nContext:\n{context}\n\nUser Question: {request.question}\n\nAnswer:"

        answer = get_chat_completion(prompt)
        return {"answer": answer}
    except Exception as e:
        logger.exception("Chat request failed")
        status = 429 if "rate limit" in str(e).lower() else 500
        raise HTTPException(status_code=status, detail=str(e))