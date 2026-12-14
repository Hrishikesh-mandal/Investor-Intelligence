# from fastapi import FastAPI, Request
# from fastapi.responses import JSONResponse
# from fastapi.staticfiles import StaticFiles
# from fastapi.templating import Jinja2Templates
# import os
# from dotenv import load_dotenv

# from database.metrics import get_metrics
# from database.postgres_sql import create_database
# from database.create_table import create_tables
# from vectorstore.create_index import create_index
# from routes.ingestion import router as ingestion_router
# from routes.chat import router as chat_router

# load_dotenv()

# app = FastAPI(
#     title="AI-Powered Investor Intelligence Platform"
# )


# @app.on_event("startup")
# def startup_event():
#     """
#     Initialize database and vector index on app startup.
#     """
#     create_database()
#     create_tables()
    
#     try:
#         create_index(
#             endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
#             api_key=os.getenv("AZURE_SEARCH_API_KEY"),
#             index_name=os.getenv("AZURE_SEARCH_INDEX_NAME")
#         )
#     except Exception as e:
#         print(f"Warning: Could not create vector index: {e}")

# app.include_router(
#     ingestion_router,
#     prefix="/api",
#     tags=["Ingestion"]
# )

# app.include_router(
#     chat_router,
#     prefix="/api",
#     tags=["Chat"]
# )

# app.mount(
#     "/static",
#     StaticFiles(directory="static"),
#     name="static"
# )

# templates = Jinja2Templates(
#     directory="templates"
# )


# @app.get("/")
# def dashboard(request: Request):
#     """
#     Render dashboard UI.
#     """
#     metrics = get_metrics()

#     return templates.TemplateResponse(
#         request=request,
#         name="dashboard.html",
#         context={
#             "metrics": metrics,
#             "total_companies": len(metrics),
#             "total_reports": len(metrics)
#         }
#     )


# @app.get("/api/metrics")
# def metrics():
#     """
#     Return KPI metrics.
#     """
#     return JSONResponse(
#         content=get_metrics()
#     )


# @app.get("/health")
# def health():
#     return {
#         "status": "healthy"
#     }


# if __name__ == "__main__":
#     import uvicorn

#     uvicorn.run(
#         app,
#         host="0.0.0.0",
#         port=8000
#     )


from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
from dotenv import load_dotenv

from database.metrics import get_metrics
from database.postgres_sql import create_database
from database.create_table import create_tables
from vectorstore.create_index import create_index
from routes.ingestion import router as ingestion_router
from routes.chat import router as chat_router

load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize database, vector table and embedding model on app startup.
    """
    create_database()
    create_tables()
    create_index()

    # Load the embedding model now so the first upload/question isn't slow.
    try:
        from embeddings.fastembed_embeddings import get_embeddings
        get_embeddings()
    except Exception as e:
        print(f"Warning: Could not preload embedding model: {e}")

    yield


app = FastAPI(
    title="AI-Powered Investor Intelligence Platform",
    lifespan=lifespan
)

app.include_router(
    ingestion_router,
    prefix="/api",
    tags=["Ingestion"]
)

app.include_router(
    chat_router,
    prefix="/api",
    tags=["Chat"]
)

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

templates = Jinja2Templates(
    directory="templates"
)


@app.get("/")
def dashboard(request: Request):
    """
    Render dashboard UI.
    """
    metrics = get_metrics()

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "metrics": metrics,
            "total_companies": len(metrics),
            "total_reports": len(metrics)
        }
    )


@app.get("/api/metrics")
def metrics():
    """
    Return KPI metrics.
    """
    # jsonable_encoder converts values like the created_at timestamp to JSON-safe types
    return JSONResponse(
        content=jsonable_encoder(get_metrics())
    )


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000"))
    )