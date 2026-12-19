# # Use a lightweight Python image for the runtime
# FROM python:3.12-slim

# # Set the working directory inside the container
# WORKDIR /app

# RUN pip install uv

# COPY requirements.txt ./

# RUN uv pip install --system -r requirements.txt

# # Copy application code into the container
# COPY . /app

# # Expose the port the app will run on
# EXPOSE 8000

# # Use uvicorn to run the FastAPI app defined in app.py
# CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------

# Runtime image for the Investor Intelligence app.
# Works locally and on Hugging Face Spaces (Docker SDK, port 7860).
FROM python:3.12-slim

# Hugging Face Spaces runs containers as user id 1000, so run as that user
RUN useradd -m -u 1000 appuser

ENV HOME=/home/appuser \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/home/appuser/.cache/fastembed \
    PORT=7860

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY requirements.txt ./
RUN uv pip install --system --no-cache -r requirements.txt

# Download the embedding model while building the image, so the first
# upload or question does not have to wait for a download.
RUN python -c "import os; from fastembed import TextEmbedding; TextEmbedding(model_name=os.getenv('EMBEDDING_MODEL', 'BAAI/bge-small-en-v1.5'))" \
    && chown -R appuser:appuser /home/appuser

# Copy application code into the container
COPY --chown=appuser:appuser . /app

# Folders the app writes uploaded PDFs and converted markdown into
RUN mkdir -p /app/data/raw_pdfs /app/data/markdown && chown -R appuser:appuser /app

USER appuser

# 7860 is the port Hugging Face Spaces expects; override with the PORT variable
EXPOSE 7860

# Use uvicorn to run the FastAPI app defined in app.py
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]