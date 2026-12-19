# Free Deployment Guide

Free stack: **Neon** (PostgreSQL + pgvector) + **Hugging Face Spaces** (Docker app) + **Gemini free tier**.
GitHub Actions deploys to the Space automatically on every push to `main`.

Free tiers change. Check each provider's current limits when you sign up.

## 1. Create the database (Neon)

1. Sign up at neon.tech and create a project, in the region closest to you.
2. Open the project's **Connect** dialog and copy the connection string
   (it looks like `postgresql://user:password@host/dbname?sslmode=require`).
   If there is a **Pooled connection** switch, turn it off and use the direct connection.
3. Nothing else to set up: the app creates the pgvector extension and its tables on first start.

## 2. Load your reports into Neon (from your computer)

Ingesting happens on your machine, which already has the embedding model and Gemini access.
The deployed app then only reads the data.

1. In your local `.env`, add the Neon string (it takes priority over the `POSTGRES_*` values):
   ```
   DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require
   ```
2. Keep only the reports you want in `data/raw_pdfs/`, named `<year>_<company>.pdf`
   (for example `2024_Apple.pdf`). Files such as `2024_Apple-1.pdf` would be stored as a company called "Apple-1".
3. Run:
   ```bash
   python -m ingestion.ingest_documents
   ```
4. Remove `DATABASE_URL` from `.env` again (or comment it out) when you go back to local development.

## 3. Create the Hugging Face Space

1. At huggingface.co, choose **New Space**: SDK **Docker**, hardware **CPU basic (free)**.
2. Open the Space's **Settings -> Variables and secrets** and add:

   | Type | Name | Value |
   |---|---|---|
   | Secret | `DATABASE_URL` | the Neon connection string |
   | Secret | `GEMINI_API_KEY` | your Gemini key |
   | Variable | `GEMINI_MODEL` | for example `gemini-3.8-flash` |
   | Variable | `EMBEDDING_DIM` | `384` |
   | Variable | `UPLOAD_ENABLED` | `false` (recommended for a public demo) |

   To keep uploads available to you only, leave `UPLOAD_ENABLED` as `true` and add a secret
   `UPLOAD_API_KEY`; uploads must then send it in the `X-API-Key` header.

## 4. Connect GitHub to the Space

1. On Hugging Face, create an access token with **write** permission
   (Settings -> Access Tokens).
2. In the GitHub repository open **Settings -> Secrets and variables -> Actions** and add:
   * Secret `HF_TOKEN`: the token from the previous step
   * Variable `HF_SPACE`: `your-username/your-space-name`
3. Push to `main`, or run the workflow by hand from the **Actions** tab (**Run workflow**).
   The workflow checks that the code imports, then pushes a clean copy (without sample PDFs and notes) to the Space.

The first build takes several minutes: it installs the dependencies and downloads the embedding model into the image.

## 5. Verify

* Open `https://<your-username>-<your-space-name>.hf.space`. The dashboard should list your reports.
* Ask the chatbot a question about one of them.
* `/health` returns `{"status": "healthy"}`.

## Things to know

* **Cold starts:** a free Space sleeps after a period of inactivity and takes a short while to wake up.
  Neon also pauses an idle database and wakes it on the next query, so the first request can be slow.
* **Gemini quota:** the free tier has rate limits shared by everyone using your app. This is why uploads are disabled by default for a public demo.
* **Uploaded files are not kept:** the Space's disk is temporary, but the extracted data lives in Neon and survives restarts.
* **Test the image locally** before deploying if you have Docker:
  ```bash
  docker build -t invint .
  docker run --rm -p 8000:7860 --env-file .env invint
  ```
  If your database runs in `docker compose`, set `POSTGRES_HOST=host.docker.internal` in `.env` for this test.

## Troubleshooting

| Problem | Likely cause |
|---|---|
| Space shows "Build error" | Open the **Logs** tab on the Space; usually a typo in a secret name or a failed dependency install |
| App starts but pages fail | `DATABASE_URL` missing or wrong in the Space secrets |
| `stores 384-dimension vectors but EMBEDDING_DIM=...` | `EMBEDDING_DIM` differs from the table; keep it at 384 or drop the table and re-ingest |
| Chat answers with a rate-limit message | Gemini free-tier limit reached; wait a minute |
| Workflow says "skipping deploy" | `HF_TOKEN` secret or `HF_SPACE` variable not set in GitHub |
| Push rejected by Hugging Face | Token lacks write permission, or `HF_SPACE` is misspelled |