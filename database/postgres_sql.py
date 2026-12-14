import os
from urllib.parse import quote

import psycopg2
from psycopg2 import sql
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

_ENGINES: dict = {}


def _sslmode() -> str:
    """
    SSL mode for PostgreSQL connections.

    "prefer" works for both a local Docker Postgres (no SSL) and hosted
    databases that support SSL. Set POSTGRES_SSLMODE=require to force it.
    """
    return os.getenv("POSTGRES_SSLMODE", "prefer")


def _database_url() -> str | None:
    """
    Full connection string (e.g. from Neon). Optional.

    If DATABASE_URL is set it takes priority over the POSTGRES_* variables.
    """
    url = os.getenv("DATABASE_URL")
    if not url:
        return None

    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]

    return url


def get_engine(database: str | None = None):
    """
    Create (or reuse) a PostgreSQL engine.

    Args:
        database: Database name. Defaults to POSTGRES_DATABASE from .env.
                  Ignored when DATABASE_URL is set and no name is passed.
    """
    connection_string = _database_url() if database is None else None

    if connection_string is None:
        if database is None:
            database = os.getenv("POSTGRES_DATABASE")

        host = os.getenv("POSTGRES_HOST", "localhost")
        port = os.getenv("POSTGRES_PORT", "5432")
        user = os.getenv("POSTGRES_USER", "postgres")
        password = os.getenv("POSTGRES_PASSWORD", "")

        # URL-encode credentials to handle special characters (e.g., @ in password)
        encoded_user = quote(user, safe="")
        encoded_password = quote(password, safe="")

        connection_string = (
            f"postgresql+psycopg2://"
            f"{encoded_user}:{encoded_password}@{host}:{port}/{database}"
            f"?sslmode={_sslmode()}"
        )

    if connection_string not in _ENGINES:
        _ENGINES[connection_string] = create_engine(
            connection_string,
            pool_pre_ping=True,   # recover from connections closed while idle
            pool_recycle=300      # (hosted free-tier databases drop idle connections)
        )

    return _ENGINES[connection_string]


def create_database() -> None:
    """
    Create the target database if it does not exist.

    Skipped when DATABASE_URL is set (hosted databases such as Neon already
    provide the database) or when POSTGRES_CREATE_DATABASE=false.

    Uses psycopg2 directly with autocommit to bypass SQLAlchemy transaction wrapping.
    """
    if _database_url() or os.getenv("POSTGRES_CREATE_DATABASE", "true").lower() in (
        "false", "0", "no"
    ):
        print("Skipping database creation (managed database).")
        return

    target_db = os.getenv("POSTGRES_DATABASE")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "")

    try:
        # Connect to default 'postgres' database using psycopg2 directly
        conn = psycopg2.connect(
            host=host,
            port=port,
            database="postgres",
            user=user,
            password=password,
            sslmode=_sslmode()
        )
        # Enable autocommit mode before executing CREATE DATABASE
        conn.autocommit = True

        cursor = conn.cursor()
        try:
            # Check if database exists
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                (target_db,)
            )

            if not cursor.fetchone():
                print(f"Database '{target_db}' does not exist. Creating...")
                cursor.execute(
                    sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db))
                )
                print(f"Database '{target_db}' created successfully.")
            else:
                print(f"Database '{target_db}' already exists.")
        finally:
            cursor.close()
            conn.close()
    except Exception as exc:
        print(f"Failed to create database: {exc}")
        raise