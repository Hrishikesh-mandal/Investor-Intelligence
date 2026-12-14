"""
Gemini client (replaces llm/azure_openai.py).

Uses the standard `openai` SDK against Gemini's OpenAI-compatible endpoint, so
no extra package is needed.

Env vars (.env):
    GEMINI_API_KEY             required (get one in Google AI Studio)
    GEMINI_MODEL               required, e.g. a current "flash" model.
                               Run `python check_gemini.py` to list the names your key can use.
    GEMINI_BASE_URL            optional, default: Gemini's OpenAI-compatible endpoint
    GEMINI_MAX_RETRIES         optional, default 5 (automatic retry with backoff on 429/5xx)
    GEMINI_TIMEOUT_SECONDS     optional, default 120
    GEMINI_REASONING_EFFORT    optional: "low", "medium" or "high" (not all models accept every value)
"""

import json
import os
import re
from functools import lru_cache

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
SYSTEM_PROMPT = "You are an expert financial analyst."


def get_chat_model() -> str:
    """Model name from GEMINI_MODEL (a leading 'models/' is removed)."""
    model = os.getenv("GEMINI_MODEL", "").strip()
    if not model:
        raise RuntimeError(
            "GEMINI_MODEL is not set. Add it to your .env file "
            "(run `python check_gemini.py` to see the model names your key can use)."
        )
    return model.removeprefix("models/")


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    """
    Create the Gemini client (OpenAI SDK pointed at Gemini).

    The function name is kept so existing imports keep working.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Create a key in Google AI Studio and add it to .env."
        )

    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("GEMINI_BASE_URL", DEFAULT_BASE_URL),
        max_retries=int(os.getenv("GEMINI_MAX_RETRIES", "5")),
        timeout=float(os.getenv("GEMINI_TIMEOUT_SECONDS", "120")),
    )


def _extra_kwargs() -> dict:
    effort = os.getenv("GEMINI_REASONING_EFFORT", "").strip()
    return {"reasoning_effort": effort} if effort else {}


def _friendly(exc: Exception) -> Exception:
    """Turn common API errors into short, actionable messages."""
    if isinstance(exc, openai.RateLimitError):
        return RuntimeError(
            "Gemini rate limit reached (free tier). Wait a minute and try again."
        )
    if isinstance(exc, openai.AuthenticationError):
        return RuntimeError("Gemini rejected the API key. Check GEMINI_API_KEY in .env.")
    if isinstance(exc, openai.PermissionDeniedError):
        return RuntimeError("Gemini denied access. Check the API key and that the API is enabled.")
    if isinstance(exc, openai.NotFoundError):
        return RuntimeError(
            f"Gemini model {os.getenv('GEMINI_MODEL')!r} was not found. "
            "Run `python check_gemini.py` to list valid model names."
        )
    return exc


def get_chat_completion(
    prompt: str,
    system: str = SYSTEM_PROMPT,
    model: str | None = None
) -> str:
    """
    Plain text answer from Gemini.

    Args:
        prompt: User prompt (include any retrieved context in it).
        system: System prompt.
        model: Overrides GEMINI_MODEL.

    Returns:
        Answer text.
    """
    client = get_openai_client()

    try:
        response = client.chat.completions.create(
            model=model or get_chat_model(),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            **_extra_kwargs(),
        )
    except (openai.APIStatusError, openai.APIConnectionError) as exc:
        raise _friendly(exc) from exc

    return response.choices[0].message.content or ""


def _parse_json_text(text: str, response_model: type[BaseModel]) -> BaseModel:
    """Parse a JSON-only model answer (tolerates ```json fences and extra text)."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)

    match = re.search(r"\{.*\}", cleaned, re.S)
    json_text = match.group(0) if match else cleaned

    # Explicit 'null' answers: return an empty model instance
    if json_text.strip() in ("null", "None", ""):
        return response_model.model_construct()

    try:
        return response_model.model_validate_json(json_text)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to parse JSON response: {exc}\nRaw output:\n{text}"
        ) from exc


def _json_fallback(
    client: OpenAI,
    model: str,
    prompt: str,
    response_model: type[BaseModel]
) -> BaseModel:
    """JSON-mode fallback: the schema goes into the prompt, the answer is validated by pydantic."""
    schema = json.dumps(response_model.model_json_schema(), indent=2)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{prompt}\n\nReturn ONLY a JSON object that matches this JSON schema "
                f"(no markdown, no commentary):\n{schema}"
            ),
        },
    ]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            **_extra_kwargs(),
        )
    except openai.BadRequestError:
        # JSON mode itself not accepted: ask for plain text and parse it.
        response = client.chat.completions.create(
            model=model, messages=messages, **_extra_kwargs()
        )

    text = response.choices[0].message.content or ""
    print("[debug] Fallback raw text response:\n", text)
    return _parse_json_text(text, response_model)


def get_structured_completion(
    prompt: str,
    response_model: type[BaseModel],
    model: str | None = None
) -> BaseModel:
    """
    Generate structured output.

    Tries Gemini's structured output first; if the schema is rejected or the
    answer does not validate, retries in JSON mode with the schema in the prompt.

    Args:
        prompt: Input prompt.
        response_model: Pydantic response model.
        model: Overrides GEMINI_MODEL.

    Returns:
        Parsed response model.
    """
    model = model or get_chat_model()
    client = get_openai_client()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    try:
        response = client.beta.chat.completions.parse(
            model=model,
            messages=messages,
            response_format=response_model,
            **_extra_kwargs(),
        )

        parsed = response.choices[0].message.parsed
        if parsed is not None:
            print("[debug] Structured parsed output:", parsed)
            return parsed

        print("[debug] Structured response had no parsed output; using JSON fallback")

    except (openai.BadRequestError, ValidationError) as exc:
        print(f"[debug] Structured output not usable ({type(exc).__name__}); using JSON fallback")
    except (openai.APIStatusError, openai.APIConnectionError) as exc:
        raise _friendly(exc) from exc

    try:
        return _json_fallback(client, model, prompt, response_model)
    except (openai.APIStatusError, openai.APIConnectionError) as exc:
        raise _friendly(exc) from exc