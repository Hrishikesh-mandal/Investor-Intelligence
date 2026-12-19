"""
Gemini client (replaces llm/azure_openai.py).

Uses the standard `openai` SDK against Gemini's OpenAI-compatible endpoint, so
no extra package is needed.

Env vars (.env):
    GEMINI_API_KEY             required (get one in Google AI Studio)
    GEMINI_MODEL               required, e.g. a current "flash" model.
                               Run `python check_gemini.py` to list the model names your key can use.
    GEMINI_FALLBACK_MODELS     optional, comma-separated models to try when GEMINI_MODEL is
                               overloaded (HTTP 503/5xx), rate limited (429) or times out
    GEMINI_BASE_URL            optional, default: Gemini's OpenAI-compatible endpoint
    GEMINI_MAX_RETRIES         optional, default 5 (automatic retry with backoff, per model)
    GEMINI_TIMEOUT_SECONDS     optional, default 120
    GEMINI_REASONING_EFFORT    optional: "low", "medium" or "high" (not all models accept every value)
"""

import json
import os
import re
import time
from functools import lru_cache

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
SYSTEM_PROMPT = "You are an expert financial analyst."

# Errors that mean "this model is busy or slow right now", so another model may work
_CAPACITY_ERRORS = (openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError)


def _clean_model_name(name: str) -> str:
    return name.strip().removeprefix("models/")


def get_chat_model() -> str:
    """Model name from GEMINI_MODEL (a leading 'models/' is removed)."""
    model = _clean_model_name(os.getenv("GEMINI_MODEL", ""))
    if not model:
        raise RuntimeError(
            "GEMINI_MODEL is not set. Add it to your .env file "
            "(run `python check_gemini.py` to see the model names your key can use)."
        )
    return model


def get_model_chain(model: str | None = None) -> list[str]:
    """The model to use first, followed by the configured fallback models (no duplicates)."""
    chain = [_clean_model_name(model) if model else get_chat_model()]

    for name in os.getenv("GEMINI_FALLBACK_MODELS", "").split(","):
        name = _clean_model_name(name)
        if name and name not in chain:
            chain.append(name)

    return chain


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
    if isinstance(exc, openai.APITimeoutError):
        return RuntimeError(
            "Gemini took too long to answer (timeout). Try again, or raise "
            "GEMINI_TIMEOUT_SECONDS in .env."
        )
    if isinstance(exc, openai.RateLimitError):
        return RuntimeError(
            "Gemini rate limit reached (free tier). Wait a minute and try again."
        )
    if isinstance(exc, openai.InternalServerError):
        return RuntimeError(
            "Gemini is overloaded right now (server error). Try again in a few minutes, "
            "or set GEMINI_FALLBACK_MODELS in .env to use another model automatically."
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


def _with_model_fallback(call, model: str | None = None):
    """
    Run call(model_name), moving to the next configured model when one is
    overloaded, rate limited or timing out. Other errors are raised right away.
    """
    models = get_model_chain(model)

    for index, name in enumerate(models):
        try:
            return call(name)
        except _CAPACITY_ERRORS as exc:
            if index < len(models) - 1:
                print(f"[debug] Model {name!r} unavailable ({type(exc).__name__}); "
                      f"trying {models[index + 1]!r}")
                continue
            raise _friendly(exc) from exc
        except (openai.APIStatusError, openai.APIConnectionError) as exc:
            raise _friendly(exc) from exc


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

    def call(model_name: str) -> str:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            **_extra_kwargs(),
        )
        return response.choices[0].message.content or ""

    return _with_model_fallback(call, model)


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
    If the model is overloaded, rate limited or times out, the models in
    GEMINI_FALLBACK_MODELS are tried in order.

    Args:
        prompt: Input prompt.
        response_model: Pydantic response model.
        model: Overrides GEMINI_MODEL.

    Returns:
        Parsed response model.
    """
    client = get_openai_client()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    def call(model_name: str) -> BaseModel:
        started = time.perf_counter()

        try:
            response = client.beta.chat.completions.parse(
                model=model_name,
                messages=messages,
                response_format=response_model,
                **_extra_kwargs(),
            )

            parsed = response.choices[0].message.parsed
            if parsed is not None:
                print("[debug] Structured parsed output:", parsed)
                print(f"[debug] Gemini ({model_name}) structured call took "
                      f"{time.perf_counter() - started:.1f}s")
                return parsed

            print("[debug] Structured response had no parsed output; using JSON fallback")

        except (openai.BadRequestError, ValidationError) as exc:
            print(f"[debug] Structured output not usable ({type(exc).__name__}); using JSON fallback")

        result = _json_fallback(client, model_name, prompt, response_model)
        print(f"[debug] Gemini ({model_name}) call (including fallback) took "
              f"{time.perf_counter() - started:.1f}s")
        return result

    return _with_model_fallback(call, model)