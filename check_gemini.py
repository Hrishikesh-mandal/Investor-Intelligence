"""
Check your Gemini setup. Run from the project root:

    python check_gemini.py

1. Lists the Gemini models your key can use (pick a "flash" one for GEMINI_MODEL)
2. Sends one small chat request
3. Sends one structured-output request (the same mechanism KPI extraction uses)
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

from pydantic import BaseModel

from llm.gemini_client import get_chat_completion, get_openai_client, get_structured_completion


class Capital(BaseModel):
    country: str
    capital: str


def main() -> None:
    print("=== 1/3  Models available to your key")
    try:
        names = sorted(m.id.removeprefix("models/") for m in get_openai_client().models.list())
    except Exception as exc:
        sys.exit(f"FAIL: could not list models: {exc}")

    chat_models = [n for n in names if n.startswith("gemini")] or names
    for name in chat_models:
        print("  ", name)
    print(f"\nGEMINI_MODEL in .env: {os.getenv('GEMINI_MODEL')!r}")

    if not os.getenv("GEMINI_MODEL"):
        sys.exit("Set GEMINI_MODEL in .env to one of the names above (a 'flash' model), then run again.")

    print("\n=== 2/3  Plain chat request")
    answer = get_chat_completion("Reply with the single word: ready")
    print("Model replied:", answer.strip()[:100])

    print("\n=== 3/3  Structured output request")
    result = get_structured_completion("What is the capital of France?", Capital)
    print("Parsed:", result)

    print("\nGEMINI CHECKS PASSED.")


if __name__ == "__main__":
    main()