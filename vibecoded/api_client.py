"""Make one small, explicit API request to verify local provider settings."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI


ENV_FILE = Path(__file__).resolve().with_name(".env")


def _client_options_from_env() -> dict[str, str]:
    load_dotenv(ENV_FILE, override=False)
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"OPENAI_API_KEY is missing. Add it to {ENV_FILE} or your environment."
        )

    client_options = {"api_key": api_key}
    base_url = os.environ.get("BASE_URL")
    if base_url:
        client_options["base_url"] = base_url
    return client_options


def create_async_client() -> AsyncOpenAI:
    """Create an async client from local environment configuration."""
    return AsyncOpenAI(**_client_options_from_env(), max_retries=0, timeout=60.0)


def check_api_connection(model: str = "gpt-4o-mini") -> str:
    """Send a short test prompt and return the provider's response text."""
    client = OpenAI(**_client_options_from_env())
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Reply with exactly: API connection successful.",
            }
        ],
        temperature=0,
        max_tokens=16,
    )
    content = response.choices[0].message.content
    if content is None:
        raise RuntimeError("The API returned no text content for the test request")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()
    print(check_api_connection(model=args.model))


if __name__ == "__main__":
    main()
