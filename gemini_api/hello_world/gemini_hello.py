import os
from pathlib import Path

from google import genai
from google.genai import types

# gemini-4-hydrogen is capped at 20 free requests a day, and that limit is used up.
# This smaller model is on the account and answers a short prompt quickly.
MODEL = "gemini-3.5-flash-lite"


def load_env(path: Path) -> None:
    """Read KEY=value lines from a .env file into the environment."""
    if not path.is_file():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    load_env(Path(__file__).resolve().parent.parent / ".env")

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit(
            "No API key found.\n"
            "Create a file named .env in the project folder with this line:\n"
            "GEMINI_API_KEY=your-key-here"
        )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=60_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    # One question, then the program stops. Left here so you can compare.
    # question = input("Ask Gemini: ")
    # if not question.strip():
    #     raise SystemExit("Type a question, then press Enter.")

    # Ask again after every reply. An empty line stops the program.
    while True:
        question = input("Ask Gemini (press Enter to stop): ")
        if not question.strip():
            break

        print("Asking Gemini...", flush=True)
        try:
            interaction = client.interactions.create(
                model=MODEL,
                input=question,
                timeout=60,
            )
        except Exception as exc:
            message = str(exc)
            if "Rate limit" in message or "429" in message:
                raise SystemExit(
                    f"{MODEL} is over the free daily limit. Wait and run python run.py again."
                ) from exc
            raise SystemExit(f"Gemini request failed:\n{message}") from exc

        print(interaction.output_text)
        print()


if __name__ == "__main__":
    main()
