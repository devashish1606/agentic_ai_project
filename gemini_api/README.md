# Guide

## Files

| File | What it is |
|---|---|
| `run.py` | The file you run. It starts the script below. |
| `hello_world/gemini_hello.py` | Sends one prompt to Gemini and prints the reply. |
| `.env` | Your API key. Already created on this machine. Do not share this file. |
| `.env.example` | A blank example of `.env`, with no real key. |
| `requirements.txt` | The library the script needs: `google-genai`. |
| `.gitignore` | Tells git to skip `.env`, `.venv`, and cache files. |
| `.venv` | The installed Python packages. Already created. Do not edit this folder. |

## Run

```bash
cd "/Users/mac/Python & AI/gemini_api"
source .venv/bin/activate
python run.py
```

The reply prints in the terminal.

## What changed and why

1. **The API key left the Python file.** It was written in `gemini_hello.py`. Anyone with that file could use your key. It now lives in `.env`, and the script reads `GEMINI_API_KEY` from there.
2. **The script stops with a clear message if the key is missing.** Before, a missing key produced a long library error.
3. **`requirements.txt` was added.** This records `google-genai==3.9.0`, so the same library can be installed again with `pip install -r requirements.txt`.
4. **`.gitignore` was added.** If you later use git, it keeps the key, the virtual environment, and cache files out of the repo.

The prompt is unchanged: `Explain how AI works in a few words`.

The model is now `gemini-3.5-flash-lite`. `gemini-4-hydrogen` stopped the script because the free plan allows only 20 requests a day, and that limit was already used. The library then retried the error, so the terminal looked frozen.
