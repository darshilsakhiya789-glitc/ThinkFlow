"""One Gemini helper: private keys, bounded retries and optional fallback."""
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

load_dotenv(Path(__file__).with_name(".env"))


class GeminiError(Exception):
    """Safe messages for the UI (never display keys or raw API responses)."""


def credentials():
    keys = [os.getenv("GEMINI_API_KEY", "").strip(),
            os.getenv("GEMINI_API_KEY_2", "").strip()]
    return list(dict.fromkeys(key for key in keys if key and
                              not key.startswith("your_")))


def generate(system, prompt, json_mode=False, on_chunk=None):
    """Stream actual Gemini chunks, and return the complete text for storage."""
    keys = credentials()
    if not keys:
        raise GeminiError("Add your Gemini API key to the .env file and restart.")

    models = list(dict.fromkeys(filter(None, [
        os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
        os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    ])))
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0.2,
        max_output_tokens=4096,
        response_mime_type="application/json" if json_mode else "text/plain",
    )
    last_status = None
    # Do not keep retrying endlessly or silently switch to a paid provider.
    for model in models:
        for key in keys:
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=45000)
            )
            try:
                for attempt in range(2):
                    pieces = []
                    try:
                        # Do not simulate typing: the API sends chunks as it generates.
                        for chunk in client.models.generate_content_stream(
                                model=model, contents=prompt, config=config):
                            text = chunk.text or ""
                            if text:
                                pieces.append(text)
                                if on_chunk:
                                    on_chunk(text)
                        answer = "".join(pieces).strip()
                        if not answer:
                            raise GeminiError("Gemini returned no text. Try rephrasing.")
                        return answer, model
                    except errors.APIError as error:
                        if pieces:
                            raise GeminiError("The response was interrupted. Retry the question.")
                        last_status = getattr(error, "code", None)
                        if last_status in (500, 502, 503, 504) and attempt == 0:
                            time.sleep(2)
                            continue
                        if last_status in (400, 401, 403, 404, 429, 500, 502, 503, 504):
                            break
                        raise GeminiError("Gemini could not process this request.")
                    except (TimeoutError, OSError):
                        if pieces:
                            raise GeminiError("The response was interrupted. Retry the question.")
                        last_status = "network"
                        if attempt == 0:
                            time.sleep(2)
                            continue
                        break
                    except GeminiError:
                        raise
                    except Exception:
                        # Never mix a partially streamed answer with a fallback model.
                        if pieces:
                            raise GeminiError("The response was interrupted. Retry the question.")
                        last_status = "network"
                        break
            finally:
                client.close()

    if last_status == 429:
        raise GeminiError("Gemini quota/rate limit reached (429). Wait or check AI Studio quotas.")
    if last_status in (500, 502, 503, 504):
        raise GeminiError("Gemini is temporarily unavailable (server error). Retry later.")
    if last_status in (400, 401, 403, 404):
        raise GeminiError("Gemini key or model is not available. Check .env and AI Studio.")
    raise GeminiError("Could not connect to Gemini. Check the internet and retry.")
