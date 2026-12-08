"""Small shared wrapper around the Gemini API that always returns parsed JSON."""

from __future__ import annotations

import json
import os
from typing import Optional

DEFAULT_MODEL = "gemini-flash-latest"
# Tried in order; the first model that answers is remembered for the session.
# Google retires model names regularly, so a list is safer than one hard-coded name.
CANDIDATE_MODELS = [
    "gemini-flash-latest",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]
_working_model: Optional[str] = None


def active_model() -> Optional[str]:
    return _working_model


class LLMUnavailable(Exception):
    """Raised when there is no key, the call fails, or the reply is not JSON."""


def clean_text(value):
    """Strip em/en dashes from model text (house style) and coerce to str."""
    if value is None:
        return ""
    return str(value).replace("\u2014", ", ").replace("\u2013", "-").strip()


def _short(msg: str, exc: Exception) -> str:
    """Turn long SDK errors into a short reason the UI can show."""
    low = msg.lower()
    if "api key not valid" in low or "api_key_invalid" in low or "permission_denied" in low:
        return "API key not valid"
    if "resource_exhausted" in low or "429" in msg or "quota" in low:
        return "Gemini quota reached, try again in a minute"
    return f"{type(exc).__name__}: {msg[:100]}"


def gemini_json(system: str, parts: list, api_key: Optional[str] = None,
                model: Optional[str] = None, temperature: float = 0.2) -> dict:
    """Call Gemini with text and/or image parts and return a JSON object.

    parts: list of str, or (bytes, mime_type) tuples for images.
    """
    global _working_model
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise LLMUnavailable("no API key set")
    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        raise LLMUnavailable("google-genai not installed") from exc

    contents = []
    for p in parts:
        if isinstance(p, tuple):
            data, mime = p
            contents.append(types.Part.from_bytes(data=data, mime_type=mime))
        else:
            contents.append(p)
    config = types.GenerateContentConfig(system_instruction=system,
                                         response_mime_type="application/json",
                                         temperature=temperature)
    client = genai.Client(api_key=api_key)

    preferred = model or os.environ.get("GEMINI_MODEL")
    order = [m for m in [preferred, _working_model] if m] + [m for m in CANDIDATE_MODELS
                                                              if m not in (preferred, _working_model)]
    last_error = "no model available"
    for name in order:
        try:
            resp = client.models.generate_content(model=name, contents=contents, config=config)
        except Exception as exc:
            msg = str(exc)
            last_error = f"{type(exc).__name__}: {msg[:120]}"
            # Model retired or unknown for this key: try the next one. Anything else
            # (bad key, quota, network) will fail the same way on every model, so stop.
            if "NOT_FOUND" in msg or "404" in msg or "no longer available" in msg or "not found" in msg.lower():
                continue
            raise LLMUnavailable(_short(msg, exc)) from exc
        _working_model = name
        try:
            data = json.loads(resp.text)
        except Exception as exc:
            raise LLMUnavailable("reply was not valid JSON") from exc
        break
    else:
        raise LLMUnavailable(last_error)
    if not isinstance(data, dict):
        raise LLMUnavailable("reply was not a JSON object")
    return data
