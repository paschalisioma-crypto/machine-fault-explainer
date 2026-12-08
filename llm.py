"""Small shared wrapper around the Gemini API that always returns parsed JSON."""

from __future__ import annotations

import json
import os
from typing import Optional

DEFAULT_MODEL = "gemini-2.5-flash"


class LLMUnavailable(Exception):
    """Raised when there is no key, the call fails, or the reply is not JSON."""


def clean_text(value):
    """Strip em/en dashes from model text (house style) and coerce to str."""
    if value is None:
        return ""
    return str(value).replace("\u2014", ", ").replace("\u2013", "-").strip()


def gemini_json(system: str, parts: list, api_key: Optional[str] = None,
                model: Optional[str] = None, temperature: float = 0.2) -> dict:
    """Call Gemini with text and/or image parts and return a JSON object.

    parts: list of str, or (bytes, mime_type) tuples for images.
    """
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise LLMUnavailable("no API key set")
    try:
        from google import genai
        from google.genai import types

        contents = []
        for p in parts:
            if isinstance(p, tuple):
                data, mime = p
                contents.append(types.Part.from_bytes(data=data, mime_type=mime))
            else:
                contents.append(p)
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                temperature=temperature,
            ),
        )
        data = json.loads(resp.text)
    except Exception as exc:
        raise LLMUnavailable(f"{type(exc).__name__}: {str(exc)[:120]}") from exc
    if not isinstance(data, dict):
        raise LLMUnavailable("reply was not a JSON object")
    return data
