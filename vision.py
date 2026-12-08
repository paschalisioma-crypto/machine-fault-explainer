"""Gemini vision: read a motor nameplate, and inspect a photo for visible damage."""

from __future__ import annotations

from typing import Optional

from llm import LLMUnavailable, clean_text, gemini_json

NAMEPLATE_PROMPT = """You read photos of electric motor nameplates.
Extract only values you can actually read. If a value is not visible or unreadable, use null.
Many nameplates list two voltages and two currents (for example 230/400 V, 12.5/7.2 A for
delta/star). Report all pairs in "voltage_options" and "current_options", and set
"rated_current_A" to the current that matches 400 V (or the highest common voltage shown)
and explain the choice in "notes". No em dashes.

Return ONLY JSON:
{
  "manufacturer": str|null, "model": str|null,
  "power_kW": number|null, "rated_current_A": number|null, "voltage_V": number|null,
  "voltage_options": [str], "current_options": [str],
  "frequency_Hz": number|null, "rpm": number|null, "power_factor": number|null,
  "phases": 1|3|null, "connection": "star"|"delta"|"star/delta"|null,
  "insulation_class": str|null, "ip_rating": str|null, "service_factor": number|null,
  "is_nameplate": true|false,
  "confidence": "high"|"medium"|"low",
  "notes": str
}"""

INSPECT_PROMPT = """You are an experienced industrial electrician looking at a photo taken by a
maintenance technician (motor, terminal box, contactor, cable, panel, belt or coupling).
Describe only what is visible. Do not guess hidden faults. If the photo is unclear, say so
and lower confidence. Mention safety hazards first. No em dashes.

Return ONLY JSON:
{
  "what_it_shows": str,
  "visible_issues": [{"issue": str, "severity": "low"|"medium"|"high", "evidence": str}],
  "safety_hazards": [str],
  "suggested_checks": [str],
  "confidence": "high"|"medium"|"low"
}"""

# Plausible ranges for typical factory motors; values outside are discarded, not trusted.
RANGES = {
    "power_kW": (0.05, 1000),
    "rated_current_A": (0.05, 2000),
    "voltage_V": (100, 11000),
    "frequency_Hz": (40, 70),
    "rpm": (100, 4000),
    "power_factor": (0.1, 1.0),
    "service_factor": (1.0, 1.5),
}


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SIDE_PX = 1600


def prepare_image(image: bytes, mime: str) -> tuple[bytes, str]:
    """Reject huge uploads and shrink big photos before sending them.

    Phone photos are often 4 to 12 MB. A nameplate is readable at 1600 px, and a
    smaller image is faster, cheaper and less likely to time out.
    """
    if len(image) > MAX_UPLOAD_BYTES:
        raise LLMUnavailable("photo is larger than 10 MB, please use a smaller one")
    try:
        from io import BytesIO

        from PIL import Image, ImageOps

        img = Image.open(BytesIO(image))
        img = ImageOps.exif_transpose(img)  # respect phone rotation
        if max(img.size) <= MAX_SIDE_PX and len(image) < 1_500_000:
            return image, mime
        img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
        out = BytesIO()
        img.convert("RGB").save(out, format="JPEG", quality=88)
        return out.getvalue(), "image/jpeg"
    except LLMUnavailable:
        raise
    except Exception as exc:
        raise LLMUnavailable("could not open that file as an image") from exc


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def validate_nameplate(data: dict) -> dict:
    out = {k: clean_text(data.get(k)) or None for k in
           ("manufacturer", "model", "connection", "insulation_class", "ip_rating")}
    rejected = []
    for k, (lo, hi) in RANGES.items():
        v = _num(data.get(k))
        if v is not None and not (lo <= v <= hi):
            rejected.append(f"{k}={v}")
            v = None
        out[k] = v
    out["phases"] = data.get("phases") if data.get("phases") in (1, 3) else None
    out["voltage_options"] = [clean_text(x) for x in data.get("voltage_options", [])][:4]
    out["current_options"] = [clean_text(x) for x in data.get("current_options", [])][:4]
    out["is_nameplate"] = bool(data.get("is_nameplate", True))
    out["confidence"] = data.get("confidence") if data.get("confidence") in ("high", "medium", "low") else "low"
    notes = clean_text(data.get("notes"))
    if rejected:
        notes = (notes + " " if notes else "") + f"Discarded implausible values: {', '.join(rejected)}."
        out["confidence"] = "low"
    out["notes"] = notes

    # Cross-check: P = sqrt(3) * V * I * pf * efficiency. With efficiency 0.75 to 0.97,
    # a reading far outside that band suggests a misread digit.
    p, v, i, pf = out["power_kW"], out["voltage_V"], out["rated_current_A"], out["power_factor"]
    out["consistency"] = None
    if p and v and i and out["phases"] != 1:
        implied_eff = (p * 1000) / (1.732 * v * i * (pf or 0.85))
        out["consistency"] = round(implied_eff, 2)
        if not (0.6 <= implied_eff <= 1.05):
            out["notes"] = (out["notes"] + " " if out["notes"] else "") + (
                f"kW, V and A do not agree (implied efficiency {implied_eff:.2f}); "
                "please check the rated current by eye.")
            out["confidence"] = "low"
    return out


def validate_inspection(data: dict) -> dict:
    issues = []
    for it in data.get("visible_issues", [])[:6]:
        if isinstance(it, dict) and it.get("issue"):
            issues.append({
                "issue": clean_text(it["issue"]),
                "severity": it.get("severity") if it.get("severity") in ("low", "medium", "high") else "medium",
                "evidence": clean_text(it.get("evidence")),
            })
    return {
        "what_it_shows": clean_text(data.get("what_it_shows")),
        "visible_issues": issues,
        "safety_hazards": [clean_text(x) for x in data.get("safety_hazards", [])][:5],
        "suggested_checks": [clean_text(x) for x in data.get("suggested_checks", [])][:5],
        "confidence": data.get("confidence") if data.get("confidence") in ("high", "medium", "low") else "low",
    }


def read_nameplate(image: bytes, mime: str, api_key: Optional[str] = None, model: Optional[str] = None,
                   limiter=None) -> dict:
    image, mime = prepare_image(image, mime)
    data = gemini_json(NAMEPLATE_PROMPT, [(image, mime), "Read this nameplate."], api_key, model, 0.0,
                       limiter=limiter)
    return validate_nameplate(data)


def inspect_photo(image: bytes, mime: str, context: str = "", api_key: Optional[str] = None,
                  model: Optional[str] = None, limiter=None) -> dict:
    image, mime = prepare_image(image, mime)
    data = gemini_json(INSPECT_PROMPT, [(image, mime), f"Context from the technician: {context or 'none'}"],
                       api_key, model, 0.2, limiter=limiter)
    return validate_inspection(data)


__all__ = ["read_nameplate", "inspect_photo", "validate_nameplate", "validate_inspection", "LLMUnavailable"]
