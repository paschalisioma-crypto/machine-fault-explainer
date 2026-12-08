"""Turns computed findings + technician symptoms into a ranked fault explanation.

Primary path: Google Gemini, asked for strict JSON and grounded in the
findings from analysis.py. Fallback path: a small rule-based explainer, used
when no API key is set or the API call fails, so the app always answers.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from analysis import AnalysisResult

DEFAULT_MODEL = "gemini-2.5-flash"

SYMPTOMS = [
    "Overheating / hot motor body",
    "Overload relay or breaker tripping",
    "Humming but not starting",
    "Unusual noise (grinding, squealing)",
    "Excess vibration",
    "Burning smell",
    "Slow or weak running",
    "Motor runs but machine does not move",
    "Sparking or arcing at terminals",
]

MACHINES = [
    "Ribbon mixer",
    "Ploughshare mixer",
    "Shenyin mixer",
    "Cube press",
    "Wrapper",
    "Pakona (sachet packer)",
    "Conveyor",
    "Pump",
    "Fan / blower",
    "Other",
]

SYSTEM_PROMPT = """You are a careful industrial maintenance assistant for three-phase \
induction motors in a factory. A technician gives you: the machine, observed \
symptoms, free-text notes, and FINDINGS that were already computed in code from \
measured phase currents (and sometimes voltages).

Rules:
1. The computed findings and numbers are ground truth. Never recalculate, change \
or contradict them. Quote numbers exactly as given.
2. Rank 2 to 4 likely causes. For each, say which finding codes and symptoms \
support it in "evidence". Do not invent measurements that were not provided.
3. If symptoms and findings disagree, say so in "uncertainty".
4. Checks must be practical, ordered, and start with isolation: any check inside \
a panel or on the motor must happen after lockout/tagout and proving dead, \
unless it is a live measurement that a qualified person makes with a suitable meter.
5. Write in plain English a maintenance technician understands. No em dashes.
6. You are giving suggestions to verify on site, not a final diagnosis.

Return ONLY JSON matching this shape:
{
  "summary": "one or two sentences",
  "urgency": "run_normally" | "monitor" | "plan_repair" | "stop_now",
  "likely_causes": [
    {"cause": "...", "likelihood": "high" | "medium" | "low",
     "evidence": ["finding code or symptom", "..."], "why": "..."}
  ],
  "checks": [{"step": "...", "safety": "isolated" | "live_measurement" | "visual"}],
  "log_next": ["what to record next time"],
  "uncertainty": "what could make this wrong"
}"""


def build_user_prompt(result: AnalysisResult, symptoms: list[str], notes: str) -> str:
    r = result.reading
    payload = {
        "machine": r.machine,
        "rated_current_A": r.rated_current,
        "phase_currents_A": {"L1": r.l1, "L2": r.l2, "L3": r.l3},
        "line_voltages_V": (
            {"V12": r.v12, "V23": r.v23, "V31": r.v31} if r.v12 is not None else None
        ),
        "computed": {
            "average_current_A": round(result.avg_current, 2),
            "current_unbalance_pct": round(result.current_unbalance_pct, 1),
            "load_pct_of_rated": round(result.load_ratio * 100, 0),
            "voltage_unbalance_pct": (
                round(result.voltage_unbalance_pct, 1)
                if result.voltage_unbalance_pct is not None else None
            ),
            "overall_severity": result.overall_severity,
        },
        "findings": [
            {"code": f.code, "severity": f.severity, "title": f.title, "detail": f.detail}
            for f in result.findings
        ],
        "symptoms": symptoms,
        "technician_notes": notes.strip()[:1500],
    }
    return json.dumps(payload, indent=2)


VALID_URGENCY = {"run_normally", "monitor", "plan_repair", "stop_now"}


def _clean(text: str) -> str:
    return text.replace("\u2014", ", ").replace("\u2013", "-") if isinstance(text, str) else text


def validate_explanation(data: dict, result: AnalysisResult) -> dict:
    """Make the model output safe to display, and never less urgent than the code."""
    if not isinstance(data, dict):
        raise ValueError("Model output is not a JSON object")
    out = {
        "summary": _clean(str(data.get("summary", ""))).strip(),
        "urgency": data.get("urgency") if data.get("urgency") in VALID_URGENCY else "monitor",
        "likely_causes": [],
        "checks": [],
        "log_next": [_clean(str(x)) for x in data.get("log_next", [])][:6],
        "uncertainty": _clean(str(data.get("uncertainty", ""))).strip(),
    }
    for c in data.get("likely_causes", [])[:4]:
        if isinstance(c, dict) and c.get("cause"):
            out["likely_causes"].append({
                "cause": _clean(str(c["cause"])),
                "likelihood": c.get("likelihood") if c.get("likelihood") in {"high", "medium", "low"} else "medium",
                "evidence": [_clean(str(e)) for e in c.get("evidence", [])][:6],
                "why": _clean(str(c.get("why", ""))),
            })
    for s in data.get("checks", [])[:8]:
        if isinstance(s, dict) and s.get("step"):
            out["checks"].append({
                "step": _clean(str(s["step"])),
                "safety": s.get("safety") if s.get("safety") in {"isolated", "live_measurement", "visual"} else "isolated",
            })
    if not out["summary"] or not out["likely_causes"]:
        raise ValueError("Model output missing summary or causes")

    # Safety floor: the AI may raise urgency, never lower it below the code's verdict.
    floor = {"ok": "run_normally", "info": "monitor", "warning": "plan_repair", "critical": "stop_now"}[result.overall_severity]
    order = ["run_normally", "monitor", "plan_repair", "stop_now"]
    if order.index(out["urgency"]) < order.index(floor):
        out["urgency"] = floor
        out["urgency_raised_by_rules"] = True
    return out


# ---------------------------------------------------------------- fallback

_RULES = {
    "SINGLE_PHASING": [
        ("Blown fuse or open phase upstream", "high"),
        ("Burnt or pitted contactor contact", "high"),
        ("Loose or burnt terminal connection", "medium"),
    ],
    "CURRENT_UNBALANCE": [
        ("Supply voltage unbalance", "high"),
        ("High-resistance connection on one phase", "medium"),
        ("Stator winding fault (turn-to-turn)", "low"),
    ],
    "OVERLOAD": [
        ("Mechanical overload: jammed or overfilled machine", "high"),
        ("Worn or dry bearings adding drag", "medium"),
        ("Low supply voltage raising current", "low"),
    ],
    "ABOVE_RATED": [
        ("Machine loaded above design (overfilled batch)", "medium"),
        ("Bearing or gearbox drag", "medium"),
    ],
    "UNDERLOAD": [
        ("Broken or slipping belt / sheared coupling", "medium"),
        ("Machine empty or idling (normal)", "medium"),
    ],
    "VOLTAGE_UNBALANCE": [
        ("Unbalanced single-phase loads on the supply", "medium"),
    ],
    "NO_CURRENT": [
        ("Supply off, tripped breaker or open overload relay", "high"),
        ("Control circuit fault (start/stop, coil)", "medium"),
    ],
}

_CHECKS = {
    "SINGLE_PHASING": "Isolate, lock out and prove dead. Check the three fuses and the contactor main contacts for pitting or burning.",
    "CURRENT_UNBALANCE": "Measure the three line voltages at the motor terminals (live, qualified person). Then isolate and tighten all terminal connections.",
    "OVERLOAD": "Isolate the motor. Check the machine for jams, overfill, and turn the shaft by hand to feel for bearing drag.",
    "ABOVE_RATED": "Compare the batch size with the machine's design load. Listen and feel for bearing or gearbox drag.",
    "UNDERLOAD": "With the motor isolated, inspect belts, couplings and keys between the motor and the machine.",
    "VOLTAGE_UNBALANCE": "Record voltages at the distribution board and report the unbalance to the electrical supervisor.",
    "NO_CURRENT": "Check the supply breaker, fuses and overload relay, then the control circuit (start button, contactor coil).",
}


def fallback_explanation(result: AnalysisResult, symptoms: list[str], notes: str) -> dict:
    codes = [f.code for f in result.findings]
    causes, checks = [], [{"step": "Apply lockout/tagout before opening any panel or touching the motor.", "safety": "isolated"}]
    for code in codes:
        for cause, likelihood in _RULES.get(code, []):
            causes.append({"cause": cause, "likelihood": likelihood, "evidence": [code], "why": "Rule-based match for this finding."})
        if code in _CHECKS:
            checks.append({"step": _CHECKS[code], "safety": "isolated"})
    if "Excess vibration" in symptoms or "Unusual noise (grinding, squealing)" in symptoms:
        causes.append({"cause": "Bearing wear or misalignment", "likelihood": "medium", "evidence": ["symptom"], "why": "Noise or vibration reported."})
        checks.append({"step": "Check alignment and bearing condition; feel for play in the shaft.", "safety": "isolated"})
    if not causes:
        causes.append({"cause": "No electrical fault indicated by the readings", "likelihood": "medium", "evidence": ["NORMAL"], "why": "Currents are balanced and within rating."})
    urgency = {"ok": "run_normally", "info": "monitor", "warning": "plan_repair", "critical": "stop_now"}[result.overall_severity]
    return {
        "summary": f"{result.findings[0].title}. Offline rule-based explanation (AI unavailable).",
        "urgency": urgency,
        "likely_causes": causes[:4],
        "checks": checks[:6],
        "log_next": ["Phase currents L1/L2/L3 at the same load", "Line voltages at the motor terminals", "Motor body temperature"],
        "uncertainty": "Rule-based only: does not read your notes or combine evidence the way the AI mode does.",
    }


# ---------------------------------------------------------------- Gemini

def explain(result: AnalysisResult, symptoms: list[str], notes: str,
            api_key: Optional[str] = None, model: Optional[str] = None) -> tuple[dict, str]:
    """Return (explanation, source) where source is 'gemini' or 'fallback: reason'."""
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return fallback_explanation(result, symptoms, notes), "fallback: no API key set"
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
            contents=build_user_prompt(result, symptoms, notes),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        data = json.loads(resp.text)
        return validate_explanation(data, result), "gemini"
    except Exception as exc:  # network, quota, bad JSON, validation
        return fallback_explanation(result, symptoms, notes), f"fallback: {type(exc).__name__}"
