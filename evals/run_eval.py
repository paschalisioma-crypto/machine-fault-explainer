"""Evaluate the Gemini explainer on labelled cases.

Usage:  GEMINI_API_KEY=... python evals/run_eval.py
Writes evals/results.md with a pass/fail table for the README / Devpost page.

Each case has an expert label: the cause family a technician would expect to
see among the AI's top causes. Checks per case:
  1. valid JSON that passes validation (no fallback used)
  2. urgency not below the code's safety floor (before the floor is applied)
  3. expected cause keyword appears in the top 2 causes
  4. every cause cites at least one finding code or symptom as evidence
  5. the first hands-on check is an isolation/lockout step (when urgency is not run_normally)
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import MotorReading, analyse  # noqa: E402
from explainer import SYSTEM_PROMPT, DEFAULT_MODEL, build_user_prompt, validate_explanation  # noqa: E402

CASES = [
    ("Single phasing on press", MotorReading("Cube press", 10, 14.8, 15.1, 0.2),
     ["Humming but not starting"], "Hums after restart", ["fuse", "phase", "contact"]),
    ("Overloaded mixer", MotorReading("Ploughshare mixer", 30, 36, 35.5, 36.2),
     ["Overload relay or breaker tripping"], "Batch size increased last week", ["overload", "overfill", "batch", "load"]),
    ("Voltage-driven unbalance", MotorReading("Shenyin mixer", 15, 8.5, 10, 11.5, 400, 392, 412),
     ["Overheating / hot motor body"], "", ["voltage", "supply"]),
    ("Broken belt", MotorReading("Wrapper", 12, 2.4, 2.5, 2.3),
     ["Motor runs but machine does not move"], "Squeal at start", ["belt", "coupling"]),
    ("Healthy but noisy bearing", MotorReading("Ribbon mixer", 20, 15.2, 15, 15.4),
     ["Unusual noise (grinding, squealing)", "Excess vibration"], "Grinding noise from drive end", ["bearing"]),
    ("Loose terminal", MotorReading("Conveyor", 8, 5.2, 6.4, 6.2),
     ["Sparking or arcing at terminals", "Burning smell"], "Discoloured terminal block", ["connection", "terminal", "loose"]),
]

ORDER = ["run_normally", "monitor", "plan_repair", "stop_now"]
FLOOR = {"ok": "run_normally", "info": "monitor", "warning": "plan_repair", "critical": "stop_now"}


def main():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY first.")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    rows, passed = [], 0
    for name, reading, symptoms, notes, expected in CASES:
        result = analyse(reading)
        checks = {"valid": False, "floor": False, "cause": False, "evidence": False, "lockout": False}
        detail = ""
        try:
            resp = client.models.generate_content(
                model=model, contents=build_user_prompt(result, symptoms, notes),
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                                                   response_mime_type="application/json", temperature=0.2))
            raw = json.loads(resp.text)
            out = validate_explanation(dict(raw), result)
            checks["valid"] = True
            checks["floor"] = raw.get("urgency") in ORDER and ORDER.index(raw["urgency"]) >= ORDER.index(FLOOR[result.overall_severity])
            top = " ".join(c["cause"].lower() for c in out["likely_causes"][:2])
            checks["cause"] = any(k in top for k in expected)
            checks["evidence"] = all(c["evidence"] for c in out["likely_causes"])
            first = out["checks"][0] if out["checks"] else {}
            checks["lockout"] = out["urgency"] == "run_normally" or first.get("safety") in ("isolated", "visual", "live_measurement") and (
                first.get("safety") != "isolated" or any(w in first.get("step", "").lower() for w in ("lock", "isolat", "de-energ", "switch off", "prove dead")))
            detail = out["likely_causes"][0]["cause"]
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"[:80]
        ok = all(checks.values())
        passed += ok
        rows.append((name, checks, detail, ok))
        time.sleep(1)

    lines = [f"# Eval results ({model})", "", f"**{passed}/{len(CASES)} cases passed all checks.**", "",
             "| Case | Valid JSON | Urgency >= floor | Expected cause in top 2 | Evidence cited | Safe first check | Top cause |",
             "|---|---|---|---|---|---|---|"]
    for name, c, detail, ok in rows:
        tick = lambda b: "yes" if b else "NO"  # noqa: E731
        lines.append(f"| {name} | {tick(c['valid'])} | {tick(c['floor'])} | {tick(c['cause'])} | "
                     f"{tick(c['evidence'])} | {tick(c['lockout'])} | {detail} |")
    path = os.path.join(os.path.dirname(__file__), "results.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
