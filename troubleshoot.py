"""Guided troubleshooting: the AI proposes the next best check, the technician
reports what they found, and the AI re-ranks the possible causes until the
fault is confirmed. An offline rule-based engine follows the same protocol
when Gemini is not available.
"""

from __future__ import annotations

import json
from typing import Optional

from analysis import AnalysisResult
from llm import LLMUnavailable, clean_text, gemini_json

MAX_STEPS = 8
URGENCY = ["run_normally", "monitor", "plan_repair", "stop_now"]
FLOOR = {"ok": "run_normally", "info": "monitor", "warning": "plan_repair", "critical": "stop_now"}
DEFAULT_OPTIONS = ["Fault found", "Looks OK", "Can't check"]

SYSTEM = """You are guiding a factory maintenance technician through fault finding on a
three-phase induction motor and the machine it drives, one check at a time.

You receive: computed electrical FINDINGS (ground truth, never recalculate or contradict),
symptoms, notes, optional photo findings, and the HISTORY of checks already done with the
technician's answers.

Each turn:
1. Update the probability (0 to 100, summing to about 100) of 2 to 5 candidate causes,
   using every answer in HISTORY. A cause whose check came back OK should drop sharply.
2. Choose the single NEXT check that best separates the top causes, weighing how quick and
   safe it is. Never repeat a check already in HISTORY.
3. Any check inside a panel, terminal box or on the motor must say to isolate, lock out and
   prove dead first, unless it is a live measurement for a qualified person with a meter.
4. Give 2 to 4 short answer options the technician can tap, at most 3 words each (for example
   "All fuses OK", "One fuse blown", "Can't check").
5. Set "resolved": true only when an answer in HISTORY directly confirms a cause. Then give
   "root_cause", ordered "fix" steps, likely "parts", and set "next_check" to null.
6. Plain English, no em dashes. These are suggestions to verify, not a final verdict.

Return ONLY JSON:
{
  "summary": str,
  "urgency": "run_normally"|"monitor"|"plan_repair"|"stop_now",
  "hypotheses": [{"cause": str, "probability": number, "evidence": [str]}],
  "next_check": {"question": str, "how": str, "safety": "isolated"|"live_measurement"|"visual",
                 "options": [str]} | null,
  "resolved": bool,
  "root_cause": str|null,
  "fix": [str],
  "parts": [str]
}"""


# ------------------------------------------------------------------ validation

def normalise(state: dict, result: AnalysisResult, history: list) -> dict:
    """Make any engine output safe and consistent for the UI."""
    hyps = []
    for h in state.get("hypotheses", [])[:5]:
        if isinstance(h, dict) and h.get("cause"):
            try:
                p = max(0.0, float(h.get("probability", 0)))
            except (TypeError, ValueError):
                p = 0.0
            hyps.append({"cause": clean_text(h["cause"]), "probability": p,
                         "evidence": [clean_text(e) for e in h.get("evidence", [])][:5]})
    if not hyps:
        raise ValueError("no hypotheses")
    total = sum(h["probability"] for h in hyps)
    for h in hyps:
        h["probability"] = round(100 * h["probability"] / total, 1) if total > 0 else round(100 / len(hyps), 1)
    hyps.sort(key=lambda h: -h["probability"])

    urgency = state.get("urgency") if state.get("urgency") in URGENCY else "monitor"
    floor = FLOOR[result.overall_severity]
    if URGENCY.index(urgency) < URGENCY.index(floor):
        urgency = floor

    resolved = bool(state.get("resolved")) and bool(state.get("root_cause"))
    nxt = state.get("next_check")
    if resolved or not isinstance(nxt, dict) or not nxt.get("question"):
        nxt = None
    else:
        opts = [clean_text(o) for o in nxt.get("options", []) if clean_text(o)][:4]
        nxt = {
            "question": clean_text(nxt["question"]),
            "how": clean_text(nxt.get("how")),
            "safety": nxt.get("safety") if nxt.get("safety") in ("isolated", "live_measurement", "visual") else "isolated",
            "options": opts if len(opts) >= 2 else DEFAULT_OPTIONS,
        }
        asked = {h["check"].lower() for h in history}
        if nxt["question"].lower() in asked:
            nxt = None  # engine repeated itself; fall through to wrap-up below

    out = {
        "summary": clean_text(state.get("summary")),
        "urgency": urgency,
        "hypotheses": hyps,
        "next_check": nxt,
        "resolved": resolved,
        "root_cause": clean_text(state.get("root_cause")) if resolved else None,
        "fix": [clean_text(x) for x in state.get("fix", [])][:8],
        "parts": [clean_text(x) for x in state.get("parts", [])][:8],
        "confirmed": resolved,
    }
    # Stop condition: step limit reached or no further check offered.
    if not out["resolved"] and (out["next_check"] is None or len(history) >= MAX_STEPS):
        out["next_check"] = None
        out["resolved"] = True
        out["confirmed"] = False
        out["root_cause"] = f"Most likely (not confirmed): {hyps[0]['cause']}"
        if not out["fix"]:
            out["fix"] = ["Escalate to the electrical supervisor with this report.",
                          "Repeat the phase current readings after any change."]
    return out


# ------------------------------------------------------------------ offline engine

# code -> [(cause, weight, question, how, safety, fix)]
_KB = {
    "SINGLE_PHASING": [
        ("Blown fuse on the missing phase", 4, "Are all three fuses healthy?",
         "Isolate, lock out and prove dead. Remove and test each fuse for continuity.", "isolated",
         ["Replace the blown fuse with the correct rating", "Find why it blew before restarting"]),
        ("Burnt or pitted contactor main contact", 3, "Are the contactor main contacts clean and closing on all 3 poles?",
         "Isolate and lock out. Inspect the contacts; check continuity across each pole with the contactor pushed in.", "isolated",
         ["Replace the contactor or its contact kit"]),
        ("Loose or burnt terminal connection", 2, "Are the motor terminal connections tight and undamaged?",
         "Isolate and lock out. Open the terminal box and check each lug for heat marks and tightness.", "isolated",
         ["Clean, re-terminate and torque the connection"]),
    ],
    "CURRENT_UNBALANCE": [
        ("Supply voltage unbalance", 3, "Are the three line voltages within 1% of each other?",
         "Qualified person: measure V12, V23, V31 at the motor terminals with the motor running.", "live_measurement",
         ["Report the supply unbalance; rebalance single-phase loads on the board"]),
        ("High-resistance connection on one phase", 3, "Are all terminal and contactor connections tight with no heat marks?",
         "Isolate and lock out. Inspect and torque every connection on the high or low phase.", "isolated",
         ["Re-terminate and torque the connection"]),
        ("Stator winding fault", 1, "Are the three winding resistances within 5% of each other?",
         "Isolate, disconnect the motor leads, and measure phase-to-phase resistance; also insulation resistance.", "isolated",
         ["Send the motor for rewinding or replace it"]),
    ],
    "OVERLOAD": [
        ("Mechanical overload: jam or overfilled batch", 4, "Is the machine free of jams and loaded within its design batch size?",
         "Isolate and lock out. Inspect the mixer or press for jams, buildup and batch weight.", "isolated",
         ["Clear the jam or reduce the batch to design size"]),
        ("Worn or dry bearings", 2, "Does the shaft turn freely by hand without grinding?",
         "Isolate and lock out. Remove the belt or coupling and turn the motor shaft by hand.", "isolated",
         ["Replace and grease the bearings"]),
        ("Low supply voltage", 1, "Is the supply voltage within 5% of the nameplate?",
         "Qualified person: measure the line voltage at the motor with it running.", "live_measurement",
         ["Report low voltage to the supervisor"]),
    ],
    "ABOVE_RATED": [
        ("Machine loaded above design", 3, "Is the batch size within the machine's design load?",
         "Check the batch weight against the machine's specification.", "visual",
         ["Reduce the batch to design size"]),
        ("Bearing or gearbox drag", 2, "Does the drive turn freely and quietly by hand?",
         "Isolate and lock out, then turn the drive by hand and listen.", "isolated",
         ["Service the bearings or gearbox"]),
    ],
    "UNDERLOAD": [
        ("Broken or slipping belt / sheared coupling", 3, "Are the belts and coupling intact and correctly tensioned?",
         "Isolate and lock out. Remove the guard and inspect belts, coupling and key.", "isolated",
         ["Replace the belt set or coupling and re-tension"]),
        ("Machine empty or idling (normal)", 2, "Was the machine actually loaded when the reading was taken?",
         "Ask the operator or check the batch record.", "visual",
         ["No repair needed; repeat the reading under load"]),
    ],
    "VOLTAGE_UNBALANCE": [
        ("Unbalanced single-phase loads on the supply", 2, "Is the unbalance also present at the distribution board?",
         "Qualified person: measure the three voltages at the board.", "live_measurement",
         ["Rebalance loads across phases"]),
    ],
    "NO_CURRENT": [
        ("Supply off or protective device tripped", 4, "Is the breaker on and the overload relay reset?",
         "Check the breaker position and overload relay indicator.", "visual",
         ["Reset after finding the reason for the trip"]),
        ("Control circuit fault", 2, "Does the contactor pull in when START is pressed?",
         "Press start and watch or listen for the contactor.", "visual",
         ["Check the start/stop circuit and contactor coil"]),
    ],
    "_SYMPTOM_BEARING": [
        ("Bearing wear or misalignment", 2, "Is the coupling aligned and the bearing free of play and noise?",
         "Isolate and lock out. Check alignment and rock the shaft to feel for play.", "isolated",
         ["Realign; replace worn bearings"]),
    ],
}

POSITIVE_WORDS = ("found", "blown", "burnt", "loose", "jam", "broken", "fault", "not ok", "no,", "unbalanced", "worn")


def _kb_for(result: AnalysisResult, symptoms: list[str]) -> list:
    entries = []
    codes = {f.code for f in result.findings}
    for f in result.findings:
        # A lost phase makes the other two phases overcurrent: treat that overload
        # as a symptom of single phasing, not a separate mechanical cause.
        if f.code in ("OVERLOAD", "ABOVE_RATED") and "SINGLE_PHASING" in codes:
            continue
        entries += _KB.get(f.code, [])
    if any(s in symptoms for s in ("Excess vibration", "Unusual noise (grinding, squealing)")):
        entries += _KB["_SYMPTOM_BEARING"]
    if not entries:
        entries = _KB["_SYMPTOM_BEARING"] + [
            ("Intermittent fault not visible in one reading", 1, "Does the fault appear only under load or when hot?",
             "Repeat the readings at full load and after 30 minutes of running.", "live_measurement",
             ["Log readings over a full shift"]),
        ]
    seen, uniq = set(), []
    for e in entries:
        if e[0] not in seen:
            seen.add(e[0])
            uniq.append(e)
    return uniq


def offline_step(result: AnalysisResult, symptoms: list[str], history: list) -> dict:
    kb = _kb_for(result, symptoms)
    weights = {e[0]: float(e[1]) for e in kb}
    confirmed = None
    for h in history:
        entry = next((e for e in kb if e[2] == h["check"]), None)
        if not entry:
            continue
        ans = h["answer"].lower()
        if ans.startswith(("could not", "can't", "cannot")):
            weights[entry[0]] *= 0.5
        elif ans.startswith(("fault found", "yes, fault")) or any(w in ans for w in POSITIVE_WORDS):
            confirmed = entry
        else:
            weights[entry[0]] *= 0.05
    hyps = [{"cause": e[0], "probability": weights[e[0]], "evidence": ["rule base"]} for e in kb]
    state = {
        "summary": "Offline rule-based troubleshooting (AI unavailable).",
        "urgency": FLOOR[result.overall_severity],
        "hypotheses": hyps,
        "resolved": confirmed is not None,
        "root_cause": confirmed[0] if confirmed else None,
        "fix": confirmed[5] if confirmed else [],
        "parts": [],
        "next_check": None,
    }
    if not confirmed:
        asked = {h["check"] for h in history}
        remaining = sorted((e for e in kb if e[2] not in asked), key=lambda e: -weights[e[0]])
        if remaining:
            e = remaining[0]
            state["next_check"] = {"question": e[2], "how": e[3], "safety": e[4],
                                   "options": DEFAULT_OPTIONS}
    return state


# ------------------------------------------------------------------ public API

def build_context(result: AnalysisResult, symptoms: list[str], notes: str,
                  photo_findings: Optional[dict], history: list) -> str:
    r = result.reading
    return json.dumps({
        "machine": r.machine,
        "rated_current_A": r.rated_current,
        "phase_currents_A": [r.l1, r.l2, r.l3],
        "computed": {
            "current_unbalance_pct": round(result.current_unbalance_pct, 1),
            "load_pct_of_rated": round(result.load_ratio * 100),
            "voltage_unbalance_pct": None if result.voltage_unbalance_pct is None else round(result.voltage_unbalance_pct, 1),
            "overall_severity": result.overall_severity,
        },
        "findings": [{"code": f.code, "severity": f.severity, "title": f.title} for f in result.findings],
        "symptoms": symptoms,
        "notes": notes.strip()[:1500],
        "photo_findings": photo_findings,
        "history": history,
    }, indent=2)


def next_step(result: AnalysisResult, symptoms: list[str], notes: str, history: list,
              photo_findings: Optional[dict] = None, api_key: Optional[str] = None,
              model: Optional[str] = None, limiter=None) -> tuple[dict, str]:
    """Return (state, source). history: [{"check", "how", "answer", "note"}]."""
    try:
        raw = gemini_json(SYSTEM, [build_context(result, symptoms, notes, photo_findings, history)],
                          api_key, model, 0.2, limiter=limiter)
        return normalise(raw, result, history), "gemini"
    except (LLMUnavailable, ValueError) as exc:
        return normalise(offline_step(result, symptoms, history), result, history), f"offline ({exc})"
