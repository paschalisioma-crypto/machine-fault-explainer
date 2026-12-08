import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import MotorReading, analyse  # noqa: E402
from explainer import (  # noqa: E402
    build_user_prompt,
    explain,
    fallback_explanation,
    validate_explanation,
)

CRITICAL_READING = MotorReading("Cube press", 10, 14.8, 15.1, 0.2)
HEALTHY_READING = MotorReading("Ribbon mixer", 20, 15.2, 15.0, 15.4)


def good_model_output(urgency="monitor"):
    return {
        "summary": "Phase L3 is almost dead.",
        "urgency": urgency,
        "likely_causes": [{"cause": "Blown fuse", "likelihood": "high",
                           "evidence": ["SINGLE_PHASING"], "why": "L3 near zero."}],
        "checks": [{"step": "Lock out and check fuses", "safety": "isolated"}],
        "log_next": ["L1, L2, L3"],
        "uncertainty": "Clamp meter could be misplaced \u2014 recheck.",
    }


def test_prompt_contains_computed_findings_not_raw_guessing():
    r = analyse(CRITICAL_READING)
    payload = json.loads(build_user_prompt(r, ["Humming but not starting"], "hot"))
    assert payload["findings"][0]["code"] == "SINGLE_PHASING"
    assert payload["computed"]["overall_severity"] == "critical"
    assert payload["symptoms"] == ["Humming but not starting"]


def test_safety_floor_raises_urgency_when_ai_downplays():
    r = analyse(CRITICAL_READING)
    out = validate_explanation(good_model_output("run_normally"), r)
    assert out["urgency"] == "stop_now"
    assert out["urgency_raised_by_rules"] is True


def test_ai_may_raise_urgency_above_floor():
    r = analyse(HEALTHY_READING)
    out = validate_explanation(good_model_output("plan_repair"), r)
    assert out["urgency"] == "plan_repair"


def test_em_dashes_removed_from_model_text():
    r = analyse(CRITICAL_READING)
    out = validate_explanation(good_model_output("stop_now"), r)
    assert "\u2014" not in out["uncertainty"]


@pytest.mark.parametrize("bad", [{}, {"summary": "x"}, [], {"summary": "", "likely_causes": [{"cause": "x"}]}])
def test_invalid_model_output_rejected(bad):
    with pytest.raises(ValueError):
        validate_explanation(bad, analyse(HEALTHY_READING))


def test_unknown_enum_values_are_normalised():
    data = good_model_output("panic")
    data["likely_causes"][0]["likelihood"] = "certain"
    data["checks"][0]["safety"] = "yolo"
    out = validate_explanation(data, analyse(HEALTHY_READING))
    assert out["urgency"] == "monitor"
    assert out["likely_causes"][0]["likelihood"] == "medium"
    assert out["checks"][0]["safety"] == "isolated"


def test_fallback_starts_with_lockout_and_matches_severity():
    r = analyse(CRITICAL_READING)
    out = fallback_explanation(r, [], "")
    assert "lockout" in out["checks"][0]["step"].lower()
    assert out["urgency"] == "stop_now"
    assert any("fuse" in c["cause"].lower() for c in out["likely_causes"])


def test_explain_without_key_uses_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out, source = explain(analyse(HEALTHY_READING), [], "", api_key=None)
    assert source.startswith("fallback")
    assert out["urgency"] == "run_normally"


def test_explain_with_bad_key_falls_back_gracefully():
    out, source = explain(analyse(CRITICAL_READING), [], "", api_key="invalid-key")
    assert source.startswith("fallback")
    assert out["urgency"] == "stop_now"
