import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis import MotorReading, analyse  # noqa: E402
from forecast import days_to_cross, fit, forecast, theil_sen  # noqa: E402
from troubleshoot import MAX_STEPS, next_step, normalise, offline_step  # noqa: E402
from vision import validate_inspection, validate_nameplate  # noqa: E402
from workorder import build_work_order  # noqa: E402

PRESS = analyse(MotorReading("Cube press", 10, 14.8, 15.1, 0.2))
HEALTHY = analyse(MotorReading("Ribbon mixer", 20, 15.2, 15.0, 15.4))


# ---------------------------------------------------------------- forecast
def test_theil_sen_ignores_one_outlier():
    x = list(range(10))
    y = [2 * xi + 1 for xi in x]
    y[5] = 500  # a mistyped reading
    slope, intercept = theil_sen(x, y)
    assert slope == pytest.approx(2.0)
    assert intercept == pytest.approx(1.0)


def test_days_to_cross_linear():
    t = fit([0, 7, 14, 21], [80, 82, 84, 86])  # +2 per week
    assert days_to_cross(t, 21, 100) == pytest.approx(49, abs=0.5)
    assert days_to_cross(t, 21, 80) == 0.0
    flat = fit([0, 7, 14, 21], [80, 80, 80, 80])
    assert days_to_cross(flat, 21, 100) is None


def test_forecast_on_sample_log_ranks_degrading_machines_first():
    fc = forecast(pd.read_csv(os.path.join(ROOT, "sample_data", "motor_history_10_weeks.csv")))
    assert list(fc["machine"][:2]) == ["Shenyin mixer", "Ploughshare mixer"]
    shenyin = fc.iloc[0]
    assert "unbalance" in shenyin["reason"]
    assert 0 < shenyin["days_to_limit"] <= 14
    press = fc[fc["machine"] == "Cube press"].iloc[0]
    assert press["status"] == "OK"  # the single bad reading does not trigger a false alarm


def test_forecast_needs_enough_points():
    df = pd.DataFrame({"date": ["2026-01-01", "2026-01-08"], "machine": ["M", "M"],
                       "rated_current": [10, 10], "l1": [5, 9], "l2": [5, 9], "l3": [5, 9]})
    fc = forecast(df)
    assert fc.iloc[0]["status"] == "OK"
    assert "at least" in fc.iloc[0]["reason"]


def test_forecast_rejects_missing_columns():
    with pytest.raises(ValueError):
        forecast(pd.DataFrame({"machine": ["M"]}))


# ---------------------------------------------------------------- troubleshooting
def test_offline_loop_reaches_confirmed_cause():
    history = []
    state, src = next_step(PRESS, [], "", history, api_key=None)
    assert src.startswith("offline")
    assert state["urgency"] == "stop_now"
    first = state["next_check"]
    assert "fuse" in first["question"].lower()
    history.append({"check": first["question"], "how": first["how"], "answer": "Fault found here", "note": ""})
    state, _ = next_step(PRESS, [], "", history, api_key=None)
    assert state["resolved"] and state["confirmed"]
    assert "fuse" in state["root_cause"].lower()
    assert state["next_check"] is None


def test_offline_loop_reranks_after_ok_answer():
    state, _ = next_step(PRESS, [], "", [], api_key=None)
    top_before = state["hypotheses"][0]["cause"]
    q = state["next_check"]
    state, _ = next_step(PRESS, [], "", [{"check": q["question"], "how": "", "answer": "Looks OK", "note": ""}],
                         api_key=None)
    assert state["hypotheses"][0]["cause"] != top_before
    assert state["next_check"]["question"] != q["question"]


def test_offline_loop_ends_unconfirmed_when_all_checks_ok():
    history, state = [], next_step(PRESS, [], "", [], api_key=None)[0]
    while state["next_check"]:
        history.append({"check": state["next_check"]["question"], "how": "", "answer": "Looks OK", "note": ""})
        state = next_step(PRESS, [], "", history, api_key=None)[0]
    assert state["resolved"] and not state["confirmed"]
    assert state["root_cause"].startswith("Most likely (not confirmed)")


def test_normalise_enforces_floor_probabilities_and_no_repeats():
    raw = {"urgency": "run_normally",
           "hypotheses": [{"cause": "A", "probability": 3}, {"cause": "B", "probability": 1}, {"cause": "C", "probability": 0}],
           "next_check": {"question": "Check fuses", "how": "x", "safety": "weird", "options": ["only one"]},
           "resolved": False}
    out = normalise(raw, PRESS, [])
    assert out["urgency"] == "stop_now"
    assert [h["probability"] for h in out["hypotheses"]] == [75.0, 25.0, 0.0]
    assert out["next_check"]["safety"] == "isolated"
    assert len(out["next_check"]["options"]) >= 2
    repeated = normalise(raw, PRESS, [{"check": "Check fuses", "answer": "Looks OK"}])
    assert repeated["next_check"] is None and not repeated["confirmed"]


def test_step_limit():
    raw = {"urgency": "monitor", "hypotheses": [{"cause": "A", "probability": 1}],
           "next_check": {"question": "Another check", "how": "", "safety": "visual", "options": ["a", "b"]}}
    history = [{"check": f"c{i}", "answer": "Looks OK"} for i in range(MAX_STEPS)]
    out = normalise(raw, HEALTHY, history)
    assert out["next_check"] is None and out["resolved"]


def test_healthy_motor_with_noise_suggests_bearing():
    s = offline_step(HEALTHY, ["Excess vibration"], [])
    assert "bearing" in s["hypotheses"][0]["cause"].lower()


# ---------------------------------------------------------------- vision validation
def test_nameplate_validation_and_cross_check():
    good = validate_nameplate({"power_kW": 7.5, "rated_current_A": 14.5, "voltage_V": 400, "power_factor": 0.85,
                               "rpm": 1450, "frequency_Hz": 50, "phases": 3, "confidence": "high", "notes": "ok"})
    assert good["confidence"] == "high"
    assert 0.8 < good["consistency"] < 0.95
    misread = validate_nameplate({"power_kW": 7.5, "rated_current_A": 145, "voltage_V": 400, "power_factor": 0.85,
                                  "phases": 3, "confidence": "high"})
    assert misread["confidence"] == "low" and "do not agree" in misread["notes"]
    silly = validate_nameplate({"rpm": 99999, "frequency_Hz": 500, "confidence": "high"})
    assert silly["rpm"] is None and silly["frequency_Hz"] is None and silly["confidence"] == "low"


def test_inspection_validation():
    out = validate_inspection({"what_it_shows": "Terminal box \u2014 burnt lug",
                               "visible_issues": [{"issue": "Burnt lug on U1", "severity": "extreme"}, {"x": 1}],
                               "confidence": "maybe"})
    assert "\u2014" not in out["what_it_shows"]
    assert len(out["visible_issues"]) == 1 and out["visible_issues"][0]["severity"] == "medium"
    assert out["confidence"] == "low"


# ---------------------------------------------------------------- work order
def test_work_order_pdf_builds_with_unicode():
    state = {"urgency": "stop_now", "root_cause": "Blown fuse on L3 \u2014 replaced", "confirmed": True,
             "fix": ["Replace fuse \u201c32 A gG\u201d"], "parts": ["Fuse 32 A"]}
    history = [{"check": "Are all fuses OK?", "answer": "Fault found here", "note": "L3 open"}]
    pdf = build_work_order(PRESS, state, history, ["Humming but not starting"], "hot", "Paschal")
    assert pdf[:4] == b"%PDF" and len(pdf) > 1000


def test_single_phasing_overload_not_treated_as_mechanical():
    s = offline_step(PRESS, [], [])
    causes = " ".join(h["cause"].lower() for h in s["hypotheses"])
    assert "jam" not in causes and "contactor" in causes


# ---------------------------------------------------------------- input limits
def test_big_photos_are_downscaled_and_huge_ones_rejected():
    from io import BytesIO

    from PIL import Image

    from llm import LLMUnavailable
    from vision import MAX_SIDE_PX, prepare_image

    buf = BytesIO()
    Image.new("RGB", (4000, 3000), "white").save(buf, format="PNG")
    out, mime = prepare_image(buf.getvalue(), "image/png")
    assert mime == "image/jpeg" and max(Image.open(BytesIO(out)).size) == MAX_SIDE_PX
    with pytest.raises(LLMUnavailable, match="10 MB"):
        prepare_image(b"0" * (11 * 1024 * 1024), "image/jpeg")
    with pytest.raises(LLMUnavailable, match="image"):
        prepare_image(b"not an image", "image/jpeg")


def test_forecast_rejects_oversized_logs():
    from forecast import MAX_ROWS
    df = pd.DataFrame({"date": ["2026-01-01"] * (MAX_ROWS + 1), "machine": "M", "rated_current": 10,
                       "l1": 5, "l2": 5, "l3": 5})
    with pytest.raises(ValueError, match="limit"):
        forecast(df)


def test_projection_ends_at_limit_and_matches_table():
    import pandas as pd
    from forecast import forecast, prepare, projection
    df = pd.read_csv("sample_data/motor_history_10_weeks.csv")
    fc, h = forecast(df), prepare(df)
    p = projection(h, "Shenyin mixer", "unbalance_pct")
    assert len(p) == 2 and abs(p["unbalance_pct"].iloc[-1] - 10.0) < 1e-6
    days = (p["date"].iloc[-1] - p["date"].iloc[0]).total_seconds() / 86400
    assert round(days) == fc.set_index("machine").loc["Shenyin mixer", "days_to_limit"]
    assert projection(h, "Pakona", "unbalance_pct").empty  # flat: nothing drawn
