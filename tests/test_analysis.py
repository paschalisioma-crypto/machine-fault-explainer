import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import MotorReading, analyse, percent_unbalance  # noqa: E402


def codes(result):
    return {f.code for f in result.findings}


def test_nema_unbalance_formula():
    # avg = 10, max deviation = 1 -> 10%
    assert percent_unbalance([9, 10, 11]) == pytest.approx(10.0)
    assert percent_unbalance([0, 0, 0]) == 0.0


def test_healthy_motor_is_normal():
    r = analyse(MotorReading("Ribbon mixer", 20, 15.2, 15.0, 15.4))
    assert codes(r) == {"NORMAL"}
    assert r.overall_severity == "ok"


def test_single_phasing_detected_and_critical():
    r = analyse(MotorReading("Press", 10, 14.8, 15.1, 0.2))
    assert "SINGLE_PHASING" in codes(r)
    # unbalance finding is suppressed because single phasing explains it
    assert "CURRENT_UNBALANCE" not in codes(r)
    assert r.overall_severity == "critical"


def test_overload_critical_above_service_factor():
    r = analyse(MotorReading("Ploughshare mixer", 30, 36, 35.5, 36.2))
    assert "OVERLOAD" in codes(r)
    assert r.overall_severity == "critical"


def test_above_rated_warning_within_service_factor():
    r = analyse(MotorReading("Wrapper", 10, 10.8, 10.9, 10.7))
    assert "ABOVE_RATED" in codes(r)
    assert r.overall_severity == "warning"


def test_high_current_unbalance_warning():
    # avg 10, max dev 1.5 -> 15%
    r = analyse(MotorReading("Shenyin mixer", 15, 8.5, 10, 11.5))
    assert "CURRENT_UNBALANCE" in codes(r)
    assert r.overall_severity == "warning"


def test_underload_info():
    r = analyse(MotorReading("Pakona", 20, 4.0, 4.1, 3.9))
    assert "UNDERLOAD" in codes(r)
    assert r.overall_severity == "info"


def test_motor_stopped():
    r = analyse(MotorReading("Press", 10, 0, 0, 0))
    assert codes(r) == {"NO_CURRENT"}


def test_voltage_unbalance_flagged():
    r = analyse(MotorReading("Ribbon mixer", 20, 15, 15.2, 15.1, 400, 392, 412))
    assert "VOLTAGE_UNBALANCE" in codes(r)
    assert r.voltage_unbalance_pct > 2


@pytest.mark.parametrize("bad", [
    MotorReading("X", 0, 1, 1, 1),
    MotorReading("X", 10, -1, 1, 1),
    MotorReading("X", 10, 1, 1, 1, 400, None, 400),
])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(ValueError):
        analyse(bad)
