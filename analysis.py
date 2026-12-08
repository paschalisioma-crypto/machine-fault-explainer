"""Deterministic electrical checks for three-phase induction motors.

All numbers shown to the user are computed here, in plain Python.
The AI model only explains these findings; it never calculates them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

# Severity levels, ordered from least to most serious.
OK = "ok"
INFO = "info"
WARNING = "warning"
CRITICAL = "critical"
SEVERITY_RANK = {OK: 0, INFO: 1, WARNING: 2, CRITICAL: 3}

# Thresholds (documented in the README so judges can check them).
CURRENT_UNBALANCE_WATCH = 5.0       # % above this: keep an eye on it
CURRENT_UNBALANCE_INVESTIGATE = 10.0  # % above this: investigate
CURRENT_UNBALANCE_SEVERE = 20.0     # % above this: serious, plan to stop
VOLTAGE_UNBALANCE_WARN = 1.0        # % NEMA MG1: above 1% derating starts
VOLTAGE_UNBALANCE_SEVERE = 2.0      # % strong derating, investigate supply
OVERLOAD_WARN = 1.00                # x rated current
OVERLOAD_CRITICAL = 1.15            # x rated (typical service factor limit)
UNDERLOAD_INFO = 0.30               # x rated: running nearly unloaded
SINGLE_PHASE_RATIO = 0.10           # a phase below 10% of the others' average


@dataclass
class Finding:
    code: str
    severity: str
    title: str
    detail: str


@dataclass
class MotorReading:
    machine: str
    rated_current: float
    l1: float
    l2: float
    l3: float
    v12: Optional[float] = None
    v23: Optional[float] = None
    v31: Optional[float] = None


@dataclass
class AnalysisResult:
    reading: MotorReading
    avg_current: float
    current_unbalance_pct: float
    load_ratio: float
    voltage_unbalance_pct: Optional[float]
    findings: list = field(default_factory=list)

    @property
    def overall_severity(self) -> str:
        if not self.findings:
            return OK
        return max((f.severity for f in self.findings), key=SEVERITY_RANK.get)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["overall_severity"] = self.overall_severity
        return d


def percent_unbalance(values: list[float]) -> float:
    """NEMA MG1 method: max deviation from the average, divided by the average."""
    avg = sum(values) / len(values)
    if avg == 0:
        return 0.0
    return max(abs(v - avg) for v in values) / avg * 100.0


def validate(reading: MotorReading) -> list[str]:
    errors = []
    if reading.rated_current is None or reading.rated_current <= 0:
        errors.append("Rated current must be greater than 0 A.")
    for name in ("l1", "l2", "l3"):
        v = getattr(reading, name)
        if v is None or v < 0:
            errors.append(f"{name.upper()} current must be 0 A or more.")
    for name in ("v12", "v23", "v31"):
        v = getattr(reading, name)
        if v is not None and v < 0:
            errors.append(f"{name.upper()} voltage cannot be negative.")
    volts = [reading.v12, reading.v23, reading.v31]
    if any(v is not None for v in volts) and not all(v is not None for v in volts):
        errors.append("Enter all three line voltages, or leave all three empty.")
    return errors


def analyse(reading: MotorReading) -> AnalysisResult:
    errors = validate(reading)
    if errors:
        raise ValueError(" ".join(errors))

    currents = [reading.l1, reading.l2, reading.l3]
    avg = sum(currents) / 3
    unbalance = percent_unbalance(currents)
    load_ratio = max(currents) / reading.rated_current

    volts = [reading.v12, reading.v23, reading.v31]
    v_unbalance = percent_unbalance(volts) if all(v is not None for v in volts) else None

    findings: list[Finding] = []

    # 1. Motor not running at all.
    if max(currents) == 0:
        findings.append(Finding(
            "NO_CURRENT", INFO, "No current on any phase",
            "All three phases read 0 A. The motor is stopped, the supply is off, "
            "or a contactor, fuse or overload relay upstream has opened.",
        ))
        return AnalysisResult(reading, avg, 0.0, 0.0, v_unbalance, findings)

    # 2. Single phasing (one phase lost while the others carry current).
    single_phase_hit = False
    for i, name in enumerate(("L1", "L2", "L3")):
        others = [c for j, c in enumerate(currents) if j != i]
        others_avg = sum(others) / 2
        if others_avg > 0 and currents[i] < SINGLE_PHASE_RATIO * others_avg:
            single_phase_hit = True
            findings.append(Finding(
                "SINGLE_PHASING", CRITICAL, f"Possible single phasing on {name}",
                f"{name} reads {currents[i]:.1f} A while the other two average "
                f"{others_avg:.1f} A. A running motor that loses a phase overheats "
                "quickly. Stop it and check fuses, contactor contacts and terminals.",
            ))

    # 3. Current unbalance (skip if single phasing already explains it).
    if not single_phase_hit:
        if unbalance > CURRENT_UNBALANCE_SEVERE:
            sev, title = CRITICAL, "Severe current unbalance"
        elif unbalance > CURRENT_UNBALANCE_INVESTIGATE:
            sev, title = WARNING, "High current unbalance"
        elif unbalance > CURRENT_UNBALANCE_WATCH:
            sev, title = INFO, "Mild current unbalance"
        else:
            sev, title = None, None
        if sev:
            findings.append(Finding(
                "CURRENT_UNBALANCE", sev, title,
                f"Current unbalance is {unbalance:.1f}% (NEMA method). Above "
                f"{CURRENT_UNBALANCE_INVESTIGATE:.0f}% usually points to supply "
                "voltage unbalance, a loose or burnt connection, or a winding fault.",
            ))

    # 4. Overload.
    if load_ratio > OVERLOAD_CRITICAL:
        findings.append(Finding(
            "OVERLOAD", CRITICAL, "Overload",
            f"Highest phase current is {load_ratio * 100:.0f}% of rated "
            f"({max(currents):.1f} A vs {reading.rated_current:.1f} A), beyond a "
            "typical 1.15 service factor. Expect overheating and overload trips.",
        ))
    elif load_ratio > OVERLOAD_WARN:
        findings.append(Finding(
            "ABOVE_RATED", WARNING, "Running above rated current",
            f"Highest phase current is {load_ratio * 100:.0f}% of rated. Allowed "
            "only within the motor's service factor and not for long periods.",
        ))

    # 5. Underload (running but barely loaded).
    if not single_phase_hit and load_ratio < UNDERLOAD_INFO:
        findings.append(Finding(
            "UNDERLOAD", INFO, "Very light load",
            f"Highest phase current is only {load_ratio * 100:.0f}% of rated. Normal "
            "if the machine is empty or idling; otherwise check for a slipping or "
            "broken belt, a sheared coupling or key, or an empty hopper.",
        ))

    # 6. Voltage unbalance.
    if v_unbalance is not None:
        if v_unbalance > VOLTAGE_UNBALANCE_SEVERE:
            findings.append(Finding(
                "VOLTAGE_UNBALANCE", WARNING, "High supply voltage unbalance",
                f"Voltage unbalance is {v_unbalance:.1f}%. NEMA MG1 advises "
                "derating motors above 1% and avoiding operation above 5%. A small "
                "voltage unbalance causes a much larger current unbalance.",
            ))
        elif v_unbalance > VOLTAGE_UNBALANCE_WARN:
            findings.append(Finding(
                "VOLTAGE_UNBALANCE", INFO, "Supply voltage slightly unbalanced",
                f"Voltage unbalance is {v_unbalance:.1f}%, above the 1% NEMA "
                "guideline where motor derating begins.",
            ))

    if not findings:
        findings.append(Finding(
            "NORMAL", OK, "Readings look normal",
            f"Current unbalance {unbalance:.1f}% and load {load_ratio * 100:.0f}% "
            "of rated are within normal limits.",
        ))

    return AnalysisResult(reading, avg, unbalance, load_ratio, v_unbalance, findings)
