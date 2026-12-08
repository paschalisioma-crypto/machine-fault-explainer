"""Failure forecasting from a motor load log with repeated readings over time.

For each machine we track two health indicators per reading:
  load_pct       highest phase current as % of rated
  unbalance_pct  current unbalance (NEMA method)
and fit a robust trend (Theil-Sen: the median of all pairwise slopes, so one bad
reading cannot swing the line). From the trend we estimate how many days remain
before each indicator crosses its limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import pandas as pd

from analysis import MotorReading, analyse

LIMITS = {
    "load_pct": [(100.0, "above rated current"), (115.0, "overload (beyond 1.15 service factor)")],
    "unbalance_pct": [(10.0, "investigate-level unbalance"), (20.0, "severe unbalance")],
}
MIN_POINTS = 4
HORIZON_DAYS = 180  # do not report crossings further out than this


@dataclass
class Trend:
    slope_per_day: float
    intercept: float  # value at day 0 (first reading)
    last_value: float
    fitted_last: float
    r2: float
    n: int


def theil_sen(x: list[float], y: list[float]) -> tuple[float, float]:
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i, j in combinations(range(len(x)), 2) if x[j] != x[i]]
    if not slopes:
        return 0.0, float(pd.Series(y).median())
    slope = float(pd.Series(slopes).median())
    intercept = float(pd.Series([yi - slope * xi for xi, yi in zip(x, y)]).median())
    return slope, intercept


def fit(x: list[float], y: list[float]) -> Trend:
    slope, intercept = theil_sen(x, y)
    pred = [intercept + slope * xi for xi in x]
    mean = sum(y) / len(y)
    ss_tot = sum((yi - mean) ** 2 for yi in y)
    ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, pred))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return Trend(slope, intercept, y[-1], pred[-1], max(0.0, r2), len(y))


def days_to_cross(trend: Trend, x_last: float, limit: float) -> Optional[float]:
    """Days after the last reading until the fitted line reaches `limit`."""
    if trend.fitted_last >= limit:
        return 0.0
    if trend.slope_per_day <= 0:
        return None
    d = (limit - trend.fitted_last) / trend.slope_per_day
    return d if d <= HORIZON_DAYS else None


def projection(health: pd.DataFrame, machine: str, metric: str, max_days: int = 60) -> pd.DataFrame:
    """Dashed forecast line for the chart: from the fitted value at the last reading to the
    first limit it crosses. Empty if it crosses none within max_days (keeps the chart readable)."""
    g = health[health["machine"] == machine].sort_values("date")
    if len(g) < MIN_POINTS:
        return pd.DataFrame(columns=["date", "machine", metric])
    x = [(d - g["date"].iloc[0]).days for d in g["date"]]
    if x[-1] <= x[0]:
        return pd.DataFrame(columns=["date", "machine", metric])
    t = fit(x, list(g[metric]))
    if t.slope_per_day <= 0:
        return pd.DataFrame(columns=["date", "machine", metric])
    crossings = [d for lim, _ in LIMITS[metric] if (d := days_to_cross(t, x[-1], lim))]
    if not crossings or min(crossings) > max_days:
        return pd.DataFrame(columns=["date", "machine", metric])
    ahead = min(crossings)
    last = g["date"].iloc[-1]
    return pd.DataFrame({"date": [last, last + pd.Timedelta(days=ahead)], "machine": [machine, machine],
                         metric: [t.fitted_last, t.fitted_last + t.slope_per_day * ahead]})


MAX_ROWS = 20000


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) > MAX_ROWS:
        raise ValueError(f"Log has {len(df)} rows; the limit is {MAX_ROWS}. Split it by month.")
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"date", "machine", "rated_current", "l1", "l2", "l3"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=False)
    df = df.dropna(subset=["date"])
    rows = []
    for _, r in df.iterrows():
        try:
            res = analyse(MotorReading(str(r.machine), float(r.rated_current), float(r.l1), float(r.l2), float(r.l3)))
        except (ValueError, TypeError):
            continue
        if res.avg_current == 0:
            continue  # motor stopped: not a health reading
        rows.append({"date": r.date, "machine": str(r.machine), "load_pct": res.load_ratio * 100,
                     "unbalance_pct": res.current_unbalance_pct, "severity": res.overall_severity})
    return pd.DataFrame(rows).sort_values(["machine", "date"]) if rows else pd.DataFrame(
        columns=["date", "machine", "load_pct", "unbalance_pct", "severity"])


def forecast(df: pd.DataFrame) -> pd.DataFrame:
    """One row per machine, most urgent first."""
    health = prepare(df)
    out = []
    for machine, g in health.groupby("machine"):
        g = g.sort_values("date")
        x = [(d - g["date"].iloc[0]).days for d in g["date"]]
        row = {"machine": machine, "readings": len(g), "last_date": g["date"].iloc[-1].date(),
               "load_now_%": round(g["load_pct"].iloc[-1], 1), "unbalance_now_%": round(g["unbalance_pct"].iloc[-1], 1)}
        soonest, reason, conf, exceeded = None, "stable", "n/a", []
        if len(g) >= MIN_POINTS and x[-1] > x[0]:
            for metric, limits in LIMITS.items():
                t = fit(x, list(g[metric]))
                name = metric.replace("_pct", "")
                row[f"{name}_trend_per_week"] = round(t.slope_per_day * 7, 2)
                for limit, label in limits:
                    d = days_to_cross(t, x[-1], limit)
                    if d == 0:
                        exceeded.append(f"{name} above {limit:g}%")
                    elif d is not None and (soonest is None or d < soonest):
                        soonest, reason = d, f"{name} reaches {limit:g}% ({label})"
                        conf = "high" if t.r2 >= 0.8 and t.n >= 6 else "medium" if t.r2 >= 0.5 else "low"
        else:
            reason = f"need at least {MIN_POINTS} readings on different dates"
        row["days_to_limit"] = None if soonest is None else round(soonest)
        row["predicted_date"] = None if soonest is None else (g["date"].iloc[-1] + pd.Timedelta(days=soonest)).date()
        row["reason"] = "; ".join(exceeded + ([reason] if soonest is not None or not exceeded else []))
        row["confidence"] = conf
        if exceeded:
            row["status"] = "Already past limit"
        elif soonest is None:
            row["status"] = "OK"
        elif soonest <= 14:
            row["status"] = "Act this fortnight"
        elif soonest <= 60:
            row["status"] = "Schedule maintenance"
        else:
            row["status"] = "Watch"
        out.append(row)
    order = {"Already past limit": 0, "Act this fortnight": 1, "Schedule maintenance": 2, "Watch": 3, "OK": 4}
    res = pd.DataFrame(out)
    if res.empty:
        return res
    res["_o"] = res["status"].map(order)
    return res.sort_values(["_o", "days_to_limit"], na_position="last").drop(columns="_o").reset_index(drop=True)


PLANNER_PROMPT = """You are a maintenance planner. You get a table of motor health forecasts
(already computed; do not change any numbers). Write a short plan for the maintenance
supervisor: which machines to act on first, what to inspect on each based on whether load
or unbalance is trending, and what to keep watching. Mention confidence where it is low.
No em dashes. Return ONLY JSON:
{"headline": str, "actions": [{"machine": str, "when": str, "what": str}], "watch": [str]}"""


def planner_brief(fc: pd.DataFrame, api_key=None, model=None, limiter=None) -> dict:
    from llm import clean_text, gemini_json
    table = fc.astype(str).to_dict(orient="records")
    data = gemini_json(PLANNER_PROMPT, [str(table)], api_key, model, 0.2, limiter=limiter)
    return {
        "headline": clean_text(data.get("headline")),
        "actions": [{k: clean_text(a.get(k)) for k in ("machine", "when", "what")}
                    for a in data.get("actions", [])[:8] if isinstance(a, dict)],
        "watch": [clean_text(w) for w in data.get("watch", [])][:6],
    }
