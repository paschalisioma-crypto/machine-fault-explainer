"""Machine Fault Explainer: Streamlit front end."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from analysis import MotorReading, analyse
from explainer import MACHINES, SYMPTOMS, explain

st.set_page_config(page_title="Machine Fault Explainer", page_icon="⚡", layout="wide")


def get_secret(name: str):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:
        return os.environ.get(name)


API_KEY = get_secret("GEMINI_API_KEY")
MODEL = get_secret("GEMINI_MODEL")

SAMPLES = {
    "Healthy ribbon mixer": dict(machine="Ribbon mixer", rated=20.0, l1=15.2, l2=15.0, l3=15.4,
                                 symptoms=[], notes="Routine weekly reading."),
    "Press losing a phase": dict(machine="Cube press", rated=10.0, l1=14.8, l2=15.1, l3=0.2,
                                 symptoms=["Overheating / hot motor body", "Humming but not starting"],
                                 notes="Motor hums loudly after a restart, body very hot."),
    "Overloaded ploughshare": dict(machine="Ploughshare mixer", rated=30.0, l1=36.0, l2=35.5, l3=36.2,
                                   symptoms=["Overload relay or breaker tripping", "Unusual noise (grinding, squealing)"],
                                   notes="Trips about 10 minutes into each batch. Batch size was increased last week."),
    "Unbalanced mixer": dict(machine="Shenyin mixer", rated=15.0, l1=8.5, l2=10.0, l3=11.5,
                             v=(400.0, 392.0, 412.0), symptoms=["Overheating / hot motor body"],
                             notes="Runs warmer than the motor next to it."),
    "Belt slipping on wrapper": dict(machine="Wrapper", rated=12.0, l1=2.4, l2=2.5, l3=2.3,
                                     symptoms=["Motor runs but machine does not move", "Unusual noise (grinding, squealing)"],
                                     notes="Squeal at start, wrapper drum not turning."),
}

SEV_COLOR = {"ok": "green", "info": "blue", "warning": "orange", "critical": "red"}
URGENCY_TEXT = {
    "run_normally": ("Run normally", "green"),
    "monitor": ("Keep running, monitor", "blue"),
    "plan_repair": ("Plan a repair soon", "orange"),
    "stop_now": ("Stop the motor and investigate", "red"),
}
SAFETY_ICON = {"isolated": "🔒", "live_measurement": "⚠️", "visual": "👁️"}


def load_sample(name: str):
    s = SAMPLES[name]
    st.session_state.machine = s["machine"]
    st.session_state.rated = s["rated"]
    st.session_state.l1, st.session_state.l2, st.session_state.l3 = s["l1"], s["l2"], s["l3"]
    v = s.get("v")
    st.session_state.use_v = v is not None
    if v:
        st.session_state.v12, st.session_state.v23, st.session_state.v31 = v
    st.session_state.symptoms = s["symptoms"]
    st.session_state.notes = s["notes"]


for key, default in dict(machine="Ribbon mixer", rated=20.0, l1=15.0, l2=15.0, l3=15.0,
                         use_v=False, v12=400.0, v23=400.0, v31=400.0, symptoms=[], notes="").items():
    st.session_state.setdefault(key, default)

# ------------------------------------------------------------------ header
st.title("⚡ Machine Fault Explainer")
st.caption(
    "For maintenance technicians: enter a three-phase motor's phase currents and what you "
    "observed. The app computes the electrical checks in code, then Gemini explains the likely "
    "causes and the safe order of checks. Suggestions to verify on site, not a final diagnosis."
)
if not API_KEY:
    st.info("No Gemini API key configured: running in offline rule-based mode.")

tab_diag, tab_log, tab_about = st.tabs(["Diagnose a motor", "Check a load log (CSV)", "How it works"])

# ------------------------------------------------------------------ diagnose
with tab_diag:
    st.write("**Try a sample case:**")
    cols = st.columns(len(SAMPLES))
    for col, name in zip(cols, SAMPLES):
        col.button(name, on_click=load_sample, args=(name,), width="stretch")

    left, right = st.columns([1, 1])
    with left:
        st.selectbox("Machine", MACHINES, key="machine")
        st.number_input("Rated current from nameplate (A)", min_value=0.0, step=0.5, key="rated")
        c1, c2, c3 = st.columns(3)
        c1.number_input("L1 (A)", min_value=0.0, step=0.1, key="l1")
        c2.number_input("L2 (A)", min_value=0.0, step=0.1, key="l2")
        c3.number_input("L3 (A)", min_value=0.0, step=0.1, key="l3")
        st.checkbox("I also measured line voltages", key="use_v")
        if st.session_state.use_v:
            v1, v2, v3 = st.columns(3)
            v1.number_input("V12 (V)", min_value=0.0, step=1.0, key="v12")
            v2.number_input("V23 (V)", min_value=0.0, step=1.0, key="v23")
            v3.number_input("V31 (V)", min_value=0.0, step=1.0, key="v31")
    with right:
        st.multiselect("What did you observe?", SYMPTOMS, key="symptoms")
        st.text_area("Notes (what changed, when it happens, sounds, smells)", key="notes", height=150)

    if st.button("Explain this fault", type="primary"):
        ss = st.session_state
        reading = MotorReading(
            ss.machine, ss.rated, ss.l1, ss.l2, ss.l3,
            ss.v12 if ss.use_v else None, ss.v23 if ss.use_v else None, ss.v31 if ss.use_v else None,
        )
        try:
            result = analyse(reading)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        st.subheader("1. Measured checks (computed in code)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Average current", f"{result.avg_current:.1f} A")
        m2.metric("Current unbalance", f"{result.current_unbalance_pct:.1f} %")
        m3.metric("Load vs rated", f"{result.load_ratio * 100:.0f} %")
        m4.metric("Voltage unbalance",
                  f"{result.voltage_unbalance_pct:.1f} %" if result.voltage_unbalance_pct is not None else "not measured")
        for f in result.findings:
            st.markdown(f":{SEV_COLOR[f.severity]}[**{f.severity.upper()}**] **{f.title}** ({f.code}): {f.detail}")

        with st.spinner("Asking Gemini to explain..."):
            exp, source = explain(result, ss.symptoms, ss.notes, api_key=API_KEY, model=MODEL)

        st.subheader("2. Explanation")
        label, color = URGENCY_TEXT[exp["urgency"]]
        st.markdown(f"### :{color}[{label}]")
        if exp.get("urgency_raised_by_rules"):
            st.caption("Urgency raised to match the computed findings (safety floor).")
        st.write(exp["summary"])
        st.caption("Source: Gemini" if source == "gemini" else f"Source: offline rules ({source})")

        st.markdown("**Likely causes**")
        for c in exp["likely_causes"]:
            st.markdown(f"- **{c['cause']}** ({c['likelihood']}): {c['why']}  \n"
                        f"  <small>Evidence: {', '.join(c['evidence'])}</small>", unsafe_allow_html=True)

        st.markdown("**Checks, in order**")
        for i, s in enumerate(exp["checks"], 1):
            st.markdown(f"{i}. {SAFETY_ICON.get(s['safety'], '')} {s['step']}")
        st.caption("🔒 isolate, lock out and prove dead first · ⚠️ live measurement by a qualified person · 👁️ visual")

        if exp["log_next"]:
            st.markdown("**Record next time:** " + "; ".join(exp["log_next"]))
        if exp["uncertainty"]:
            st.warning("What could make this wrong: " + exp["uncertainty"])

# ------------------------------------------------------------------ CSV log
with tab_log:
    st.write(
        "Upload a motor load log like the one kept in a maintenance logbook. Required columns: "
        "`machine, rated_current, l1, l2, l3`. Every row is checked in code, worst first."
    )
    sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "motor_load_log.csv")
    with open(sample_path, "rb") as fh:
        st.download_button("Download sample log", fh.read(), "motor_load_log.csv", "text/csv")
    up = st.file_uploader("Load log CSV", type="csv")
    use_sample = st.checkbox("Use the sample log instead")
    if up or use_sample:
        df = pd.read_csv(up if up else sample_path)
        df.columns = [c.strip().lower() for c in df.columns]
        missing = {"machine", "rated_current", "l1", "l2", "l3"} - set(df.columns)
        if missing:
            st.error(f"Missing columns: {', '.join(sorted(missing))}")
        else:
            rows = []
            for _, row in df.iterrows():
                try:
                    res = analyse(MotorReading(str(row.machine), float(row.rated_current),
                                               float(row.l1), float(row.l2), float(row.l3)))
                    rows.append({
                        "machine": row.machine,
                        "severity": res.overall_severity,
                        "unbalance_%": round(res.current_unbalance_pct, 1),
                        "load_%": round(res.load_ratio * 100),
                        "findings": "; ".join(f.title for f in res.findings),
                    })
                except (ValueError, TypeError) as e:
                    rows.append({"machine": row.get("machine"), "severity": "invalid", "findings": str(e)})
            out = pd.DataFrame(rows)
            rank = {"critical": 0, "warning": 1, "invalid": 2, "info": 3, "ok": 4}
            out = out.sort_values("severity", key=lambda s: s.map(rank))
            st.dataframe(out, width="stretch", hide_index=True)
            st.caption("Pick a flagged row and enter it in the Diagnose tab for a full AI explanation.")

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown("""
**Why split the work between code and AI?** Language models are good at explaining and
weak at arithmetic. So every number (current unbalance by the NEMA MG1 method, load
ratio, voltage unbalance, single-phasing) is computed in `analysis.py` and covered by
unit tests. Gemini only receives those findings plus your symptoms and notes, and must
cite which finding supports each cause.

**Safety floor.** If the computed findings say a motor is critical, the app will not let
the AI downgrade the urgency.

**Offline fallback.** If the API is unavailable, a rule-based explainer still gives an answer.

**Thresholds used:** current unbalance >5% watch, >10% investigate, >20% severe;
load >100% of rated warning, >115% critical; voltage unbalance >1% notable, >2% high;
a phase under 10% of the others' average is treated as single phasing.
""")
