"""Machine Fault Explainer: AI maintenance copilot for three-phase motors."""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import streamlit as st

from analysis import MotorReading, analyse
from explainer import MACHINES, SYMPTOMS, explain
from forecast import LIMITS, forecast, planner_brief, prepare, projection
from llm import LLMUnavailable, RateLimiter, active_model, metrics, sanitize
from version import __version__
from troubleshoot import next_step
from vision import inspect_photo, read_nameplate
from workorder import build_work_order

st.set_page_config(page_title="Machine Fault Explainer", page_icon="⚡", layout="wide")
# Show symptom pills in full instead of cutting them off ("...g / hot motor body").
st.html("""<style>
.stMultiSelect [data-baseweb="tag"] {max-width: none !important; height: auto !important;}
.stMultiSelect [data-baseweb="tag"] span {max-width: none !important; overflow: visible !important;
  text-overflow: clip !important; white-space: normal !important;}
</style>""")
HERE = os.path.dirname(os.path.abspath(__file__))


def get_secret(name: str):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:
        return os.environ.get(name)


API_KEY = get_secret("GEMINI_API_KEY")
MODEL = get_secret("GEMINI_MODEL")
# Feature flags: turn features off from Streamlit secrets without a code change.
ENABLE_VISION = str(get_secret("ENABLE_VISION") or "1") != "0"
AI_CALLS_PER_10_MIN = int(get_secret("AI_CALLS_PER_10_MIN") or 40)
MAX_CSV_BYTES = 5 * 1024 * 1024

SAMPLES = {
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
    "Healthy but noisy": dict(machine="Ribbon mixer", rated=20.0, l1=15.2, l2=15.0, l3=15.4,
                              symptoms=["Excess vibration", "Unusual noise (grinding, squealing)"],
                              notes="Grinding noise from the drive end since Monday."),
}

SEV_COLOR = {"ok": "green", "info": "blue", "warning": "orange", "critical": "red"}
URGENCY_TEXT = {
    "run_normally": ("Run normally", "green"),
    "monitor": ("Keep running, monitor", "blue"),
    "plan_repair": ("Plan a repair soon", "orange"),
    "stop_now": ("Stop the motor and investigate", "red"),
}
SAFETY = {"isolated": "🔒 Isolate, lock out and prove dead first",
          "live_measurement": "⚠️ Live measurement: qualified person, rated meter",
          "visual": "👁️ Visual / operator check"}

# ------------------------------------------------------------------ state
DEFAULTS = dict(machine="Ribbon mixer", rated=20.0, l1=15.0, l2=15.0, l3=15.0, use_v=False,
                v12=400.0, v23=400.0, v31=400.0, symptoms=[], notes="", nameplate=None,
                photo_findings=None, result=None, explanation=None, ts_state=None, ts_history=[],
                ts_source="", exp_source="", technician="", check_note="")
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
ss = st.session_state
if "limiter" not in ss:  # one token bucket per browser session
    ss.limiter = RateLimiter(capacity=AI_CALLS_PER_10_MIN, per_seconds=600)


def reset_session():
    for k in ("result", "explanation", "ts_state"):
        ss[k] = None
    ss.ts_history = []


def load_sample(name: str):
    s = SAMPLES[name]
    ss.machine, ss.rated, ss.l1, ss.l2, ss.l3 = s["machine"], s["rated"], s["l1"], s["l2"], s["l3"]
    ss.use_v = "v" in s
    if "v" in s:
        ss.v12, ss.v23, ss.v31 = s["v"]
    ss.symptoms, ss.notes = s["symptoms"], s["notes"]
    ss.photo_findings = None
    reset_session()


def apply_nameplate():
    npd = ss.nameplate or {}
    if npd.get("rated_current_A"):
        ss.rated = float(npd["rated_current_A"])
    if npd.get("voltage_V") and npd.get("phases") != 1:
        ss.v12 = ss.v23 = ss.v31 = float(npd["voltage_V"])


def answer_check(option: str):
    """Record the answer only; the AI call happens in the page body under a spinner."""
    nxt = ss.ts_state["next_check"]
    ss.ts_history = ss.ts_history + [{"check": nxt["question"], "how": nxt["how"],
                                      "answer": option, "note": ss.check_note.strip()}]
    ss.check_note = ""
    ss.ts_pending = True


def undo_check():
    ss.ts_history = ss.ts_history[:-1]
    ss.ts_pending = True


# ------------------------------------------------------------------ header
st.title("⚡ Machine Fault Explainer")
st.caption("AI maintenance copilot for three-phase motors: read the nameplate from a photo, find the "
           "fault one check at a time, and forecast failures from your load logs. "
           "Suggestions to verify on site, not a final diagnosis.")
with st.sidebar:
    st.subheader("Setup")
    st.toggle("Offline mode (no AI)", key="force_offline",
              help="Use the built-in rule engine only: for sites with no signal, or to compare with Gemini.")
    if ss.get("force_offline"):
        API_KEY = ""  # empty, not None: None would fall back to the key in the environment
        st.info("Offline mode: rule engine only. Photo reading is off.")
    elif API_KEY:
        st.success("Gemini connected")
    else:
        st.warning("No Gemini key: offline rule-based mode. Photo features need the key.")
    st.text_input("Technician name (for work orders)", key="technician")
    st.divider()
    st.caption("All electrical numbers are computed in code and unit tested. Gemini explains, plans "
               "checks and reads photos; it never does the arithmetic.")
    st.caption(f"Version {__version__}")
    with st.expander("System health"):
        m = metrics()
        st.markdown(
            f"- Model: `{m['model'] or 'not chosen yet'}`\n"
            f"- AI calls: {m['calls']} ({m['ok']} ok, {m['failed']} failed)\n"
            f"- Cache hits: {m['cache_hits']}\n"
            f"- Latency avg / p95: {m['avg_latency_ms'] or '-'} / {m['p95_latency_ms'] or '-'} ms\n"
            f"- Circuit breaker: {'OPEN (offline mode for a minute)' if m['breaker_open'] else 'closed'}\n"
            f"- Your AI budget left: {int(ss.limiter.tokens)} of {AI_CALLS_PER_10_MIN} per 10 min\n"
            f"- SLO: {int(m['slo_target'] * 100)}% of AI requests answered by Gemini. "
            f"Now: {'-' if m['success_rate'] is None else str(round(m['success_rate'] * 100)) + '%'}"
            f"{'' if m['error_budget_left'] is None else ', error budget left: ' + str(m['error_budget_left']) + ' failures'}"
        )
        if m["last_error"]:
            st.caption(f"Last AI error: {m['last_error']}")

tab_diag, tab_fc, tab_about = st.tabs(["🔧 Diagnose & troubleshoot", "📈 Failure forecast", "ℹ️ How it works"])

# ================================================================== DIAGNOSE
with tab_diag:
    st.write("**Try a sample case:**")
    cols = st.columns(len(SAMPLES))
    for col, name in zip(cols, SAMPLES):
        col.button(name, on_click=load_sample, args=(name,), width="stretch")

    with st.expander("📷 Snap the motor nameplate (fills in the rated values)", expanded=False):
        if not ENABLE_VISION:
            st.info("Photo features are switched off on this deployment.")
        img = st.file_uploader("Nameplate photo", type=["jpg", "jpeg", "png", "webp"], key="np_img",
                               disabled=not ENABLE_VISION)
        if img and st.button("Read nameplate"):
            try:
                with st.spinner("Reading nameplate..."):
                    ss.nameplate = read_nameplate(img.getvalue(), img.type, API_KEY, MODEL, limiter=ss.limiter)
            except LLMUnavailable as e:
                st.error(f"Could not read the photo ({e}).")
        npd = ss.nameplate
        if npd:
            if not npd["is_nameplate"]:
                st.warning("This does not look like a motor nameplate.")
            show = {k: npd[k] for k in ("manufacturer", "power_kW", "rated_current_A", "voltage_V", "frequency_Hz",
                                        "rpm", "power_factor", "connection", "insulation_class", "ip_rating")
                    if npd.get(k) is not None}
            st.dataframe(pd.DataFrame([show]), hide_index=True)
            if npd["current_options"]:
                st.caption("Currents on plate: " + ", ".join(npd["current_options"]))
            if npd["confidence"] == "low":
                st.warning(f"**Low confidence: check this plate by eye.** {npd['notes']}")
            else:
                st.caption(f"Confidence: {npd['confidence']}. {npd['notes']}")
            if npd.get("consistency"):
                st.caption(f"Cross-check: implied efficiency from kW, V and A = {npd['consistency']}")
            st.button("Use these values", on_click=apply_nameplate, disabled=not npd.get("rated_current_A"))

    left, right = st.columns(2)
    with left:
        st.selectbox("Machine", MACHINES, key="machine")
        st.number_input("Rated current from nameplate (A)", min_value=0.0, step=0.5, key="rated")
        c1, c2, c3 = st.columns(3)
        c1.number_input("L1 (A)", min_value=0.0, step=0.1, key="l1")
        c2.number_input("L2 (A)", min_value=0.0, step=0.1, key="l2")
        c3.number_input("L3 (A)", min_value=0.0, step=0.1, key="l3")
        st.checkbox("I also measured line voltages", key="use_v")
        if ss.use_v:
            v1, v2, v3 = st.columns(3)
            v1.number_input("V12 (V)", min_value=0.0, step=1.0, key="v12")
            v2.number_input("V23 (V)", min_value=0.0, step=1.0, key="v23")
            v3.number_input("V31 (V)", min_value=0.0, step=1.0, key="v31")
    with right:
        st.multiselect("What did you observe?", SYMPTOMS, key="symptoms")
        st.text_area("Notes (what changed, when it happens, sounds, smells)", key="notes", height=110)
        dmg = st.file_uploader("Optional: photo of terminal box, contactor, cable or belt",
                               type=["jpg", "jpeg", "png", "webp"], key="dmg_img", disabled=not ENABLE_VISION)
        if dmg and st.button("Inspect photo"):
            try:
                with st.spinner("Inspecting photo..."):
                    ss.photo_findings = inspect_photo(dmg.getvalue(), dmg.type, ss.notes, API_KEY, MODEL, limiter=ss.limiter)
            except LLMUnavailable as e:
                st.error(f"Could not inspect the photo ({e}).")
        pf = ss.photo_findings
        if pf:
            st.markdown(f"**Photo:** {pf['what_it_shows']} _(confidence {pf['confidence']})_")
            for h in pf["safety_hazards"]:
                st.markdown(f":red[⚠️ {h}]")
            for it in pf["visible_issues"]:
                st.markdown(f"- **{it['issue']}** ({it['severity']}): {it['evidence']}")

    if st.button("Analyse and start troubleshooting", type="primary"):
        reading = MotorReading(ss.machine, ss.rated, ss.l1, ss.l2, ss.l3,
                               ss.v12 if ss.use_v else None, ss.v23 if ss.use_v else None,
                               ss.v31 if ss.use_v else None)
        try:
            ss.result = analyse(reading)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        ss.ts_history = []
        with st.spinner("Gemini is reviewing the evidence..."):
            # The assessment and the first troubleshooting step are independent:
            # run them in parallel so the technician waits for one call, not two.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_exp = pool.submit(explain, ss.result, ss.symptoms, ss.notes, API_KEY, MODEL, limiter=ss.limiter)
                f_ts = pool.submit(next_step, ss.result, ss.symptoms, ss.notes, [], ss.photo_findings,
                                   API_KEY, MODEL, limiter=ss.limiter)
                ss.explanation, ss.exp_source = f_exp.result()
                ss.ts_state, ss.ts_source = f_ts.result()

    result, exp, ts = ss.result, ss.explanation, ss.ts_state
    if result and exp and ts:
        st.divider()
        st.subheader("1. Measured checks (computed in code)")
        has_v = result.voltage_unbalance_pct is not None
        mcols = st.columns(4 if has_v else 3)  # no empty "n/a" card when voltages were not measured
        mcols[0].metric("Average current", f"{result.avg_current:.1f} A")
        mcols[1].metric("Current unbalance", f"{result.current_unbalance_pct:.1f} %")
        mcols[2].metric("Load vs rated", f"{result.load_ratio * 100:.0f} %")
        if has_v:
            mcols[3].metric("Voltage unbalance", f"{result.voltage_unbalance_pct:.1f} %")
        for f in result.findings:
            st.markdown(f":{SEV_COLOR[f.severity]}[**{f.severity.upper()}**] **{f.title}**: {f.detail}")

        st.subheader("2. Assessment")
        label, color = URGENCY_TEXT[ts["urgency"]]
        st.markdown(f"### :{color}[{label}]")
        st.write(exp["summary"])
        if exp["uncertainty"]:
            st.info("**What could make this wrong:** " + exp["uncertainty"], icon="⚠️")

        st.subheader("3. Guided troubleshooting")
        if ss.get("ts_pending"):
            with st.spinner("Gemini is re-ranking the causes with your answer..."):
                ss.ts_state, ss.ts_source = next_step(ss.result, ss.symptoms, ss.notes, ss.ts_history,
                                                      ss.photo_findings, API_KEY, MODEL, limiter=ss.limiter)
            ss.ts_pending = False
            ts = ss.ts_state
        if ss.ts_source == "gemini":
            st.caption(f"Engine: Gemini ({active_model()})")
        elif ss.get("force_offline"):
            st.caption("Engine: offline rule engine (offline mode is on)")
        else:
            st.caption(f"Engine: offline rule engine, Gemini unavailable: {ss.ts_source}")
        hcol, ccol = st.columns([1, 1])
        with hcol:
            st.markdown("**Possible causes (updated after every check)**")
            st.caption("Relative likelihood: the AI's weights, rescaled in code to total 100. "
                       "It ranks causes; it is not a measured probability.")
            chart = pd.DataFrame(ts["hypotheses"])
            bars = alt.Chart(chart).mark_bar().encode(
                x=alt.X("probability:Q", title="Relative likelihood %", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("cause:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=230, labelFontSize=12, labelPadding=6)),
                tooltip=["cause", "probability"],
            ).properties(height=max(150, 50 * len(chart)))  # room for long labels, even with 2 causes
            st.altair_chart(bars, width="stretch")
            if ss.ts_history:
                st.markdown("**Checks done**")
                for i, h in enumerate(ss.ts_history, 1):
                    st.markdown(f"{i}. {h['check']} → **{h['answer']}**" + (f" _({sanitize(h['note'])})_" if h["note"] else ""))
                st.button("↩ Undo last answer", on_click=undo_check)
        with ccol:
            nxt = ts["next_check"]
            if nxt:
                with st.container(border=True):
                    st.markdown(f"**Next check ({len(ss.ts_history) + 1}):** {nxt['question']}")
                    st.write(nxt["how"])
                    st.caption(SAFETY[nxt["safety"]])
                    st.text_input("Optional note (reading, what you saw)", key="check_note")
                    st.markdown("**What did you find?**")
                    for i, opt in enumerate(nxt["options"]):  # one per line: full text, easy to tap
                        st.button(opt, on_click=answer_check, args=(opt,), width="stretch",
                                  key=f"opt_{len(ss.ts_history)}_{i}")
            else:
                with st.container(border=True):
                    if ts["confirmed"]:
                        st.success(f"**Root cause found:** {ts['root_cause']}")
                    else:
                        st.warning(f"**{ts['root_cause']}**")
                    if ts["fix"]:
                        st.markdown("**Corrective action**")
                        for i, s in enumerate(ts["fix"], 1):
                            st.markdown(f"{i}. {s}")
                    if ts["parts"]:
                        st.markdown("**Parts:** " + ", ".join(ts["parts"]))
                    pdf = build_work_order(result, ts, ss.ts_history, ss.symptoms, ss.notes, ss.technician)
                    st.download_button("📄 Download work order (PDF)", pdf,
                                       f"work_order_{result.reading.machine.replace(' ', '_')}.pdf",
                                       "application/pdf", type="primary")

# ================================================================== FORECAST
@st.cache_data(show_spinner=False, max_entries=20)
def run_forecast(raw_bytes: bytes):
    """Cached by file content: reruns and tab switches do not refit the trends."""
    import io
    raw = pd.read_csv(io.BytesIO(raw_bytes))
    return forecast(raw), prepare(raw)



with tab_fc:
    st.write("Upload a load log with repeated readings over weeks. Columns: "
             "`date, machine, rated_current, l1, l2, l3`. For each machine the app fits a robust trend "
             "(Theil-Sen) to load and unbalance and predicts when it will cross the limits.")
    sample_hist = os.path.join(HERE, "sample_data", "motor_history_10_weeks.csv")
    c1, c2 = st.columns([1, 1])
    up = c1.file_uploader("Load history CSV", type="csv", key="hist")
    use_sample = c2.checkbox("Use the 10-week sample log (illustrative data)", value=True)
    with open(sample_hist, "rb") as fh:
        c2.download_button("Download sample log", fh.read(), "motor_history_10_weeks.csv", "text/csv")
    src = up if up else (sample_hist if use_sample else None)
    if up is not None and up.size > MAX_CSV_BYTES:
        st.error("That file is larger than 5 MB. Split the log by month and upload one part at a time.")
        src = None
    if src is not None:
        try:
            raw_bytes = up.getvalue() if up else open(sample_hist, "rb").read()
            fc, health = run_forecast(raw_bytes)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        if fc.empty:
            st.warning("No usable readings found.")
        else:
            urgent = fc[fc["status"].isin(["Already past limit", "Act this fortnight"])]
            k1, k2, k3 = st.columns(3)
            k1.metric("Machines tracked", len(fc))
            k2.metric("Need action within 14 days", len(urgent))
            k3.metric("Readings analysed", int(fc["readings"].sum()))
            show_cols = ["machine", "status", "days_to_limit", "predicted_date", "reason", "confidence",
                         "load_now_%", "load_trend_per_week", "unbalance_now_%", "unbalance_trend_per_week"]
            st.dataframe(fc[[c for c in show_cols if c in fc.columns]], hide_index=True, width="stretch",
                         column_config={
                             "machine": "Machine", "status": "Status", "days_to_limit": "Days to limit",
                             "predicted_date": "Predicted date", "reason": st.column_config.TextColumn("Reason", width="large"),
                             "confidence": st.column_config.TextColumn("Confidence", width="small"),
                             "load_now_%": "Load now %", "load_trend_per_week": "Load trend %/week",
                             "unbalance_now_%": "Unbalance now %", "unbalance_trend_per_week": "Unbalance trend %/week"})
            st.caption("Days to limit = (limit minus today's fitted value) / trend per day. Example: Shenyin mixer's fitted unbalance "
                       "is 8.9% and rising 0.85% a week, so (10 - 8.9) / (0.85 / 7) = about 9 days to reach 10%.")

            metric = st.radio("Chart", ["load_pct", "unbalance_pct"], horizontal=True,
                              format_func=lambda m: "Load % of rated" if m == "load_pct" else "Current unbalance %")
            machines = st.multiselect("Machines", list(fc["machine"]), default=list(fc["machine"][:3]))
            data = health[health["machine"].isin(machines)]
            y_title = "Load % of rated" if metric == "load_pct" else "Current unbalance %"
            y_enc = alt.Y(f"{metric}:Q", title=y_title, scale=alt.Scale(domainMin=0))
            lines = alt.Chart(data).mark_line(point=True).encode(
                x=alt.X("date:T", title=None), y=y_enc,
                color="machine:N", tooltip=["machine", "date", alt.Tooltip(f"{metric}:Q", format=".1f")])
            proj = pd.concat([projection(health, m, metric) for m in machines] or [pd.DataFrame()],
                             ignore_index=True)
            layers = lines
            if not proj.empty:
                layers = layers + alt.Chart(proj).mark_line(strokeDash=[4, 4], opacity=0.8).encode(
                    x="date:T", y=y_enc, color="machine:N",
                    tooltip=["machine", alt.Tooltip("date:T", title="forecast date"),
                             alt.Tooltip(f"{metric}:Q", format=".1f", title="forecast %")])
            rules = alt.Chart(pd.DataFrame({"y": [lim for lim, _ in LIMITS[metric]]})).mark_rule(
                strokeDash=[6, 4], color="red").encode(y="y:Q")
            st.altair_chart(layers + rules, width="stretch")
            st.caption("Solid: measured readings. Dashed: the fitted trend projected to the first red limit it reaches "
                       "within 60 days.")

            if st.button("🧠 Write a maintenance plan with Gemini"):
                try:
                    with st.spinner("Planning..."):
                        brief = planner_brief(fc, API_KEY, MODEL, limiter=ss.limiter)
                    st.markdown(f"**{brief['headline']}**")
                    for a in brief["actions"]:
                        st.markdown(f"- **{a['machine']}** ({a['when']}): {a['what']}")
                    if brief["watch"]:
                        st.markdown("Keep watching: " + "; ".join(brief["watch"]))
                except LLMUnavailable as e:
                    st.info(f"Gemini not available ({e}). The table above is the plan.")

# ================================================================== ABOUT
with tab_about:
    st.markdown("""
### How the work is split between code and AI
| Job | Done by |
|---|---|
| Current unbalance (NEMA MG1), load ratio, voltage unbalance, single phasing | Python, unit tested |
| Trend fitting and days-to-limit forecast (Theil-Sen, robust to bad readings) | Python, unit tested |
| Reading the nameplate photo, spotting visible damage in photos | Gemini vision |
| Choosing the next best check and re-ranking causes after each answer | Gemini (offline rule engine as backup) |
| Explaining, planning and writing the work order text | Gemini |

### Guard rails
- **Safety floor:** the AI can raise urgency but never set it below what the measured numbers demand.
- **Nameplate cross-check:** kW, V and A read from the photo are checked against each other
  (P = 1.732 x V x I x pf x efficiency); a mismatch marks the reading low confidence.
- **No repeated checks, step limit of 8,** and an honest "most likely, not confirmed" if no check confirms a cause.
- **What the likelihood bars mean:** after every answer Gemini gives each candidate cause a weight with the
  evidence for it. Python then drops invalid values, rescales the weights to total 100 and sorts them. So the
  bars rank causes against each other; they are not measured probabilities. In offline mode the weights come
  from the rule base (for example, single phasing removes the overload causes).
- **Offline mode:** every feature except photos still works without the API.

### Thresholds
Current unbalance >5% watch, >10% investigate, >20% severe. Load >100% of rated warning, >115% critical.
Voltage unbalance >1% notable, >2% high. A phase under 10% of the others' average is single phasing.
""")
