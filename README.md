# ⚡ Machine Fault Explainer

An AI assistant for factory maintenance technicians. You enter a three-phase motor's
phase currents (and, optionally, line voltages) plus what you saw, heard or smelled.
The app computes the electrical checks in code, then Google Gemini explains the
likely causes, how urgent it is, and the safe order of checks.

**Live demo:** _add Streamlit link here_
**Video walkthrough:** _add YouTube link here_

Built solo by Paschal Okoh for **AI OpenBuild 2026** (Devpost).

---

## Who it is for and why

I did my industrial training in the maintenance department of a food factory's dry
seasoning section (mixers, cube presses, wrappers, sachet packers). Technicians there
log motor currents per phase against the nameplate rating, but a sheet of numbers
does not tell a junior technician *what is wrong* or *what to check first*. Faults
like a lost phase or a slipping belt are often found late, after a motor burns out
or a batch is lost.

Machine Fault Explainer turns one reading plus a few observations into:

- the measured checks (current unbalance, load vs rated, voltage unbalance, single phasing)
- an urgency verdict (run normally / monitor / plan a repair / stop now)
- 2 to 4 ranked likely causes, each citing the evidence it is based on
- ordered checks marked 🔒 isolate first, ⚠️ live measurement, or 👁️ visual
- what to record next time, and what could make the answer wrong

It also checks a whole **motor load log (CSV)** at once and sorts machines worst first.

## How the AI is used

| Part | Done by | Why |
|---|---|---|
| Current unbalance (NEMA MG1 method), load ratio, voltage unbalance, single phasing | Python (`analysis.py`), unit tested | Numbers must be exact; LLMs are unreliable at arithmetic |
| Combining findings + symptoms + free-text notes into ranked causes and checks | Gemini (`gemini-2.5-flash`, JSON mode, temperature 0.2) | This is reasoning over messy evidence, which is what LLMs are good at |
| Safety floor: AI urgency can never be lower than the computed severity | Python (`validate_explanation`) | A model must not tell someone to keep running a single-phasing motor |
| Offline answer when the API is down or no key is set | Rule-based fallback | The tool should never leave a technician with nothing |

**Example input:** Cube press, rated 10 A, L1 14.8 A, L2 15.1 A, L3 0.2 A; symptoms
"humming but not starting"; note "hums loudly after restart, body very hot".

**Computed in code:** SINGLE_PHASING (critical) on L3, OVERLOAD (151% of rated).

**AI output (shape):** urgency `stop_now`; top cause "blown fuse or open phase upstream"
citing SINGLE_PHASING and the humming symptom; first check "isolate, lock out and
prove dead, then check the three fuses and contactor contacts".

## Testing

- `pytest` runs 24 unit tests: every threshold in the analysis engine, bad input
  rejection, the safety floor, em dash cleaning, malformed model output, and the
  fallback path (no key, invalid key).
- `evals/run_eval.py` runs six labelled fault cases through Gemini and checks valid
  JSON, urgency at or above the safety floor, the expected cause in the top two,
  evidence cited for every cause, and a safe first check. Results: `evals/results.md`.

## Limitations and failure cases

- **Not a diagnosis.** It suggests what to verify. A qualified person must confirm on site.
- **Single readings only.** It does not see trends over time; a slowly rising current is missed
  unless you compare logs yourself.
- **Clamp meter errors pass straight through.** If a reading is mistyped (for example 1.5 A
  instead of 15 A), the app will report single phasing. It cannot tell a typo from a fault.
- **Motor types.** Thresholds assume three-phase induction motors with a 1.15 service factor.
  VFD-driven motors and single-phase motors are out of scope.
- **Light load is ambiguous.** Very low current can mean a broken belt or simply an empty
  machine; the app flags it as info and relies on the symptoms to decide.
- The sample log values are illustrative, built in the same format as a real logbook
  (rated vs actual current per phase); they are not real plant measurements.

## Run it yourself

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your Gemini key
streamlit run app.py
pytest -q
GEMINI_API_KEY=... python evals/run_eval.py
```

Get a free Gemini key at [aistudio.google.com](https://aistudio.google.com/apikey).
Without a key the app runs in offline rule-based mode.

## Deploy (Streamlit Community Cloud, free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Create app → this repo → branch `main` → file `app.py`.
3. Advanced settings → Secrets → paste `GEMINI_API_KEY = "..."` → Deploy.

## Stack and credits

- Python, [Streamlit](https://streamlit.io), pandas
- [Google Gemini API](https://ai.google.dev) via the `google-genai` SDK
- Unbalance method: NEMA MG1 (max deviation from average / average)
- **AI assistance disclosure:** I used Claude (Anthropic) as a coding assistant to write
  and test this code during the event. The problem, the machines, fault cases and
  thresholds come from my own maintenance training; I reviewed and tested the output.

## Team

- **Paschal Okoh** (solo): problem definition from industrial training, electrical fault
  logic, testing, demo.
