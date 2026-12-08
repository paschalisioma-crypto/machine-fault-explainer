# ⚡ Machine Fault Explainer

**An AI maintenance copilot for three-phase motors.** Point your phone at the motor
nameplate, enter the clamp-meter readings, and the app walks you to the root cause one
safe check at a time, then writes the work order. Feed it weeks of load logs and it
tells you which machine will fail next, and roughly when.

**Live demo:** https://machine-fault-explainer.streamlit.app
**Video walkthrough:** _add YouTube link here_

Built solo by Paschal Okoh for **AI OpenBuild 2026** (Devpost).

---

## The problem

I did my industrial training in the maintenance department of a food factory's dry
seasoning section (ribbon and ploughshare mixers, cube presses, wrappers, sachet
packers). Technicians log motor currents per phase against the nameplate rating, but:

- a sheet of numbers does not tell a junior technician **what is wrong or what to check first**
- nameplates are dusty, faded and on hot machines; rated values get guessed
- logs are filed, not analysed, so a motor drifting toward failure is noticed only when it trips or burns

## What it does

### 1. 📷 Snap the nameplate (Gemini vision)
Upload a photo of the motor nameplate. Gemini reads kW, rated current, voltage, RPM,
frequency, power factor and connection, handles dual ratings (230/400 V, delta/star),
and fills in the form. The app then **cross-checks the numbers against each other**
(P = 1.732 x V x I x pf x efficiency): if the implied efficiency is impossible, a digit
was probably misread and the reading is marked low confidence.

You can also upload a photo of a terminal box, contactor, cable or belt; Gemini lists
visible damage and safety hazards and that evidence feeds the diagnosis.

### 2. 🔧 Guided troubleshooting loop
From the phase currents the app computes current unbalance (NEMA MG1), load vs rated,
voltage unbalance and single phasing **in code**. Then Gemini runs a diagnostic loop:

1. ranks 2 to 5 possible causes with probabilities, citing the evidence
2. picks the **next best check** (fast, safe, and good at separating the top causes),
   marked 🔒 isolate first, ⚠️ live measurement, or 👁️ visual
3. the technician taps what they found ("One fuse blown", "Looks OK", "Could not check")
4. Gemini re-ranks the causes and picks the next check, until one is confirmed

At the end it produces a **work order PDF**: readings, findings, every check and answer,
root cause, corrective action, parts, and a sign-off block (lockout confirmed,
currents re-measured after repair).

### 3. 📈 Failure forecast from load logs
Upload a CSV of repeated readings (`date, machine, rated_current, l1, l2, l3`). For each
machine the app fits a **robust Theil-Sen trend** to load % and unbalance % (the median
of all pairwise slopes, so one mistyped reading cannot trigger a false alarm) and
predicts the days until each limit is crossed. Machines are sorted into *Already past
limit / Act this fortnight / Schedule maintenance / Watch / OK*, with a chart and a
confidence level from the fit. Gemini then turns the table into a short plan for the
maintenance supervisor.

## How the AI is used

| Job | Done by | Why |
|---|---|---|
| Unbalance, load ratio, single phasing, voltage unbalance | Python (`analysis.py`), tested | Numbers must be exact; LLMs are unreliable at arithmetic |
| Trend fitting, days-to-limit forecast | Python (`forecast.py`), tested | Same reason; also reproducible |
| Reading nameplates, spotting visible damage | Gemini vision (`vision.py`) | Messy real-world photos |
| Choosing the next check and re-ranking causes after each answer | Gemini (`troubleshoot.py`) | Reasoning over mixed evidence and the technician's answers |
| Summaries, maintenance plan, work order text | Gemini | Plain-language communication |

Model: the newest available Gemini Flash model (the app tries `gemini-flash-latest`, then 3.7, 3.6, 3.5 Flash, and remembers the first that answers, because Google retires model names often). JSON mode, temperature 0 to 0.2. Every reply is
validated before it reaches the screen.

## Guard rails (the part I care most about)

- **Safety floor:** if the measured numbers say a motor is critical, the AI can never
  lower the urgency.
- **Lockout first:** any check inside a panel or on the motor must say to isolate,
  lock out and prove dead, unless it is a live measurement for a qualified person.
- **No loops:** a check can't be repeated; after 8 steps the app stops and reports the
  most likely cause as *not confirmed* instead of pretending.
- **Plausibility filter on vision:** impossible values (for example 99,999 RPM) are
  discarded; kW, V and A must agree with each other.
- **Offline mode:** if Gemini is down or no key is set, a rule-based engine runs the same
  troubleshooting protocol, so the tool never leaves a technician with nothing.
  (Photo features need the API.)

## Built to survive real use

The first live test failed: Google had retired the model name the app used, and the
next model answered "503, high demand". The app fell back to offline mode as designed,
but it showed me the AI layer needed proper engineering. `llm.py` now has:

| Problem | What the app does |
|---|---|
| Model names get retired (404) | Tries a list of current Flash models, remembers the first that answers |
| Gemini overloaded (503) or quota hit (429) | **Retries with exponential backoff and jitter** (about 1 s, 2 s), then moves to the next model |
| A request hangs | **45 s timeout** on every HTTP request |
| Gemini keeps failing | **Circuit breaker**: after 3 failed calls, skip Gemini for 60 s and answer offline at once instead of making the technician wait |
| Streamlit reruns, undo, double clicks | **Response cache** (1 h TTL, keyed by a hash of the prompt and images): the same question is never paid for twice, so calls are **idempotent** |
| One user burning the free quota | **Rate limit**: token bucket per browser session (40 AI calls per 10 min, configurable) |
| 12 MB phone photos | Rejected over 10 MB; anything larger than 1600 px is **downscaled** before upload (faster, cheaper, fewer timeouts) |
| Huge CSV logs | 5 MB / 20,000 row limit with a clear message; forecasts **cached** by file content |
| "Is it working?" | **Logging** of every AI call (model, attempt, latency, error) and a **System health** panel: model in use, calls, cache hits, avg and p95 latency, breaker state, remaining budget |
| Turning features off in an emergency | **Feature flags** in Streamlit secrets: `ENABLE_VISION = "0"`, `MFE_DISABLE_AI = "1"`, `AI_CALLS_PER_10_MIN` |
| A change breaking the demo | **CI**: GitHub Actions runs all unit tests and a headless end-to-end smoke test on every push; dependency versions have tested lower bounds |
| Running it outside Streamlit Cloud | **Dockerfile** (non-root user, health check on `/_stcore/health`) |

Things from the usual "production checklist" I deliberately did **not** add: Kubernetes,
load balancers, sharding, message queues, sagas, multi-region. This is a single-user tool
with no database and one external API; those would add moving parts without fixing a
real failure. If it grew into a plant-wide system (shared logs, many technicians), the
next steps would be a database with backups for the logs and a queue for photo jobs.

## Security and operations

- **Secrets:** the Gemini key lives only in Streamlit secrets; `.streamlit/secrets.toml` is
  git-ignored and the key is never logged or shown.
- **Prompt injection:** every prompt tells Gemini that technician notes and photos are data,
  not instructions; the safety floor means even a manipulated reply cannot lower urgency.
- **XSS / markdown injection:** all AI text and technician notes are sanitised (HTML tags,
  links and images removed) before display; XSRF protection is on.
- **No database, no URL fetching:** so SQL injection and SSRF do not apply.
- **TLS:** served over HTTPS by Streamlit Cloud.
- **Observability:** trace id on every AI log line; System health panel shows model,
  calls, cache hits, avg and p95 latency, circuit breaker state, and success rate against a
  **95% SLO** with the remaining error budget.
- **Alerts:** a scheduled GitHub Action checks the live app every 6 hours; a failure emails
  the owner (and keeps the free app warm, reducing cold starts).
- **Versioning:** semantic versions in `version.py`, shown in the app, history in
  `CHANGELOG.md`. **Incidents** are written up in `POSTMORTEM.md`.

## Testing

- `pytest`: **61 unit tests** covering every threshold, the Theil-Sen forecast (including
  an outlier test), days-to-limit maths, the troubleshooting loop (confirm, re-rank,
  end unconfirmed, step limit, no repeats, safety floor), nameplate cross-checks, photo
  output validation, PDF generation with unusual characters, and the reliability layer
  (model fallback, backoff, circuit breaker, cache, rate limit, feature flags, input limits).
- `tests/smoke_app.py`: runs the whole app headless: sample case, two troubleshooting
  answers, root cause, work order button, forecast tab. CI runs both on every push.
- `evals/run_eval.py`: six labelled fault cases run through Gemini, checking valid JSON,
  urgency at or above the safety floor, the expected cause in the top two, evidence
  cited, and a safe first check. Results go to `evals/results.md`.

## Limitations and failure cases

- **Not a diagnosis.** It suggests what to verify; a qualified person confirms on site.
- **Typos look like faults.** One reading of 1.5 A instead of 15 A is reported as single
  phasing in the Diagnose tab. (The forecast tab is robust to a single bad reading, but
  the live diagnosis cannot tell a typo from a lost phase.)
- **Forecasts assume a steady trend.** Sudden failures (a bearing seizing overnight) give
  no warning in current data. Fewer than 4 readings, or a weak fit, are labelled as such.
- **Nameplate photos:** glare, paint and worn stamping lower accuracy; the app shows
  confidence and asks you to confirm before using the values.
- **Scope:** three-phase induction motors with a 1.15 service factor. VFD-driven and
  single-phase motors are out of scope.
- **Data:** the sample logs are illustrative, made in the same format as a real plant
  logbook; they are not real plant measurements.

## Run it yourself

```bash
pip install -r requirements-dev.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your Gemini key
streamlit run app.py
pytest -q
GEMINI_API_KEY=... python evals/run_eval.py
```

Free Gemini key: [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

## Deploy (Streamlit Community Cloud, free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Create app, pick this repo, branch `main`, file `app.py`.
3. Advanced settings, Secrets: `GEMINI_API_KEY = "..."`, then Deploy.

## Project structure

```
app.py            Streamlit UI (3 tabs)
analysis.py       electrical checks per reading
forecast.py       Theil-Sen trends, days to limit, AI planner brief
troubleshoot.py   guided loop: Gemini engine + offline rule engine
vision.py         nameplate reader + photo inspection, with validation
explainer.py      first assessment of a reading
workorder.py      PDF work order
llm.py            Gemini wrapper: fallback, retries, breaker, cache, rate limit, metrics
tests/            61 unit tests + headless smoke test
.github/workflows CI: tests on every push
Dockerfile        container with health check
evals/            Gemini evaluation on labelled cases
```

## Stack and credits

- Python, Streamlit, pandas, Altair, fpdf2
- Google Gemini API via `google-genai`
- Unbalance method: NEMA MG1. Trend method: Theil-Sen estimator.
- **AI assistance disclosure:** I used Claude (Anthropic) as a coding assistant to write
  and test this code during the event. The problem, the machines, the fault cases and the
  safety rules come from my own maintenance training; I reviewed and tested the output.

## Team

- **Paschal Okoh** (solo): problem definition from industrial training, electrical fault
  logic, testing, demo.

## Image credits
- `sample_data/nameplate_malmbergs_0.37kW.jpg`: "Motor nameplate Malmbergs.jpg" by Olgailga2, Wikimedia Commons,
  dedicated to the public domain (CC0). Used as the demo nameplate photo.
- `sample_data/burned_contactor_asurnipal.jpg`: "Burned Contactor-01ASD.jpg" by Asurnipal, Wikimedia Commons,
  licensed CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Burned contact on one pole of a
  star-delta starter contactor. Used unchanged (re-saved at 960 x 1280) as the demo damage photo.
