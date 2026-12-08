# Changelog

Versions follow [Semantic Versioning](https://semver.org): MAJOR.MINOR.PATCH.

## 1.5.0 (2026-12-08)
Changes from an outside review of the demo.
- Forecast chart: dashed projection from each machine's fitted trend to the first red limit it reaches,
  so the "days to limit" in the table can be read straight off the chart. Y axis starts at 0.
- Forecast table: readable column names (no more "confid"), plus a worked example of the days-to-limit sum.
- Cause bars renamed "Relative likelihood %", with a note and a How it works section on how they are made.
- Voltage unbalance card only appears when voltages were measured (no empty "n/a" card).
- "What could make this wrong" is now a callout box inside the assessment.
- Symptom pills show their full text.
- Low-confidence nameplate readings show as a warning, not a small caption.
- Navy and amber theme.
- Offline mode switch in the sidebar (rule engine only). Fixed: an empty key no longer falls back to the
  key in the environment, so offline mode really is offline.
- Demo damage photo: real burned contactor (CC BY-SA 4.0, credited). Photo inspection verified live.
- Demo nameplate is now a real photo (Malmbergs 0.37 kW, public domain, credited in the README).

## 1.4.4 (2026-12-08)
- UI: cause chart labels no longer overlap when only two causes remain; voltage
  unbalance shows "n/a" instead of a cut-off "not measured".

## 1.4.3 (2026-12-08)
- Speed: Flash-Lite models first (full Flash took 13 to 25 s per call in production),
  output capped at 1500 tokens.
- UX: answer buttons stacked one per line so their full text shows; a spinner now shows
  while Gemini re-ranks causes after each answer.

## 1.4.2 (2026-12-08)
- Fix: every model returned 504 at exactly the 20 s deadline because it was spending that
  time on hidden reasoning. Requests now ask for minimal thinking (dropped automatically
  if a model rejects it), and the first assessment and first troubleshooting step run in
  parallel.

## 1.4.1 (2026-12-08)
- Fix: live requests took over 50 s. `gemini-flash-latest` is retired for new keys and
  `gemini-3.7-flash` timed out under load, and the code retried the slow model.
  Now: fastest models first, no retry after a timeout, 20 s per request, 40 s total
  budget, then an instant offline answer.

## 1.4.0 (2026-12-08)
- Security: prompt-injection guard on every Gemini call; AI text and technician notes are
  sanitised before display (no HTML, links or images); XSRF protection on.
- Observability: trace id on every AI request log line, success-rate SLI against a 95% SLO
  with an error budget in the System health panel.
- Uptime check workflow that alerts by email if the live app stops answering.
- Version shown in the app; this changelog; incident postmortem.

## 1.3.1 (2026-12-08)
- Fix: exact version pins broke the cloud install (dependency hell, see POSTMORTEM.md).
  Switched to tested lower bounds.

## 1.3.0 (2026-12-08)
- Reliability layer: model fallback, retries with exponential backoff and jitter, timeouts,
  circuit breaker, response cache, per-session rate limit, image downscaling, input limits,
  feature flags, health panel, CI on every push, Dockerfile.

## 1.2.0 (2026-12-08)
- Nameplate reading and damage inspection with Gemini vision.
- Guided troubleshooting loop with live cause ranking and work order PDF.
- Failure forecast from load logs (Theil-Sen trends, days to limit).

## 1.0.0 (2026-12-08)
- First release: electrical checks in code, Gemini explanation, offline fallback.
