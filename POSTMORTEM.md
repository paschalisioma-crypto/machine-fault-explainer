# Postmortem: first live deployment, 8 Dec 2026

Blameless write-up of three incidents hit while putting the app online. Times are
Lagos time (WAT).

## Summary
On first deployment every AI feature silently fell back to offline mode. Three separate
causes appeared one after another: a retired model name, an overloaded model, and a
dependency pin the cloud could not install. No wrong advice was shown at any point,
because the offline engine and the safety floor took over as designed.

## Impact
- About 45 minutes where users got rule-based answers instead of Gemini answers.
- About 3 minutes where the app did not start at all (incident 3).
- No unsafe output: urgency for the critical test case stayed "Stop the motor".

## Timeline
| Time | Event |
|---|---|
| 12:25 | App deployed; first test shows "Engine: offline (404 NOT_FOUND ... gemini-2.5-flash is no longer available to new users)" |
| 12:30 | Fix 1 pushed: try a list of current models, remember the first that answers |
| 12:31 | Retest: model found, but "503 UNAVAILABLE ... high demand"; app falls back offline |
| 12:40 | Fix 2: retries with exponential backoff and jitter, timeouts, circuit breaker, cache |
| 12:44 | Exact version pins pushed; cloud install fails: `pillow==13.0.0.post1` does not exist on PyPI |
| 12:47 | Fix 3: tested lower bounds instead of exact pins; app installs and starts |
| 12:45 | Live log: every model answers **504 at exactly our 20 s deadline**; calls take 13 to 25 s |
| 12:49 | Fix 4: minimal thinking level, parallel first calls; two calls succeed (13 s, 16 s) |
| 12:52 | Follow-up call still 504s; Fix 5: Flash-Lite models first, output capped |
| 12:56 | Full loop verified live: 3 Gemini checks to a confirmed root cause and work order |

## Root causes
4. **Slow default reasoning.** Newer Flash models spend 15 s+ thinking before answering;
   our structured task needs a fast model, not deep reasoning.
1. **Hard-coded model name.** Google retires model names for new keys. One name in the
   code meant one point of failure.
2. **No retry on transient errors.** A 503 is temporary, but the code treated it as final.
3. **Pins copied from a dev machine.** The local package mirror had a build number
   (`.post1`) that the public index does not. Dependency hell, created by trying to avoid it.

## What went well
- The offline fallback worked every time: the app never crashed or showed a blank answer.
- The safety floor kept the critical case at "Stop the motor" in offline mode.
- Error text was visible in the UI, so each cause was found within minutes.

## Fixes and follow-ups
- [x] Model fallback list with memory of the working model (`llm.py`)
- [x] Retries with backoff, timeouts, circuit breaker, cache, rate limit
- [x] Short, readable error messages plus a trace id per request
- [x] Version ranges instead of exact pins; CI installs from `requirements.txt` on every push
- [x] Uptime check that emails the owner if the live app stops responding
- [ ] Run the Gemini eval (`evals/run_eval.py`) as a scheduled job, not just by hand

## Lessons
Anything outside our code (model names, package indexes, a provider's load) will change.
Design for it: fall back, retry with care, and make failures visible.
