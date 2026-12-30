# Project status

**Phase 0 · Public checkout verification · 2026-12-29**

Bluff asks whether predicting deception helps an agent make better decisions in
a two-player card game. The public checkout contains the original simulator,
agent prototypes and web source. The hosted site is versioned separately.
Results from different rulesets must be tracked separately.

| Area | Status |
| --- | --- |
| Local environment | Python 3.12 CPU on Linux. Exact resolved packages in [requirements-ci.txt](requirements-ci.txt). |
| Tournament smoke | `python test_bots.py --games 20 --seed 20261005` completed. The missing checkpoint produces a runtime warning and a fallback in neural matchups. This is a simulator smoke test. |
| Playable demo | [Hosted frontend](https://bluff-study.vercel.app/) and `/api/bots` returned HTTP 200 on 2026-12-29. `/api/health` returned 404. On 2026-12-30 isolated Chromium with both recording and memory off reached a human turn after Pranjol opened. A complete hosted game and cold-start time still need verification. |
| Historical effect-size claim | The 4.9–5.8 percentage-point figure has no verified public command, results artifact or checkpoint. Exclude it from resume and project claims pending reproduction. |
| Training | The legacy continuous trainer test uses synthetic fixtures. Its live database ingestion is unfinished. No downloadable trained checkpoint is part of this checkout. |
| Research metrics | Benchmark in progress. Headline results require a public artifact, ruleset, configuration, seed manifest and reproducible analysis. |

## What CI checks

The [first GitHub Actions run](https://github.com/Prajwal-k-tech/bluff/actions/runs/52577670498)
passed. A separate clean-venv run with local Chromium and Next.js completed
with 98 passed and seven skipped.

The Python job runs the public backend/simulator tests and the seeded tournament
smoke. The optional paper checks skip when the unpublished manuscript directory
is absent. The browser suite is run separately because it needs Next.js, system
Chromium and two local servers.

## Historical evidence

The [historical detector report](results/historical_detector.md) includes the
paired synthetic outcomes and a one-command scoring replay. It uses the
Aces-first simulator. The replay recovered the archived estimates and did
not corroborate the resume's quoted range. It does not rerun the experiment
or estimate the current demo's strength.

## Next gate

Prespecify the detector ablation and match it to the relevant simulator,
checkpoint and opponent profiles. Report the paired estimate and uncertainty
alongside any censoring. Keep the forecast and decision endpoints separate.

## Synthetic memory probe • 2026-12-30

Run `python -m analysis.bluff_stream_probe | diff - results/m1_stream_probe.json`
with the CI Python version. Arrays contain the estimate and lower and upper
percentile bootstrap limits. Each seed is one unit. The same seed draws
drive all four estimators. Lower Brier is better. The mixture beat decay
after the switch and lost on stable streams, failing the joint criterion.
The switch coincides with a fresh reset, which favors that comparator.
The timing metric counts observations until a forecast first exceeds half,
with censoring at the horizon. These are artificial binary opportunities.
No cards, strategic opponents, hidden labels or terminal wins are simulated.
