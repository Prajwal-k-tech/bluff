# Historical detector ablation

Synthetic Aces-first experiment. The current hosted game uses a different ruleset.
The command below regenerates this table from paired outcome rows.

```bash
python -m experiments.replay_historical_detector
```

Score is win + half a draw. Intervals are pointwise 95% bootstrap intervals
over eight replicate blocks, with 2,000 resamples. Positive values favor
the detector. The compared policies share the schedule and candidate seat.

| Scenario | Memory | Pairs | Detector W–L–D | Control W–L–D | Difference, pp (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| stationary | fresh | 512 | 239–2–271 | 173–0–339 | +6.25 [+4.00, +8.59] |
| stationary | persistent | 512 | 239–1–272 | 188–0–324 | +4.88 [+2.64, +7.52] |
| switching | fresh | 512 | 242–0–270 | 181–0–331 | +5.96 [+4.98, +7.03] |
| switching | persistent | 512 | 230–2–280 | 195–2–315 | +3.42 [+1.86, +4.98] |

The [paired results](historical_detector_pairs.json) preserve the game
and bootstrap seeds, schedule keys, ruleset, and source checksum. The third
arm of the original trial evaluated removal of the action network and is
outside this detector-only comparison.

This is an analysis replay of a historical synthetic experiment. It gives
no estimate of improvement against people or under the live ruleset.
