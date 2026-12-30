# Can adaptive memory predict a challenge in Bluff?

Synthetic development probe under `bluff-public-pile-v3`. 72 games, 1,553 voluntary responses. 4 games reached the decision cap. Observed prefixes count. Automatic calls and unresolved packets do not.

The acting bot stayed fixed. Shadow models predicted whether the opponent would challenge its packet before the response. They carried evidence across games in memory, grouped by packet size and pile size. Each sequence switched opponents after three games. Lower Brier is better.

| Phase | Hazard average minus control | Difference [95% CI] |
|---|---|---:|
| prefix | decay | +0.00029 [-0.00045, +0.00104] |
| prefix | incumbent | +0.00414 [-0.00363, +0.01347] |
| switch | decay | -0.00531 [-0.01278, +0.00052] |
| switch | incumbent | -0.01047 [-0.02087, -0.00087] |

**Advance gate** failed. All four upper limits must be negative. Each sequence has equal weight. Intervals resample whole sequences and reflect this small development panel only.

## Exploratory breakdown after the switch

Three sequences per direction. Descriptive only.

| Opponent change | Mean difference vs incumbent |
|---|---:|
| Honest → Math | -0.01501 |
| Math → Honest | -0.01147 |
| Random → Adaptive | -0.02283 |
| Adaptive → Random | +0.00744 |

Direction and incoming opponent are confounded. There is no stable control in this panel. The incumbent also uses a different smoothing prior. The design measures forecast differences, with no estimate of win gains.

Replay aggregate inference with Python 3.12. The public evidence branch does not include the research engine needed to regenerate the games.

```sh
python -m analysis.replay_arena_probe | diff - results/m3_arena_probe.md
```

[Sequence sums](m3_arena_probe.json)
