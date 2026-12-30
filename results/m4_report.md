# What does learning the change rate buy?

Across 16 synthetic histories, 240 games supplied 5,081 voluntary responses including prefixes. 26 games hit the decision limit. Observations up to that limit count. Automatic challenges do not.

After three games we copied the same bot, memory and random state into four branches. Each played the same three new deals against a freshly initialized Honest, Math, Random or Adaptive opponent. The same-family control also restarts the opponent. This tests persistence of a style, not a returning individual's memory.

## Voluntary challenge prediction

Negative differences favor hazard averaging. Each entry is a Brier difference with a paired 95% interval. Equal weight per history, then per changed destination. The bootstrap resamples histories within source families and keeps sibling branches together.

| Comparator | Same family | Changed family | Changed minus same |
|---|---:|---:|---:|
| decay | +0.00004 [-0.00259, +0.00259] | -0.00612 [-0.00901, -0.00341] | -0.00616 [-0.01022, -0.00239] |
| fixed | -0.00315 [-0.00441, -0.00195] | -0.00077 [-0.00199, +0.00032] | +0.00238 [+0.00114, +0.00371] |
| incumbent | +0.00775 [+0.00428, +0.01185] | -0.01143 [-0.01567, -0.00751] | -0.01917 [-0.02454, -0.01430] |

**Advance gate failed.** Required improvement in both family conditions against decay and fixed hazard.

The fixed control uses the initial mean change rate of the Bayesian mixture. Both and the decay model start with Beta(1,1) in each packet-size and pile-size group. The incumbent also pools evidence across groups, so its comparison cannot isolate forgetting. A difference between schedules does not show that the model detected a switch at a particular time.

This is a development panel with four histories per source family. The forecasters observed identical play without controlling decisions. No win effect was measured. The public replay starts from [synthetic aggregates](m4_forks.json).

```sh
python -m analysis.score_memory_forks | diff - results/m4_scores.json
python -m analysis.render_memory_forks | diff - results/m4_report.md
```
