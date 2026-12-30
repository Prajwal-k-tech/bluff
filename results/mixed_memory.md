# Does a better opening forecast transfer to mixed players?

Twelve synthetic histories per experiment. Six opponents choose a random opening with probability 25%, six with probability 75%. Otherwise they open truthfully with their largest group. All play Math afterward. The opponent always leads.

The incumbent and the overlap model inherit the same completed games. Only the first defensive forecast changes. Each history receives four common evaluation deals at both checkpoints. The later checkpoint reuses those deals, so the two rows are dependent.

## [M13 MIXED](m13_mixed.json)

| Checkpoint | Completed games | Brier difference [95% CI] | Changed moves | Net win bounds |
|---|---:|---:|---:|---:|
| 3 attempts | 0–3 | -0.0439 [-0.1131, +0.0324] | 9/48 | +0.00% to +8.33% |
| 20 attempts | 11–19 | -0.0421 [-0.1323, +0.0475] | 9/48 | -2.08% to -2.08% |

**Advance rule failed.**

Late checkpoint lower-bound win difference [95% CI] -0.0208 [-0.0625, +0.0000].

## [M14 MATCHED](m14_matched.json)

| Checkpoint | Completed games | Brier difference [95% CI] | Changed moves | Net win bounds |
|---|---:|---:|---:|---:|
| 3 age | 3–3 | -0.0464 [-0.1075, +0.0235] | 10/48 | -6.25% to -2.08% |
| 16 age | 16–16 | -0.1065 [-0.1998, -0.0106] | 9/48 | -2.08% to +2.08% |

**Advance rule failed.**

Late checkpoint lower-bound win difference [95% CI] -0.0208 [-0.0625, +0.0000].

Exploratory paired change in relative Brier from three to sixteen completed games [95% CI] -0.0601 [-0.1005, -0.0237].

Negative Brier differences favor the overlap model. Positive win differences favor it. The stratified bootstrap resamples histories within each mixture. Changed decisions with unresolved games get worst and best possible outcomes. Identical first moves have identical remaining policies and randomness. Their paired effect is zero even if the game hits the 192-decision cap.

Only completed prior games enter memory. This can favor behavioral patterns that terminate quickly. The matched-age experiment allows at most 32 attempts. These are development tests, with no human performance inference.

Replay from stored synthetic summaries

```sh
python -m analysis.report_mixed_memory | diff - results/mixed_memory.md
```
