# Can a tell in one situation change predictions in another?

Suppose someone who used to challenge almost every packet suddenly stops. Should that affect the forecast for a different packet size? This model keeps several possible histories, one for each game where behavior might have changed. Every voluntary response updates their weights. Within each history it uses the incumbent's existing global and contextual counts.

At each game boundary the model assigns 10% prior probability to a new history. For a history predicting challenge probability p, a challenge multiplies its weight by p and a non-challenge by 1 − p. We normalize after each response. Setting the reset probability to zero reproduced the incumbent on every forecast.

**Synthetic development panel.** 16 independent prefixes, 240 games, 4,967 voluntary responses including prefixes. 20 games hit the decision cap. Observed prefixes count. Automatic calls are excluded.

## Brier difference against each control

Negative values favor shared memory. Each row compares forecasts on identical play. Brackets show paired 95% bootstrap intervals, resampling prefixes within source family and keeping all sibling branches together.

| Control | Same family | Changed family |
|---|---:|---:|
| incumbent | -0.00240 [-0.00779, +0.00097] | -0.03088 [-0.04161, -0.02089] |
| average | -0.00095 [-0.00545, +0.00378] | -0.01105 [-0.01682, -0.00471] |
| decay | -0.00316 [-0.00911, +0.00195] | -0.01966 [-0.02822, -0.01115] |

**Advance gate failed.** Both upper limits against the incumbent must be below zero. Average and decay are secondary context-specific controls from the [previous comparison](m4_report.md).

## Where did the difference come from?

Rows show the original family. Columns show the family after the fork. Each cell averages four prefix-level differences against the incumbent. These small cells are descriptive only.

| From / to | Honest | Math | Random | Adaptive |
|---|---:|---:|---:|---:|
| Honest | -0.01111 | -0.00479 | -0.01775 | -0.03063 |
| Math | -0.01846 | +0.00078 | -0.00908 | -0.05457 |
| Random | -0.02623 | -0.00337 | +0.00102 | -0.00524 |
| Adaptive | -0.14472 | -0.02423 | -0.03148 | -0.00028 |

Each three-game prefix was cloned into four three-game continuations with matched deals and seats. All opponents restart, including same-family controls. Shared memory only observed, so no win effect was measured. These synthetic families do not establish human adaptation or persistence across server restarts.

Replay the inference from [block aggregates](m5_forks.json) with Python 3.12. The public branch does not regenerate underlying games.

```sh
python -m analysis.score_shared_memory | diff - results/m5_scores.json
python -m analysis.render_shared_memory | diff - results/m5_report.md
```
