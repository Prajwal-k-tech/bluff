# When should a bot forget?

Synthetic binary observations only. The model updates the probability of four possible change rates after each observation, including no change. The comparator discounts previous counts by 5% per observation.

Each schedule uses 64 paired seeds, with a randomized onset and 80 scored observations per seed. Lower Brier is better. Brackets give 95% percentile bootstrap intervals over paired seeds.

| Schedule | Hazard average | Decay | Paired difference [95% CI] |
|---|---:|---:|---:|
| stable | 0.13127 | 0.13222 | -0.00095 [-0.00151, -0.00034] |
| abrupt | 0.15348 | 0.18832 | -0.03484 [-0.03763, -0.03220] |
| gradual | 0.19172 | 0.20420 | -0.01248 [-0.01426, -0.01066] |

**All three upper bounds below zero?** Yes

## How quickly did the forecast reverse?

Mean observations before crossing 50% in the new direction, capped at 80. The remaining columns show mean Brier scores. Comparisons with the other controls are descriptive.

| Memory | Abrupt delay [95% CI] | Stable | Abrupt | Gradual |
|---|---:|---:|---:|---:|
| average | 4.64 [4.25, 5.09] | 0.13127 | 0.15348 | 0.19172 |
| decay | 13.61 [13.11, 14.11] | 0.13222 | 0.18832 | 0.20420 |
| fixed | 3.45 [3.12, 3.86] | 0.13605 | 0.14801 | 0.18589 |
| retain | 68.16 [66.12, 70.22] | 0.12995 | 0.35272 | 0.34579 |
| fresh | 6.22 [5.42, 7.08] | 0.15219 | 0.16687 | 0.19189 |

Fixed uses a constant change hazard. Retain preserves all evidence. Fresh resets every 20 observations. The schedule changes once at most, between probabilities 0.15 and 0.85. The same seeds recur across schedules. Actual card play involves selective reveals, correlated opportunities and strategic responses. This probe estimates no gameplay win effect.

[Source](../analysis/bluff_hazard_probe.py) · [Intervals and diagnostics](m2_hazard_probe.json)

From the repository root with Python 3.12

```sh
python -m analysis.bluff_hazard_probe | diff - results/m2_hazard_probe.json
python -m analysis.render_hazard_probe | diff - results/m2_hazard_probe.md
```
