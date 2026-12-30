# Would you call if you remembered your opponent?

The same hand, public history and random state. One Pranjol has the previous three games in memory. The other starts fresh and still learns during the current game. Only the retained policy acts. Both score the **same** alternative at the same decision.

## Against Adaptive · seed 841033

The opponent just claimed 3 cards. The pile holds 3. Would you challenge or make a 1-card bluff?

| Memory | Chance their claim is false | Risk they challenge your play |
|---|---:|---:|
| Reset | 38.00% | 27.20% |
| Retained | 37.47% | 68.97% |

<details>
<summary>Reveal both decisions</summary>

| Memory | Challenge score | Play score | Choice |
|---|---:|---:|---|
| Reset | -0.720 | -0.088 | **Play** |
| Retained | -0.752 | -1.759 | **Challenge** |

Memory made the opponent's claim look slightly more credible. But the opponent also looked far more likely to call our bluff. That made challenging the less costly move under this scoring rule.

</details>

## Against Honest · seed 841003

The opponent just claimed 3 cards. The pile holds 3. Would you challenge or make a 1-card truthful play?

| Memory | Chance their claim is false | Risk they challenge your play |
|---|---:|---:|
| Reset | 90.85% | 35.00% |
| Retained | 68.48% | 35.86% |

<details>
<summary>Reveal both decisions</summary>

| Memory | Challenge score | Play score | Choice |
|---|---:|---:|---|
| Reset | +2.451 | +2.400 | **Challenge** |
| Retained | +1.109 | +2.434 | **Play** |

The challenge score fell enough for the truthful play to overtake it. The Honest opponent never bluffs. The high estimates here expose an error in how the heuristic interprets a rare hand after seeing a self-selected claim.

</details>

## How the scores work

A challenge scores (twice the estimated bluff probability minus one) × pile size. A play scores cards shed plus the risk-weighted new pile for a truthful play, or minus that amount for a bluff. Passing scores −1 when legal. These are short-term card scores. They do not estimate the probability of winning.

## Selection and limits

First challenge disagreement in game four for each synthetic family. The family name is a reporting label. Policy inputs exclude that label. The current public history includes all challenge reveals and excludes private draws by the opponent.

| Opponent | Eligible decisions | Challenge flips |
|---|---:|---:|
| Honest | 5 | 4 |
| Math | Prefix capped | — |
| Random | 3 | 0 |
| Adaptive | 33 | 6 |

These selected examples cannot establish a win benefit. The public replay verifies the arithmetic from [recorded inputs](memory_replay.json). The original game simulation uses the research checkout.

```sh
python -m analysis.render_memory_replay | diff - results/memory_replay.md
```
