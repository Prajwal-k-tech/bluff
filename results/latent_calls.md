# Can they prove it? Will they call?

A player who can prove a lie may still choose to play on. This model learns two challenge rates and combines them using the probability that the opener can prove the reply false. It never receives the opener’s hidden cards.

## How it learns

For each possible pair of challenge rates, the forecast is **P(proof) × rate with proof + P(no proof) × rate without proof**. A challenge increases the weight of hypotheses predicting a call. A play or pass increases the weight of hypotheses predicting no call. After each observed response, 5% of the mass returns to the uniform prior. The two rates are model parameters. The data do not identify a player's actual reasoning.

## 372 scored synthetic responses

Each of 32 histories contains 48 fresh-deal openings. A fixed incumbent chooses its first reply. Only plays create challenge opportunities. The final 24 deals per history form the evaluation window. The opener and responder policies are crossed experimentally. Half of the histories switch responders at the midpoint.

| Control | Stable Brier difference | Switched Brier difference |
|---|---:|---:|
| One rate, same forgetting | -0.1012 [-0.1516, -0.0538] | -0.0550 [-0.0996, -0.0092] |
| Pooled call frequency | -0.0950 [-0.1461, -0.0470] | -0.0514 [-0.0977, -0.0068] |
| Proof probability as a floor | -0.0484 [-0.1007, -0.0085] | -0.0464 [-0.0870, -0.0135] |
| Two rates, no forgetting | +0.0125 [+0.0100, +0.0153] | -0.0124 [-0.0294, +0.0024] |

Negative differences favor the learner. Brackets are 95% percentile intervals resampling whole synthetic histories. The panel has one history per policy combination per condition. The static comparison is secondary. Forgetting hurt on stable histories and its advantage after switches remains uncertain.

This experiment measures prediction on selected replies. It does not measure whether choosing a different reply wins more often.

## Replay every forecast

From the repository root with Python 3.12, no dependencies or checkpoint needed.

```sh
python -m analysis.replay_latent_calls | diff - results/latent_calls.md
```

[Model and bootstrap](../analysis/replay_latent_calls.py) · [Synthetic histories](m18_events.json) · [Proof audit](proof_response.md)
