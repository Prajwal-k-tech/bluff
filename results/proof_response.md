# Would you call a bluff you could prove?

An opponent opens the round. We impose a false reply of each legal size on separate copies of that position. The opponent sees the packet size and the claimed rank. Only the evaluator sees the hidden cards.

If the opener started with three nines, a reply claiming two more nines must be false. The opener can count the cards they just played, too.

| Synthetic opener | Called with proof | Called without proof |
|---|---:|---:|
| Honest | 162/162 (100.0%, [100.0%, 100.0%]) | 0/94 (0.0%, [0.0%, 0.0%]) |
| Math | 162/162 (100.0%, [100.0%, 100.0%]) | 31/94 (33.0%, [27.1%, 37.9%]) |
| Adaptive | 162/162 (100.0%, [100.0%, 100.0%]) | 31/94 (33.0%, [27.1%, 37.9%]) |
| Random | 19/69 (27.5%, [13.9%, 42.0%]) | 41/187 (21.9%, [12.2%, 32.8%]) |

The three strategic policies challenged every provable reply in this panel. Random sometimes passed or played instead. Math and Adaptive also challenged without proof. Treating the probability of proof as the probability of a call can therefore err in either direction.

## Limits

These are artificial first-round replies on 64 fresh deals. Each opponent opens according to its own policy. The four branches share a deal and post-opening random state. Brackets are 95% percentile intervals resampling whole deals. All-success or all-failure samples have degenerate empirical intervals and cannot establish universal behavior. No human or win-rate claim.

[Synthetic responses](m16_proof.json) · [Memory experiment](mixed_memory.md)

```sh
python -m analysis.report_proof_response | diff - results/proof_response.md
```
