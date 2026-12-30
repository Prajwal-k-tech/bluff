# Learning from a bluff you never challenge

A rank chosen after looking at a hand conveys information. A rare triple of a predetermined rank can be an ordinary opening when the player chooses their strongest group. The incumbent can overestimate deception here.

## What the agent can observe

Count copies of the announced rank in your own hand. If the opponent leads all q copies they hold, your count follows a hypergeometric distribution with 4−q matching cards among 38. If rank and packet are random, your count instead comes from 4 among 52. We update a grid of mixing weights by the likelihood of that count. No challenge or truth label is needed for the update.

These are simplified hypotheses for the first play of a fresh deal. The model shares a weight across packet sizes. It cannot assume the same distribution after cards have changed hands.

## Synthetic opening forecasts

Sixteen streams of 32 initial deals. Score the last 16 per stream. Simulator truth is used only for scoring. Lower Brier is better.

| Opponent | Fresh incumbent | Fixed mixture | Learned mixture |
|---|---:|---:|---:|
| Honest | 0.5814 | 0.1897 | 0.0127 |
| Math | 0.5475 | 0.1842 | 0.0108 |
| Random | 0.1267 | 0.2280 | 0.0617 |
| Adaptive | 0.5717 | 0.1797 | 0.0129 |

- Learned minus fresh incumbent **-0.4323** (95% family-stratified bootstrap interval [-0.4597, -0.4006]).
- Learned minus fixed mixture **-0.1709** (95% family-stratified bootstrap interval [-0.1874, -0.1562]).

## Did the changed decision help?

Separate pilot with up to three completed prior games. Both arms inherit the same incumbent profile. Only the first defensive forecast can change. The agent always responds second on the evaluation deal.

Across 16 paired games, 3 opening choices changed. The intervention gained 1 win and lost 1. Both won 8 pairs and both lost 6. The pilot failed its advancement rule. The sample is too small to establish equivalence.

These panels differ in prior exposure, comparator and endpoint. The forecast gain cannot be treated as a gameplay gain. Neither panel measures human strength.

[Forecast inputs](m11_overlap.json) · [Acting inputs](m12_acting.json)

Replay the aggregate analysis with Python 3.12. The research engine is needed to regenerate the games.

```sh
python -m analysis.report_opening_overlap | diff - results/opening_overlap.md
```
