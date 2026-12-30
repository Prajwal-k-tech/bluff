# Would you call?

Your opponent plays one face-down card. You estimate a 60% chance of a bluff. The opponent still holds cards, so the challenge is voluntary. If you call correctly, they take the pile. If you miss, you take it. Only the last packet decides the challenge.

**Pick a pile, then choose before opening the answer.** These are invented continuation win probabilities for teaching. They are independent of the hosted game and the [measured synthetic results](forecast_and_decision.md).

## 2 cards in the pile

Win chances after a correct call **70%**, after a wrong call **40%**, and under your best non-call move **55%**.

<details>
<summary>Reveal the decision</summary>

**Call.** Calling gives 0.60 × 70% + 0.40 × 40% = **58%**. Continuing gives **55%**.

The break-even bluff probability is (55 − 40) / (70 − 40) = **50.0%**.

</details>

## 15 cards in the pile

Win chances after a correct call **90%**, after a wrong call **5%**, and under your best non-call move **60%**.

<details>
<summary>Reveal the decision</summary>

**Continue.** Calling gives 0.60 × 90% + 0.40 × 5% = **56%**. Continuing gives **60%**.

The break-even bluff probability is (60 − 5) / (90 − 5) = **64.7%**.

</details>

## What changed?

The forecast stayed fixed. The cost of being wrong and the value of continuing changed. Pile size alone cannot set the threshold. If both outcomes scale symmetrically around the alternative, it stays at 50%. In the real game those continuation values must be estimated from legal information. A final play triggers an automatic challenge, so this choice disappears.

The research report measures **the opponent's chance of challenging our play**. This example uses **our chance that their play is false**. Swapping those two forecasts changes the decision problem.

[Play Bluff](https://bluff-study.vercel.app/) · [Inspect the calculation](../experiments/decision_lab.py)
