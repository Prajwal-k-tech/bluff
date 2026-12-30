"""Exact hypothetical decision examples. No fitted parameters, RNG or game outcomes."""
from fractions import Fraction as F
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parents[1] / "results" / "decision_lab.md"


def evaluate(p, caught, truthful, alternative):
    """Continuation win probabilities, all from the challenger's perspective."""
    if not all(0 <= x <= 1 for x in (p, caught, truthful, alternative)):
        raise ValueError("probabilities must be in [0, 1]")
    if caught <= truthful:
        raise ValueError("examples require challenge to benefit from a bluff")
    return p * caught + (1-p) * truthful, (alternative-truthful)/(caught-truthful)


def render():
    lines = ["# Would you call?", "",
             "Your opponent plays one face-down card. You estimate a 60% chance of a bluff. "
             "The opponent still holds cards, so the challenge is voluntary. "
             "If you call correctly, they take the pile. If you miss, you take it. "
             "Only the last packet decides the challenge.", "",
             "**Pick a pile, then choose before opening the answer.** These are invented "
             "continuation win probabilities for teaching. They are independent of the "
             "hosted game and the [measured synthetic results](forecast_and_decision.md).", ""]
    for pile, success, miss, other in [(2, 70, 40, 55), (15, 90, 5, 60)]:
        value, threshold = evaluate(F(3,5), F(success,100), F(miss,100), F(other,100))
        action = "Call" if value > F(other,100) else "Continue"
        lines += [f"## {pile} cards in the pile", "",
                  f"Win chances after a correct call **{success}%**, after a wrong call **{miss}%**, "
                  f"and under your best non-call move **{other}%**.", "",
                  "<details>", "<summary>Reveal the decision</summary>", "",
                  f"**{action}.** Calling gives 0.60 × {success}% + 0.40 × {miss}% = "
                  f"**{float(value):.0%}**. Continuing gives **{other}%**.", "",
                  f"The break-even bluff probability is ({other} − {miss}) / ({success} − {miss}) "
                  f"= **{float(threshold):.1%}**.", "", "</details>", ""]
    lines += ["## What changed?", "",
              "The forecast stayed fixed. The cost of being wrong and the value of "
              "continuing changed. Pile size alone cannot set the threshold. "
              "If both outcomes scale symmetrically around the alternative, it stays at 50%. "
              "In the real game those continuation values must be estimated from legal information. "
              "A final play triggers an automatic challenge, so this choice disappears.", "",
              "The research report measures **the opponent's chance of challenging our play**. "
              "This example uses **our chance that their play is false**. Swapping those two "
              "forecasts changes the decision problem.", "",
              "[Play Bluff](https://bluff-study.vercel.app/) · [Inspect the calculation](../experiments/decision_lab.py)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    if "--check" in sys.argv:
        if OUT.read_text() != render():
            raise SystemExit("Regenerate with python -m experiments.decision_lab")
    else:
        OUT.write_text(render())
