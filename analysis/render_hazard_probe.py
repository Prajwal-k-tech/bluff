"""Render the preregistered M2 endpoints from the saved stream probe."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def render(data):
    lines = ["# When should a bot forget?", "",
             "Synthetic binary observations only. The model updates the probability of "
             "four possible change rates after each observation, including no change. "
             "The comparator discounts previous counts by 5% per observation.", "",
             "Each schedule uses 64 paired seeds, with a randomized onset and "
             "80 scored observations per seed. Lower Brier is better. Brackets give "
             "95% percentile bootstrap intervals over paired seeds.", "",
             "| Schedule | Hazard average | Decay | Paired difference [95% CI] |",
             "|---|---:|---:|---:|"]
    for name in ("stable", "abrupt", "gradual"):
        row = data[name]
        d, lo, hi = row["paired_average_minus_decay"]
        lines.append(f"| {name} | {row['average']['brier'][0]:.5f} | "
                     f"{row['decay']['brier'][0]:.5f} | {d:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
    lines += ["", "**All three upper bounds below zero?** " + ("Yes" if data["advance"] else "No"),
              "", "## How quickly did the forecast reverse?", "",
              "Mean observations before crossing 50% in the new direction, capped at 80. "
              "The remaining columns show mean Brier scores. Comparisons with the other "
              "controls are descriptive.", "",
              "| Memory | Abrupt delay [95% CI] | Stable | Abrupt | Gradual |",
              "|---|---:|---:|---:|---:|"]
    for key in ("average", "decay", "fixed", "retain", "fresh"):
        point, lo, hi = data["abrupt"][key]["delay"]
        cells = " | ".join(f"{data[s][key]['brier'][0]:.5f}" for s in ("stable","abrupt","gradual"))
        lines.append(f"| {key} | {point:.2f} [{lo:.2f}, {hi:.2f}] | {cells} |")
    lines += ["", "Fixed uses a constant change hazard. Retain preserves all evidence. "
              "Fresh resets every 20 observations. The schedule changes once at most, "
              "between probabilities 0.15 and 0.85. The same seeds recur across schedules. "
              "Actual card play involves selective reveals, correlated opportunities and "
              "strategic responses. This probe estimates no gameplay win effect.", "",
              "[Source](../analysis/bluff_hazard_probe.py) · [Intervals and diagnostics](m2_hazard_probe.json)",
              "", "From the repository root with Python 3.12", "",
              "```sh", "python -m analysis.bluff_hazard_probe | diff - results/m2_hazard_probe.json",
              "python -m analysis.render_hazard_probe | diff - results/m2_hazard_probe.md", "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(json.loads((ROOT / "m2_hazard_probe.json").read_text())), end="")
