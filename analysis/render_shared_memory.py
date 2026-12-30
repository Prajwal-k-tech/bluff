"""Generate M5 tables from paired synthetic block scores."""
import json
from pathlib import Path
from statistics import mean
from analysis.score_shared_memory import score


def render(data):
    scores = score(data)
    forks = data["forks"]
    labels = [n.removeprefix("Round").removesuffix("Bot") for n in data["families"]]
    blocks = [b for f in forks for b in [f["prefix"], *f["branches"]]]
    lines = ["# Can a tell in one situation change predictions in another?", "",
             "Suppose someone who used to challenge almost every packet suddenly stops. "
             "Should that affect the forecast for a different packet size? "
             "This model keeps several possible histories, one for each game where "
             "behavior might have changed. Every voluntary response updates their weights. "
             "Within each history it uses the incumbent's existing global and contextual counts.", "",
             "At each game boundary the model assigns 10% prior probability to a new history. "
             "For a history predicting challenge probability p, a challenge multiplies "
             "its weight by p and a non-challenge by 1 − p. We normalize after each response. "
             "Setting the reset probability to zero reproduced the incumbent on every forecast.", "",
             f"**Synthetic development panel.** {len(forks)} independent prefixes, "
             f"{3*len(blocks)} games, {sum(b['n'] for b in blocks):,} voluntary responses "
             f"including prefixes. {sum(b['capped'] for b in blocks)} games hit the decision cap. "
             "Observed prefixes count. Automatic calls are excluded.", "",
             "## Brier difference against each control", "",
             "Negative values favor shared memory. Each row compares forecasts on identical "
             "play. Brackets show paired 95% bootstrap intervals, resampling prefixes "
             "within source family and keeping all sibling branches together.", "",
             "| Control | Same family | Changed family |", "|---|---:|---:|"]
    for key in ("incumbent","average","decay"):
        cells = []
        for phase in ("stable","changed"):
            point,lo,hi = scores[key+"_"+phase]
            cells.append(f"{point:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        lines.append("| "+key+" | "+" | ".join(cells)+" |")
    lines += ["", "**Advance gate " + ("passed" if scores["advance"] else "failed") +
              ".** Both upper limits against the incumbent must be below zero. "
              "Average and decay are secondary context-specific controls from the "
              "[previous comparison](m4_report.md).", "",
              "## Where did the difference come from?", "",
              "Rows show the original family. Columns show the family after the fork. "
              "Each cell averages four prefix-level differences against the incumbent. "
              "These small cells are descriptive only.", "",
              "| From / to | "+" | ".join(labels)+" |", "|---|---:|---:|---:|---:|"]
    for i,label in enumerate(labels):
        cells = []
        for j in range(4):
            rows = [f["branches"][j] for f in forks if f["source"] == i]
            cells.append(f"{mean(b['shared']-b['incumbent'] for b in rows):+.5f}")
        lines.append("| "+label+" | "+" | ".join(cells)+" |")
    lines += ["", "Each three-game prefix was cloned into four three-game continuations "
              "with matched deals and seats. All opponents restart, including same-family "
              "controls. Shared memory only observed, so no win effect was measured. "
              "These synthetic families do not establish human adaptation or persistence "
              "across server restarts.", "",
              "Replay the inference from [block aggregates](m5_forks.json) with Python 3.12. "
              "The public branch does not regenerate underlying games.", "",
              "```sh", "python -m analysis.score_shared_memory | diff - results/m5_scores.json",
              "python -m analysis.render_shared_memory | diff - results/m5_report.md", "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1]/"results/m5_forks.json"
    print(render(json.loads(path.read_text())), end="")
