"""Generate the M4 evidence report from synthetic block aggregates."""
import json
from pathlib import Path
from analysis.score_memory_forks import score


def render(data):
    scores = score(data)
    forks = data["forks"]
    blocks = [block for f in forks for block in [f["prefix"], *f["branches"]]]
    n = sum(b["n"] for b in blocks)
    capped = sum(b["capped"] for b in blocks)
    lines = ["# What does learning the change rate buy?", "",
             f"Across {len(forks)} synthetic histories, {len(blocks)*3} games supplied "
             f"{n:,} voluntary responses including prefixes. {capped} games hit the decision "
             "limit. Observations up to that limit count. Automatic challenges do not.", "",
             "After three games we copied the same bot, memory and random state into four "
             "branches. Each played the same three new deals against a freshly initialized "
             "Honest, Math, Random or Adaptive opponent. The same-family control also restarts "
             "the opponent. This tests persistence of a style, not a returning individual's memory.", "",
             "## Voluntary challenge prediction", "",
             "Negative differences favor hazard averaging. Each entry is a Brier difference "
             "with a paired 95% interval. Equal weight per history, then per changed destination. "
             "The bootstrap resamples histories within source families and keeps sibling branches together.", "",
             "| Comparator | Same family | Changed family | Changed minus same |",
             "|---|---:|---:|---:|"]
    for key in ("decay", "fixed", "incumbent"):
        cells = []
        for name in ("stable", "changed", "interaction"):
            point,lo,hi = scores[key+"_"+name]
            cells.append(f"{point:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        lines.append("| " + key + " | " + " | ".join(cells) + " |")
    lines += ["", "**Advance gate " + ("passed" if scores["advance"] else "failed") +
              ".** Required improvement in both family conditions against decay and fixed hazard.", "",
              "The fixed control uses the initial mean change rate of the Bayesian mixture. "
              "Both and the decay model start with Beta(1,1) in each packet-size and pile-size "
              "group. The incumbent also pools evidence across groups, so its comparison "
              "cannot isolate forgetting. A difference between schedules does not show "
              "that the model detected a switch at a particular time.", "",
              "This is a development panel with four histories per source family. The "
              "forecasters observed identical play without controlling decisions. No win "
              "effect was measured. The public replay starts from [synthetic aggregates](m4_forks.json).", "",
              "```sh", "python -m analysis.score_memory_forks | diff - results/m4_scores.json",
              "python -m analysis.render_memory_forks | diff - results/m4_report.md", "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1]/"results/m4_forks.json"
    print(render(json.loads(source.read_text())), end="")
