"""Recompute M11 inference and M12 paired outcomes from synthetic summaries."""
import json
from pathlib import Path
from random import Random
from statistics import mean
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]/"results"


def render():
    forecast = json.loads((ROOT/"m11_overlap.json").read_text())
    play = json.loads((ROOT/"m12_acting.json").read_text())
    rows = forecast["rows"]
    if [r["seed"] for r in rows] != [852000+100*i for i in range(16)]:
        raise ValueError("forecast panel drift")
    groups = [rows[i::4] for i in range(4)]
    rng = Random(852991)
    draws = [[r for group in groups for r in rng.choices(group,k=4)] for _ in range(4000)]
    lines = ["# Learning from a bluff you never challenge", "",
             "A rank chosen after looking at a hand conveys information. A rare triple "
             "of a predetermined rank can be an ordinary opening when the player chooses "
             "their strongest group. The incumbent can overestimate deception here.", "",
             "## What the agent can observe", "",
             "Count copies of the announced rank in your own hand. If the opponent leads "
             "all q copies they hold, your count follows a hypergeometric distribution "
             "with 4−q matching cards among 38. If rank and packet are random, your count "
             "instead comes from 4 among 52. We update a grid of mixing weights by the "
             "likelihood of that count. No challenge or truth label is needed for the update.", "",
             "These are simplified hypotheses for the first play of a fresh deal. The model "
             "shares a weight across packet sizes. It cannot assume the same distribution "
             "after cards have changed hands.", "",
             "## Synthetic opening forecasts", "",
             "Sixteen streams of 32 initial deals. Score the last 16 per stream. "
             "Simulator truth is used only for scoring. Lower Brier is better.", "",
             "| Opponent | Fresh incumbent | Fixed mixture | Learned mixture |",
             "|---|---:|---:|---:|"]
    for g in groups:
        cells = [mean(r["warm"][k] for r in g) for k in ("legacy","fixed","learned")]
        lines.append("| "+g[0]["family"][5:-3]+" | "+" | ".join(f"{x:.4f}" for x in cells)+" |")
    lines.append("")
    for key,label in (("legacy","fresh incumbent"),("fixed","fixed mixture")):
        def delta(rs):
            return mean(r["warm"]["learned"]-r["warm"][key] for r in rs)
        vals = sorted(delta(s) for s in draws)
        lines.append(f"- Learned minus {label} **{delta(rows):+.4f}** (95% family-stratified bootstrap interval [{vals[99]:+.4f}, {vals[3899]:+.4f}]).")
    trials = play["rows"]
    if [r["seed"] for r in trials] != [866003+100*i for i in range(16)]:
        raise ValueError("acting panel drift")
    counts = Counter(r["base"]+r["learned"] for r in trials)
    if counts != play["summary"]["counts"]:
        raise ValueError("outcome drift")
    lines += ["", "## Did the changed decision help?", "",
              "Separate pilot with up to three completed prior games. Both arms inherit "
              "the same incumbent profile. Only the first defensive forecast can change. "
              "The agent always responds second on the evaluation deal.",
              "", f"Across {len(trials)} paired games, {sum(r['changed'] for r in trials)} opening choices changed. "
              f"The intervention gained {counts['LW']} win and lost {counts['WL']}. "
              f"Both won {counts['WW']} pairs and both lost {counts['LL']}. "
              "The pilot failed its advancement rule. The sample is too small to establish equivalence.", "",
              "These panels differ in prior exposure, comparator and endpoint. The forecast "
              "gain cannot be treated as a gameplay gain. Neither panel measures human strength.", "",
              "[Forecast inputs](m11_overlap.json) · [Acting inputs](m12_acting.json)", "",
              "Replay the aggregate analysis with Python 3.12. The research engine is needed to regenerate the games.", "",
              "```sh","python -m analysis.report_opening_overlap | diff - results/opening_overlap.md","```",""]
    return "\n".join(lines)


if __name__=="__main__":
    print(render(),end="")
