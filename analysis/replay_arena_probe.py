"""Replay M3 aggregate scoring only. Input contains synthetic loss sums, no hands."""
import json
from pathlib import Path
from statistics import mean

from analysis.bluff_stream_probe import interval

ROOT = Path(__file__).resolve().parents[1] / "results"
NAMES = ("Honest → Math", "Math → Honest", "Random → Adaptive", "Adaptive → Random")


def render(data):
    seqs = data["sequences"]
    if len(seqs) != 12 or any(len(s) != 6 for s in seqs):
        raise ValueError("expected twelve six-game sequences")
    games = [g for s in seqs for g in s]
    lines = ["# Can adaptive memory predict a challenge in Bluff?", "",
             f"Synthetic development probe under `{data['ruleset']}`. "
             f"{len(games)} games, {sum(g['responses'] for g in games):,} voluntary responses. "
             f"{sum(g['termination']=='truncated' for g in games)} games reached the decision cap. "
             "Observed prefixes count. Automatic calls and unresolved packets do not.", "",
             "The acting bot stayed fixed. Shadow models predicted whether the opponent "
             "would challenge its packet before the response. They carried evidence across "
             "games in memory, grouped by packet size and pile size. Each sequence switched "
             "opponents after three games. Lower Brier is better.", "",
             "| Phase | Hazard average minus control | Difference [95% CI] |",
             "|---|---|---:|"]
    detail = []
    passed = True
    for phase, start in (("prefix", 0), ("switch", 3)):
        groups = [seq[start:start+3] for seq in seqs]
        for control in ("decay", "incumbent"):
            delta = [sum(g["sums"]["average"] for g in group)/sum(g["responses"] for g in group)
                     - sum(g["sums"][control] for g in group)/sum(g["responses"] for g in group)
                     for group in groups]
            point, lo, hi = interval(delta)
            if [point,lo,hi] != data[phase]["average_minus_"+control]:
                raise ValueError("paired inference drift")
            passed &= hi < 0
            lines.append(f"| {phase} | {control} | {point:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
            if phase == "switch" and control == "incumbent":
                for i,name in enumerate(NAMES):
                    detail.append(f"| {name} | {mean(delta[i::4]):+.5f} |")
    if passed != data["advance"]:
        raise ValueError("gate drift")
    lines += ["", "**Advance gate** " + ("passed" if passed else "failed") + ". All four upper "
              "limits must be negative. Each sequence has equal weight. Intervals resample "
              "whole sequences and reflect this small development panel only.", "",
              "## Exploratory breakdown after the switch", "",
              "Three sequences per direction. Descriptive only.", "",
              "| Opponent change | Mean difference vs incumbent |", "|---|---:|", *detail, "",
              "Direction and incoming opponent are confounded. There is no stable control "
              "in this panel. The incumbent also uses a different smoothing prior. "
              "The design measures forecast differences, with no estimate of win gains.", "",
              "Replay aggregate inference with Python 3.12. The public evidence branch "
              "does not include the research engine needed to regenerate the games.", "",
              "```sh", "python -m analysis.replay_arena_probe | diff - results/m3_arena_probe.md",
              "```", "", "[Sequence sums](m3_arena_probe.json)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(json.loads((ROOT / "m3_arena_probe.json").read_text())), end="")
