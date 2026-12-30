"""Descriptive conditional call rates with deal-clustered uncertainty."""
import json
from pathlib import Path
from random import Random


def report(data):
    lines = ["# Would you call a bluff you could prove?", "",
             "An opponent opens the round. We impose a false reply of each legal size "
             "on separate copies of that position. The opponent sees the packet size "
             "and the claimed rank. Only the evaluator sees the hidden cards.", "",
             "If the opener started with three nines, a reply claiming two more nines "
             "must be false. The opener can count the cards they just played, too.", "",
             "| Synthetic opener | Called with proof | Called without proof |",
             "|---|---:|---:|"]
    for family in ("Honest","Math","Adaptive","Random"):
        groups = [s for s in data if s["family"]=="Round"+family+"Bot"]
        if [s["seed"] for s in groups]!=list(range(935000,935064)):
            raise ValueError("deal mismatch")
        cells = []
        for proof in (True,False):
            counts = []
            for g in groups:
                if [r["q"] for r in g["rows"]]!=[1,2,3,4]:
                    raise ValueError("quantity mismatch")
                rows = [r for r in g["rows"] if r["proof"]==proof]
                counts.append((sum(r["action"]=="call_bluff" for r in rows),len(rows)))
            def rate(group):
                return sum(x for x,_ in group)/sum(n for _,n in group)
            rng = Random(935991)
            draws = sorted(rate(rng.choices(counts,k=len(counts))) for _ in range(2000))
            cells.append(f"{sum(x for x,_ in counts)}/{sum(n for _,n in counts)} "
                         f"({rate(counts):.1%}, [{draws[49]:.1%}, {draws[1949]:.1%}])")
        lines.append("| "+family+" | "+" | ".join(cells)+" |")
    lines += ["", "The three strategic policies challenged every provable reply in this panel. "
              "Random sometimes passed or played instead. Math and Adaptive also challenged "
              "without proof. Treating the probability of proof as the probability of a call "
              "can therefore err in either direction.", "",
              "## Limits", "",
              "These are artificial first-round replies on 64 fresh deals. Each opponent "
              "opens according to its own policy. The four branches share a deal and "
              "post-opening random state. Brackets are 95% percentile intervals resampling "
              "whole deals. All-success or all-failure samples have degenerate empirical "
              "intervals and cannot establish universal behavior. No human or win-rate claim.", "",
              "[Synthetic responses](m16_proof.json) · [Memory experiment](mixed_memory.md)", "",
              "```sh","python -m analysis.report_proof_response | diff - results/proof_response.md","```",""]
    return "\n".join(lines)


if __name__=="__main__":
    print(report(json.loads((Path(__file__).resolve().parents[1]/"results/m16_proof.json").read_text())),end="")
