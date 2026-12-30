"""M4 equal-source stratified paired bootstrap. All siblings stay together."""
import json
from pathlib import Path
from random import Random
from statistics import mean


def score(data):
    forks = data["forks"]
    if sorted((f["source"], f["seed"]) for f in forks) != [
            (i,764000+100*i+10*j) for i in range(4) for j in range(4)]:
        raise ValueError("missing or repeated prefix")
    if any(len(f["branches"]) != 4 or any(b["n"] <= 0 for b in f["branches"]) for f in forks):
        raise ValueError("incomplete fork")
    out = {}
    for control in ("fixed", "decay", "incumbent"):
        cells = [[] for _ in range(4)]
        for f in forks:
            i = f["source"]
            delta = [r["average"]-r[control] for r in f["branches"]]
            stable = delta.pop(i)
            changed = mean(delta)
            cells[i].append((stable, changed, changed-stable))
        rng = Random(764991)
        draws = [[row for group in cells for row in rng.choices(group,k=4)] for _ in range(4000)]
        for j, key in enumerate(("stable","changed","interaction")):
            samples = sorted(sum(r[j] for r in sample)/16 for sample in draws)
            out[control+"_"+key] = [mean(r[j] for g in cells for r in g), samples[99], samples[3899]]
    out["advance"] = all(out[c+"_"+k][2] < 0 for c in ("fixed","decay")
                         for k in ("stable","changed"))
    return out


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1]/"results/m4_forks.json"
    print(json.dumps(score(json.loads(path.read_text())), indent=2, sort_keys=True))
