"""Regenerate paired M13 and M14 evidence, keeping prior attempts distinct from age."""
from pathlib import Path
import json
from random import Random
from statistics import mean
from analysis.score_overlap_transfer import score


def fmt(xs):
    return f"{xs[0]:+.4f} [{xs[1]:+.4f}, {xs[2]:+.4f}]"


def render(root):
    lines = ["# Does a better opening forecast transfer to mixed players?", "",
             "Twelve synthetic histories per experiment. Six opponents choose a random "
             "opening with probability 25%, six with probability 75%. Otherwise they open "
             "truthfully with their largest group. All play Math afterward. The opponent always leads.",
             "", "The incumbent and the overlap model inherit the same completed games. "
             "Only the first defensive forecast changes. Each history receives four common "
             "evaluation deals at both checkpoints. The later checkpoint reuses those deals, "
             "so the two rows are dependent.", ""]
    for name,field,phases in (("m13_mixed","attempts",(3,20)),("m14_matched","age",(3,16))):
        data=json.loads((root/(name+".json")).read_text())
        lines += [f"## [{name.replace('_',' ').upper()}]({name}.json)", ""]
        if not data.get("complete",True):
            lines += ["Incomplete panel. No aggregate inference.", ""]
            continue
        summary=score(data["streams"],phases,field)
        if summary!=data["summary"]:
            raise ValueError("inference drift")
        lines += ["| Checkpoint | Completed games | Brier difference [95% CI] | Changed moves | Net win bounds |",
                  "|---|---:|---:|---:|---:|"]
        for t in phases:
            s=summary[str(t)]
            rows=[r for g in data["streams"] for r in g["rows"] if r[field]==t]
            ages=[r["age"] for r in rows]
            lines.append(f"| {t} {field} | {min(ages)}–{max(ages)} | {fmt(s['brier'])} | "
                         f"{s['changed']}/{len(rows)} | {s['lower'][0]:+.2%} to {s['upper'][0]:+.2%} |")
        lines += ["", "**Advance rule " + ("passed" if summary["advance"] else "failed") + ".**",
                  "", "Late checkpoint lower-bound win difference [95% CI] " + fmt(s["lower"]) + ".", ""]
        if field=="age":
            diffs=[]
            for g in data["streams"]:
                early,late=g["rows"][:4],g["rows"][4:]
                if [r["seed"] for r in early]!=[r["seed"] for r in late]:
                    raise ValueError("deal mismatch")
                diffs.append(mean(r["learned_brier"]-r["base_brier"] for r in late)-
                             mean(r["learned_brier"]-r["base_brier"] for r in early))
            rng=Random(882991)
            draws=sorted(mean(diffs[i] for group in (range(0,12,2),range(1,12,2))
                              for i in rng.choices(group,k=6)) for _ in range(4000))
            lines += ["Exploratory paired change in relative Brier from three to sixteen completed "
                      "games [95% CI] "+fmt([mean(diffs),draws[99],draws[3899]])+".", ""]
    lines += ["Negative Brier differences favor the overlap model. Positive win differences "
              "favor it. The stratified bootstrap resamples histories within each mixture. "
              "Changed decisions with unresolved games get worst and best possible outcomes. "
              "Identical first moves have identical remaining policies and randomness. "
              "Their paired effect is zero even if the game hits the 192-decision cap.", "",
              "Only completed prior games enter memory. This can favor behavioral patterns "
              "that terminate quickly. The matched-age experiment allows at most 32 attempts. "
              "These are development tests, with no human performance inference.", "",
              "Replay from stored synthetic summaries", "",
              "```sh","python -m analysis.report_mixed_memory | diff - results/mixed_memory.md","```",""]
    return "\n".join(lines)


if __name__=="__main__":
    print(render(Path(__file__).resolve().parents[1]/"results"),end="")
