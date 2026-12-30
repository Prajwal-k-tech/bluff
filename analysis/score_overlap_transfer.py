"""M13 paired uncertainty. Keep all four holdouts of an identity together."""
from collections import Counter
from random import Random
from statistics import mean


def score(streams, phases=(3,20), field="attempts"):
    if [s["index"] for s in streams]!=list(range(12)):
        raise ValueError("incomplete stream panel")
    rng = Random(882991)
    samples = [[i for g in (range(0,12,2),range(1,12,2)) for i in rng.choices(g,k=6)]
               for _ in range(4000)]
    def interval(values):
        draws = sorted(sum(values[i] for i in sample)/12 for sample in samples)
        return [mean(values),draws[99],draws[3899]]
    report = {}
    for t in phases:
        groups = [[r for r in s["rows"] if r[field]==t] for s in streams]
        if any(len(g)!=4 for g in groups):
            raise ValueError("missing holdout")
        rows = sum(groups,[])
        def aggregate(metric):
            return interval([mean(metric(r) for r in g) for g in groups])
        report[str(t)] = dict(min_age=min(r["age"] for r in rows),
            changed=sum(r["changed"] for r in rows),
            pairs=Counter(r["base"]+r["learned"] for r in rows),
            brier=aggregate(lambda r:r["learned_brier"]-r["base_brier"]),
            lower=aggregate(lambda r:int(r["learned"]=="W")-int(r["base"]!="L") if r["changed"] else 0),
            upper=aggregate(lambda r:int(r["learned"]!="L")-int(r["base"]=="W") if r["changed"] else 0))
    late = report[str(phases[-1])]
    report["advance"] = late["min_age"]>=16 and late["brier"][2]<0 and late["lower"][1]>0
    return report
