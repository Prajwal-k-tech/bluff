"""M1 synthetic opportunity smoke, fixed before execution. No games or promotion.

Hypothesis: a run-length mixture lowers mean post-switch Brier vs decay .95
without higher stable Brier. Advance only if both paired upper 95% limits
are below zero. Exploratory percentile bootstrap, 2000 draws per endpoint.
Seeds 73100..73131, 160 Bernoulli opportunities, p=.15 throughout or .85
from opportunity 81. Fresh resets every 20. Delay = observations until
prediction crosses .5, capped at 80. Stable false alarms count upward
crossings after warmup. Regret is expected excess Brier over the true rate.
"""
import json
import math
from random import Random
from statistics import mean


class Mixture:
    """Weighted Beta(1+yes, 1+no) components, reset before next observation."""
    def __init__(self, hazard=.025, decay=1., components=None):
        self.hazard, self.decay = hazard, decay
        self.components = [(1., 0., 0.)] if components is None else components

    def prior(self):
        if self.hazard:
            yield self.hazard, 0., 0.
        for w, a, b in self.components:
            yield (1-self.hazard)*w, a*self.decay, b*self.decay

    def predict(self):
        return sum(w*(1+a)/(2+a+b) for w,a,b in self.prior())

    def observe(self, y):
        if y not in (0, 1):
            raise ValueError("binary observations only")
        updated = [(w*(1+(a if y else b))/(2+a+b), a+y, b+1-y)
                   for w,a,b in self.prior()]
        # Prune only beyond the full smoke horizon.
        updated = sorted(updated, reverse=True)[:161]
        total = sum(row[0] for row in updated)
        self.components = [(w/total,a,b) for w,a,b in updated]


def stream(seed, switch):
    rng = Random(seed)
    models = dict(retain=Mixture(0), fresh=Mixture(0), decay=Mixture(0,.95),
                  mixture=Mixture())
    pred = {k: [] for k in models}
    truth = []
    rate = .85 if switch else .15
    for i in range(160):
        if i % 20 == 0:
            models['fresh'] = Mixture(0)
        for k, model in models.items():
            pred[k].append(model.predict())
        y = int(rng.random() < (rate if i >= 80 else .15))
        truth.append(y)
        for model in models.values():
            model.observe(y)
    output = {}
    for k, ps in pred.items():
        pairs = list(zip(ps[80:], truth[80:]))
        output[k] = dict(brier=mean((p-y)**2 for p,y in pairs),
                         log_loss=mean(-math.log(p if y else 1-p) for p,y in pairs),
                         regret=mean((p-rate)**2 for p,y in pairs))
        if switch:
            output[k]['delay'] = next((i for i,(p,_) in enumerate(pairs) if p>.5),80)
        else:
            output[k]['false_crossings'] = sum(ps[i-1] <= .5 < ps[i] for i in range(80,160))
    return output


def interval(xs):
    rng = Random(7729)
    draws = sorted(sum(rng.choices(xs,k=len(xs)))/len(xs) for _ in range(2000))
    return [mean(xs),draws[49],draws[1949]]


def run():
    result = {}
    for switch in (False, True):
        rows = [stream(seed,switch) for seed in range(73100,73132)]
        summary = {k:{m:interval([r[k][m] for r in rows]) for m in metrics}
                   for k,metrics in rows[0].items()}
        summary['paired_mixture_minus_decay_brier'] = interval(
            [r['mixture']['brier']-r['decay']['brier'] for r in rows])
        result['switch' if switch else 'stable'] = summary
    return result


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
