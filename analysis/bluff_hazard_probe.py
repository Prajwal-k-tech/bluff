"""M2 controlled stream probe. Lower paired Brier than decay required on all
three schedules (upper 95% percentile limit < 0). 64 seed clusters per
schedule, shared draws across arms, one fixed CPU run. No gameplay.
"""
import json
from math import log
from random import Random

from analysis.bluff_stream_probe import Mixture, interval


class HazardAverage:
    """Bayesian model averaging over stationary and changing environments."""

    def __init__(self):
        self.models = [Mixture(h) for h in (0, .005, .025, .1)]
        self.weights = [.25] * len(self.models)

    def predict(self):
        return sum(w * model.predict() for w, model in zip(self.weights, self.models))

    def observe(self, y):
        likelihoods = [m.predict() for m in self.models]
        masses = [w * (p if y else 1-p) for w, p in zip(self.weights, likelihoods)]
        for model in self.models:
            model.observe(y)
        self.weights = [mass / sum(masses) for mass in masses]


def stream(seed, schedule):
    rng = Random(seed)
    onset = rng.randrange(60, 80)
    rising = seed % 2 == 0
    models = dict(retain=Mixture(0), fresh=Mixture(0), decay=Mixture(0, .95),
                  fixed=Mixture(), average=HazardAverage())
    predictions = {key: [] for key in models}
    labels = []
    for i in range(onset + 80):
        if i % 20 == 0:
            models["fresh"] = Mixture(0)
        progress = {"stable": 0, "abrupt": int(i >= onset),
                    "gradual": min(1, max(0, (i-onset+1)/40))}[schedule]
        for key, model in models.items():
            p = model.predict()
            predictions[key].append(p if rising else 1-p)
        # Orient both directions toward a higher target for delay scoring.
        label = int(rng.random() < .15 + .70 * progress)
        labels.append(label)
        for model in models.values():
            model.observe(label if rising else 1-label)
    out = {}
    for key, ps in predictions.items():
        pairs = list(zip(ps[onset:], labels[onset:], strict=True))
        stats = dict(brier=sum((p-y)**2 for p,y in pairs)/80,
                     log_loss=-sum(log(p if y else 1-p) for p,y in pairs)/80)
        if schedule == "stable":
            stats["false_crossings"] = sum(ps[i-1] <= .5 < ps[i]
                                           for i in range(onset, len(ps)))
        if schedule == "abrupt":
            stats["delay"] = next((j for j,(p,_) in enumerate(pairs) if p > .5), 80)
        out[key] = stats
    return out


def run():
    report = {}
    for schedule in ("stable", "abrupt", "gradual"):
        rows = [stream(seed, schedule) for seed in range(74200, 74264)]
        summary = {key: {metric: interval([r[key][metric] for r in rows])
                         for metric in metrics} for key, metrics in rows[0].items()}
        summary["paired_average_minus_decay"] = interval(
            [r["average"]["brier"] - r["decay"]["brier"] for r in rows])
        report[schedule] = summary
    report["advance"] = all(row["paired_average_minus_decay"][2] < 0
                            for row in report.values())
    return report


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
