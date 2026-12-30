"""Standalone M18 synthetic response replay, Python 3.12, standard library.

Each observation is (opening size, visible matching count, reply size,
challenge). Reply size zero denotes pass or challenge, never a non-call
label. No opponent identity enters the learner. Scores cover deals 25–48.
"""
import json
from math import comb
from pathlib import Path
from random import Random
from statistics import mean

def hg(n, successes, k):
    return comb(successes,k)*comb(n-successes,14-k)/comb(n,14)


def forecast(q,k,weight):
    if not 1<=q<=4 or not 0<=k<=4 or not 0<=weight<=1:
        raise ValueError("invalid observation")
    a = hg(38,4-q,k)
    b = hg(52,4,k)
    evidence = (1-weight)*a + weight*b
    if not evidence:
        raise ValueError("impossible observation")
    truth_b = comb(4-k,q)/comb(38,q)
    return weight*b*(1-truth_b)/evidence


class Overlap:
    grid = tuple(i/20 for i in range(21))

    def __init__(self):
        self.mass = [1/21]*21

    def observe(self,q,k):
        # Integrate numerator and denominator before observing this k.
        weight = sum(x*w for x,w in zip(self.grid,self.mass))
        p = forecast(q,k,weight)
        a,b = hg(38,4-q,k),hg(52,4,k)
        updated = [w*((1-x)*a+x*b) for x,w in zip(self.grid,self.mass)]
        total = sum(updated)
        self.mass = [w/total for w in updated]
        return p


def proof_probability(q,k,m,weight):
    """Chance opponent's original hand proves our m-card reply impossible.

    A holds exactly q. B picks a random rank independently of its hand.
    Conditioning on the announcement and our k copies updates style weights.
    This estimates physical ability to prove, not willingness to challenge.
    """
    if not (1<=q<=4 and 1<=m<=4 and 0<=k<=4 and 0<=weight<=1):
        raise ValueError("invalid opening")
    a,b = (1-weight)*hg(38,4-q,k),weight*hg(52,4,k)
    if not a+b:
        raise ValueError("impossible observation")
    tail = sum(comb(4-k,n)*comb(34+k,14-n) for n in range(5-m,5-k))/comb(38,14)
    return (a*int(q+m>4)+b*tail)/(a+b)


class CallModel:
    """Infer call tendencies when proof is absent/present, marginalizing
    the latent indicator. Values are predictive parameters, not identified
    causal effects. Fixed 5% reset hazard between observed opportunities.
    """
    grid = tuple((i/10,j/10) for i in range(11) for j in range(11))

    def __init__(self,hazard=.05):
        self.hazard = hazard
        self.weights = [1/len(self.grid)]*len(self.grid)

    def predict(self,proof):
        if not 0<=proof<=1:
            raise ValueError("invalid probability")
        return sum(w*(a*(1-proof)+b*proof) for w,(a,b) in zip(self.weights,self.grid))

    def update(self,proof,called):
        if type(called) is not bool or not 0<=proof<=1:
            raise ValueError("invalid observation")
        probs = [a*(1-proof)+b*proof for a,b in self.grid]
        masses = [w*(p if called else 1-p) for w,p in zip(self.weights,probs)]
        z = sum(masses)
        self.weights = [(1-self.hazard)*m/z+self.hazard/len(masses) for m in masses]


class MatchedPool(CallModel):
    """Identical marginal prior and reset, one call rate shared across proof states."""
    grid = tuple((i/10,i/10) for i in range(11))


def score(rows):
    if [r["index"] for r in rows]!=list(range(32)):
        raise ValueError("incomplete panel")
    rng = Random(946991)
    out = {}
    for cond,group in (("stable",rows[:16]),("switch",rows[16:])):
        for control in ("pooled","floor","matched","static"):
            delta = [r["brier"]["latent"]-r["brier"][control] for r in group]
            draws = sorted(sum(rng.choices(delta,k=16))/16 for _ in range(4000))
            out[cond+"_"+control] = [mean(delta),draws[99],draws[3899]]
    out["advance"] = all(v[2]<0 for k,v in out.items() if not k.endswith("static"))
    return out


def replay(index, events):
    if len(events)!=48:
        raise ValueError("incomplete history")
    models = dict(latent=CallModel(),static=CallModel(0),matched=MatchedPool())
    opening = Overlap()
    calls = observed = 0
    rows = []
    for j,(q,k,n,y) in enumerate(events):
        weight = sum(x*w for x,w in zip(opening.grid,opening.mass))
        opening.observe(q,k)
        if n==0:
            if y is not None:
                raise ValueError("spurious response label")
            continue
        proof = proof_probability(q,k,n,weight)
        rates = {key:m.predict(proof) for key,m in models.items()}
        pooled = (1+calls)/(2+observed)
        rates.update(pooled=pooled,floor=max(proof,pooled))
        if j>=24:
            rows.append({name:(p-int(y))**2 for name,p in rates.items()})
        for m in models.values():
            m.update(proof,y)
        observed += 1
        calls += int(y)
    return dict(index=index,observed=observed,scored=len(rows),
                brier={k:mean(r[k] for r in rows) for k in rows[0]})


def render(histories):
    rows = [replay(i,h) for i,h in enumerate(histories)]
    summary = score(rows)
    lines = ["# Can they prove it? Will they call?", "",
             "A player who can prove a lie may still choose to play on. This model learns "
             "two challenge rates and combines them using the probability that the opener "
             "can prove the reply false. It never receives the opener’s hidden cards.", "",
             "## How it learns", "",
             "For each possible pair of challenge rates, the forecast is "
             "**P(proof) × rate with proof + P(no proof) × rate without proof**. "
             "A challenge increases the weight of hypotheses predicting a call. A play or "
             "pass increases the weight of hypotheses predicting no call. After each observed "
             "response, 5% of the mass returns to the uniform prior. The two rates are model "
             "parameters. The data do not identify a player's actual reasoning.", "",
             f"## {sum(r['scored'] for r in rows)} scored synthetic responses", "",
             "Each of 32 histories contains 48 fresh-deal openings. A fixed incumbent chooses "
             "its first reply. Only plays create challenge opportunities. The final 24 deals "
             "per history form the evaluation window. The opener and responder policies are "
             "crossed experimentally. Half of the histories switch responders at the midpoint.", "",
             "| Control | Stable Brier difference | Switched Brier difference |",
             "|---|---:|---:|"]
    for key,label in (("matched","One rate, same forgetting"),("pooled","Pooled call frequency"),
                      ("floor","Proof probability as a floor"),("static","Two rates, no forgetting")):
        cells=[]
        for prefix in ("stable","switch"):
            point,lo,hi=summary[prefix+"_"+key]
            cells.append(f"{point:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append("| "+label+" | "+" | ".join(cells)+" |")
    lines += ["", "Negative differences favor the learner. Brackets are 95% percentile intervals "
              "resampling whole synthetic histories. The panel has one history per policy "
              "combination per condition. The static comparison is secondary. Forgetting hurt "
              "on stable histories and its advantage after switches remains uncertain.", "",
              "This experiment measures prediction on selected replies. It does not measure "
              "whether choosing a different reply wins more often.", "",
              "## Replay every forecast", "",
              "From the repository root with Python 3.12, no dependencies or checkpoint needed.",
              "", "```sh","python -m analysis.replay_latent_calls | diff - results/latent_calls.md","```","",
              "[Model and bootstrap](../analysis/replay_latent_calls.py) · [Synthetic histories](m18_events.json) · [Proof audit](proof_response.md)",""]
    return "\n".join(lines)


if __name__=="__main__":
    root = Path(__file__).resolve().parents[1]/"results"
    print(render(json.loads((root/"m18_events.json").read_text())),end="")
