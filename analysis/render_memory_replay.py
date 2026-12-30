"""Render D1 from a synthetic projection and independently verify the scores."""
import json
from math import isclose
from pathlib import Path


def render(data):
    lines = ["# Would you call if you remembered your opponent?", "",
             "The same hand, public history and random state. One Pranjol has the previous "
             "three games in memory. The other starts fresh and still learns during the current game. "
             "Only the retained policy acts. Both score the **same** alternative at the same decision.", ""]
    for row in reversed(data["rows"]):
        e = row.get("example")
        if not e:
            continue
        a,b = e["reset"],e["retained"]
        play = a["same_play"]
        if a["can_hold"] != b["can_hold"] or a["action"] == b["action"]:
            raise ValueError("not a matched disagreement")
        kind = "truthful play" if play["truthful"] else "bluff"
        lines += [f"## Against {row['family'][5:-3]} · seed {row['seed']}", "",
                  f"The opponent just claimed {e['pending']} cards. The pile holds {e['pile']}. "
                  f"Would you challenge or make a {play['quantity']}-card {kind}?", "",
                  "| Memory | Chance their claim is false | Risk they challenge your play |",
                  "|---|---:|---:|"]
        for name,arm in (("Reset",a),("Retained",b)):
            t = arm["same_play"]
            if (t["quantity"],t["truthful"]) != (play["quantity"],play["truthful"]):
                raise ValueError("different alternatives")
            call = (2*arm["bluff"]-1)*e["pile"]
            value = t["quantity"] + (1 if t["truthful"] else -1)*t["call_risk"]*(e["pile"]+t["quantity"])
            if not (isclose(call,arm["challenge_score"]) and isclose(value,t["score"])
                    and isclose(max(call,value),arm["score"])
                    and arm["action"] == ("call_bluff" if call>value else "play")):
                raise ValueError("score or action drift")
            lines.append(f"| {name} | {arm['bluff']:.2%} | {t['call_risk']:.2%} |")
        lines += ["", "<details>", "<summary>Reveal both decisions</summary>", "",
                  "| Memory | Challenge score | Play score | Choice |","|---|---:|---:|---|"]
        for name,arm in (("Reset",a),("Retained",b)):
            action = "Challenge" if arm["action"]=="call_bluff" else "Play"
            lines.append(f"| {name} | {arm['challenge_score']:+.3f} | {arm['same_play']['score']:+.3f} | **{action}** |")
        if b["bluff"]<a["bluff"] and b["action"]=="call_bluff":
            lines += ["", "Memory made the opponent's claim look slightly more credible. "
                      "But the opponent also looked far more likely to call our bluff. "
                      "That made challenging the less costly move under this scoring rule."]
        else:
            lines += ["", "The challenge score fell enough for the truthful play to overtake it. "
                      "The Honest opponent never bluffs. The high estimates here expose an error "
                      "in how the heuristic interprets a rare hand after seeing a self-selected claim."]
        lines += ["","</details>",""]
    lines += ["## How the scores work", "",
              "A challenge scores (twice the estimated bluff probability minus one) × pile size. "
              "A play scores cards shed plus the risk-weighted new pile for a truthful play, "
              "or minus that amount for a bluff. Passing scores −1 when legal. These are "
              "short-term card scores. They do not estimate the probability of winning.", "",
              "## Selection and limits", "",
              "First challenge disagreement in game four for each synthetic family. "
              "The family name is a reporting label. Policy inputs exclude that label. "
              "The current public history includes all challenge reveals and excludes private draws by the opponent.", "",
              "| Opponent | Eligible decisions | Challenge flips |","|---|---:|---:|"]
    for row in data["rows"]:
        cells = "Prefix capped | —" if "incomplete_prefix" in row else f"{row['comparisons']} | {row['flips']}"
        lines.append(f"| {row['family'][5:-3]} | {cells} |")
    lines += ["", "These selected examples cannot establish a win benefit. "
              "The public replay verifies the arithmetic from [recorded inputs](memory_replay.json). "
              "The original game simulation uses the research checkout.", "",
              "```sh","python -m analysis.render_memory_replay | diff - results/memory_replay.md","```",""]
    return "\n".join(lines)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1]/"results/memory_replay.json"
    print(render(json.loads(path.read_text())),end="")
