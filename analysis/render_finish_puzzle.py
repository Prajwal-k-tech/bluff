"""Render the M10 synthetic teaching position and aggregate coverage."""
import json
from pathlib import Path


def render(data):
    rows = data["rows"]
    if [(r["seed"],r["seat"]) for r in rows] != [
            (s,i) for s in range(830000,830024) for i in (0,1)]:
        raise ValueError("incomplete deal panel")
    eligible = sum(r["eligible"] for r in rows)
    changed = sum(r["changed"] for r in rows)
    if (eligible,changed) != (data["eligible"],data["changed"]):
        raise ValueError("coverage drift")
    return f"""# Can you force a win without seeing the draw pile?

You lead. Your hand is **2♥ 2♦ 2♣ 2♠ 3♥ 3♣**. Your opponent has four cards.
A round stays on one rank. A challenge checks the latest packet, and the
loser takes the whole pile. The last play is always challenged automatically.

**Which opening guarantees a win against every legal reply?**

<details>
<summary>A · Lead the two threes</summary>

The opponent could hold another three and reply truthfully. If you challenge,
you collect the pile. You have no guaranteed immediate route back to the lead.

</details>

<details>
<summary>B · Lead all four twos</summary>

**You can force the win.** You hold every two. The opponent cannot reply truthfully.

| Their move | What happens next |
|---|---|
| Challenge | Your twos are genuine. They take the pile and you lead. |
| Pass | They draw. You lead again. |
| Play one to three cards | Challenge. Their packet must be false. They take the pile and you lead. |
| Play all four | The automatic challenge catches them. You lead. |

Now play both threes. They survive the automatic challenge. You win.

</details>

<details>
<summary>C · Claim four twos using three twos and a three</summary>

A challenge catches the false packet. The whole pile comes back to you.

</details>

## What if you have fewer than four copies?

A public reveal can prove the same fact. Imagine you hold **2♥ 3♥ 3♣**.
Your opponent just picked up three fives and a four after their final bluff.
Those are all four cards in their hand. You can lead either rank and challenge
any reply. If even one card is unknown, that argument alone no longer works.

## Did this make the bot stronger?

In {len(rows)} synthetic games against Math, the proof applied in {eligible} games.
The incumbent needed a different move in {changed}. This is a check of existing
behavior. It provides no evidence of more wins. The panel alternated seats
on {len(rows)//2} deals and capped games at 384 decisions. {sum(r["termination"]=="truncated" for r in rows)} reached the cap.

[Coverage records](m10_finish.json) · [Try the probability puzzle](decision_lab.md) · [Play Bluff](https://bluff-study.vercel.app/)
"""


if __name__=="__main__":
    path = Path(__file__).resolve().parents[1]/"results/m10_finish.json"
    print(render(json.loads(path.read_text())),end="")
