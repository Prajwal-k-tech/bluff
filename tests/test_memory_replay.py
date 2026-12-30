import json
from pathlib import Path
import pytest
from analysis.render_memory_replay import render


def test_replay_arithmetic_and_tamper():
    data = json.loads((Path(__file__).resolve().parents[1]/"results/memory_replay.json").read_text())
    assert "Reveal both decisions" in render(data)
    data["rows"][0]["example"]["reset"]["same_play"]["score"] += .1
    with pytest.raises(ValueError):
        render(data)
