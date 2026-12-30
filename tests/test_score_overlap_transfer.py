import pytest
from analysis.score_overlap_transfer import score


def panel():
    return [dict(index=i,rows=[dict(attempts=t,age=t,base="?",learned="W",
                changed=True,base_brier=.5,learned_brier=.1)
                for t in (3,20) for _ in range(4)]) for i in range(12)]


def test_censoring_blocks_positive_claim():
    result = score(panel())
    assert result["20"]["lower"]==[0,0,0]
    assert result["20"]["upper"]==[1,1,1]
    assert not result["advance"]


def test_fully_observed_gain_requires_long_prefix():
    data = panel()
    for stream in data:
        for row in stream["rows"]:
            row["base"]="L"
    assert score(data)["advance"]
    data[-1]["rows"][-1]["age"]=15
    assert not score(data)["advance"]


def test_missing_stream_is_error():
    with pytest.raises(ValueError):
        score(panel()[:-1])
