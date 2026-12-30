import json
import pytest
from analysis.bluff_stream_probe import Mixture, stream


def test_exact_two_events():
    model = Mixture(.25)
    model.observe(1)
    assert model.predict() == pytest.approx(.25*.5+.75*2/3)
    model.observe(0)
    # posterior reset odds .125 to .25, otherwise Beta(2,2)
    assert model.predict() == pytest.approx(.25*.5+.75*(1/3*1/3+2/3*.5))


def test_split_restore():
    original = Mixture()
    for y in [1,0,1,0]:
        original.observe(y)
    clone = Mixture(**json.loads(json.dumps(vars(original))))
    for y in [0,0,1,1]:
        assert clone.predict() == original.predict()
        original.observe(y)
        clone.observe(y)


def test_no_future_input():
    model = Mixture(0)
    assert model.predict() == .5
    model.observe(0)
    assert model.predict() == pytest.approx(1/3)
    with pytest.raises(ValueError):
        model.observe(.8)
