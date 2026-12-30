from fractions import Fraction as F
import pytest
from experiments.decision_lab import evaluate


def test_same_forecast_opposite_decisions():
    for win, loss, alt, expected in [(70, 40, 55, 58), (90, 5, 60, 56)]:
        value, threshold = evaluate(F(3,5), F(win,100), F(loss,100), F(alt,100))
        assert value == F(expected,100)
        assert (value > F(alt,100)) == (threshold < F(3,5))
        assert evaluate(threshold, F(win,100), F(loss,100), F(alt,100))[0] == F(alt,100)


def test_symmetric_and_invalid():
    assert evaluate(.6, .75, .25, .5)[1] == .5
    with pytest.raises(ValueError):
        evaluate(1.1, .75, .25, .5)
    with pytest.raises(ValueError):
        evaluate(.6, .25, .25, .5)
