import pytest
from analysis.bluff_hazard_probe import HazardAverage, stream


def test_exact_weights_after_two_successes():
    model = HazardAverage()
    model.observe(1)
    assert model.weights == [.25]*4
    likelihoods = [(1-h)*2/3 + h/2 for h in (0, .005, .025, .1)]
    assert model.predict() == pytest.approx(sum(likelihoods)/4)
    model.observe(1)
    assert model.weights == pytest.approx([p/sum(likelihoods) for p in likelihoods])


def test_mirror_symmetry_and_normalization():
    left, right = HazardAverage(), HazardAverage()
    for y in [1,1,1,0,0,0,1]:
        left.observe(y)
        right.observe(1-y)
        assert sum(left.weights) == pytest.approx(1)
        assert left.predict() == pytest.approx(1-right.predict())


def test_no_switch_oracle():
    for seed in (701, 702):
        row = stream(seed, "abrupt")
        assert set(row) == {"average", "decay", "fixed", "retain", "fresh"}
        assert all(0 <= arm["delay"] <= 80 for arm in row.values())
