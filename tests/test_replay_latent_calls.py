import pytest
from analysis.replay_latent_calls import CallModel


def test_opposing_tendencies_are_learnable():
    model = CallModel(0)
    for _ in range(10):
        model.update(1,True)
        model.update(0,False)
    assert model.predict(1)>.9
    assert model.predict(0)<.1
    assert model.predict(.5)==pytest.approx(.5)
    assert sum(model.weights)==pytest.approx(1)


def test_uncertain_proof_marginalizes_and_hazard_resets():
    model = CallModel(1)
    model.update(.3,True)
    assert model.predict(.9)==pytest.approx(.5)
    with pytest.raises(ValueError):
        model.update(1,None)
    with pytest.raises(ValueError):
        model.predict(-1)
