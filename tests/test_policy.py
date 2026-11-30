import numpy as np
import pytest

from worldblox.buildings import RoofSamples
from worldblox.policy import read_program, program_of
from worldblox.buildings import DEFAULT_POLICY


def test_rule_cannot_see_withheld_roof_heights():
    spec = program_of(DEFAULT_POLICY)
    spec["rules"] = [{"feature": "height_spread", "above": 1, "use": {"neighbors": 9}}]
    policy = read_program(spec)

    class Building:
        samples = RoofSamples(
            np.zeros((3, 2)), np.zeros(3), np.array([10.0, 10.0, 30.0]), np.zeros(3)
        )

    assert policy.resolve(Building(), np.array([True, True, False])).neighbors == 4
    assert policy.resolve(Building(), None).neighbors == 9


def test_policy_rejects_unsupported_signal():
    spec = program_of(DEFAULT_POLICY)
    spec["rules"] = [{"feature": "landmark", "above": 0, "use": {"neighbors": 5}}]
    with pytest.raises(ValueError):
        read_program(spec)
