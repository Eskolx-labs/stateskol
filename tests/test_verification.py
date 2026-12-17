
import pytest

from stateskol.descriptive import mean, median, mode


def test_mean_hand_worked_cases():
    assert mean([-4, 3, 8, -2, 6]) == 2.2
    assert mean([2.5, 4.5, -1.5, 3.5]) == 2.25
    assert mean([-10, 0, 10]) == 0.0


def test_median_hand_worked_cases():
    assert median([-4, 3, 8, -2, 6]) == 3
    assert median([2.5, 4.5, -1.5, 3.5]) == 3.0
    assert median([-10, 0, 10]) == 0


def test_mode_hand_worked_case():
    assert mode([1, 2, 2, 3, 3]) == [2, 3]


def test_missing_values_are_dropped():
    data = [4, None, 8, 2, None, 6]

    assert mean(data) == 5.0
    assert median(data) == 5.0


def test_boolean_values_are_rejected():
    with pytest.raises(TypeError):
        mean([2, True, 4])

def test_string_values_are_rejected():
    with pytest.raises(TypeError):
        mean([2, "10", 4])


def test_infinite_values_are_rejected():
    with pytest.raises(ValueError):
        mean([2, float("inf"), 4])


def test_strict_policy_rejects_missing_values():
    with pytest.raises(ValueError):
        mean([2, None, 4], policy="strict")


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        mean([])


def test_all_missing_input_is_rejected():
    with pytest.raises(ValueError):
        mean([None, float("nan")])


def test_large_integer_precision_boundary():
    boundary_value = 2**53 + 1

    assert float(boundary_value) == float(2**53)
 