import pytest
from stateskol.descriptive import frequency_table, skewness, kurtosis, covariance, pearson_r

D = [2, 4, 4, 4, 5, 5, 7, 9]

def test_hand_worked_audit():
    t = frequency_table(D, bins=[2, 4, 6, 8, 10])
    assert t.counts == [1, 5, 1, 1]
    assert t.cumulative == [1, 6, 7, 8]
    assert skewness(D, bias=True) == pytest.approx(0.65625)
    assert skewness(D) == pytest.approx(0.818488, abs=1e-6)
    assert kurtosis(D, bias=True) == pytest.approx(-0.21875)
    assert kurtosis(D) == pytest.approx(0.940625, abs=1e-6)
    x, y = [1, 2, 3, 4, 5], [2, 4, 5, 4, 5]
    assert covariance(x, y) == pytest.approx(1.5)
    assert pearson_r(x, y) == pytest.approx(0.774597, abs=1e-6)