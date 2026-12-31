import pytest

from app.calculator import calculate


def test_difference():
    assert calculate("round(100 - 98.18, 2)") == 1.82


@pytest.mark.parametrize("bad", ["__import__('os')", "a + 1", "(1).real", "9 ** 999", "True + 1"])
def test_rejects_unsafe(bad):
    with pytest.raises(ValueError):
        calculate(bad)


def test_no_float_noise():
    assert calculate("100 - 98.18") == 1.82
