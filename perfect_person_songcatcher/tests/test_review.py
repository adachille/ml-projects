import pytest

from songcatcher.review import window_bounds


def test_window_bounds_rounds_and_clamps():
    assert window_bounds("ep009", 10.4, 99.2, 3000) == (10, 100)
    assert window_bounds("ep009", 3500, 3700, 3600) == (3500, 3600)


@pytest.mark.parametrize(
    "args", [("ep009", 0, 20 * 60), ("../x", 0, 10), ("ep009", 50, 50)]
)
def test_window_bounds_rejects_bad_windows(args):
    with pytest.raises(ValueError):
        window_bounds(*args, 3000)
