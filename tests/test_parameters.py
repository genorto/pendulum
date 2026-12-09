import pytest

from src.physics import Pendulum, simulate


@pytest.mark.parametrize(
    ("parameter", "name", "lower", "upper"),
    [
        ("rod_mass", "масса стержня", 0.05, 1.0),
        ("rod_length", "длина стержня", 0.20, 1.20),
        ("disk_mass", "масса диска", 0.05, 1.0),
        ("disk_radius", "радиус диска", 0.03, 0.20),
    ],
)
def test_geometry_limits(parameter: str, name: str, lower: float, upper: float) -> None:
    for boundary in (lower, upper):
        assert getattr(Pendulum(**{parameter: boundary}), parameter) == boundary

    for outside in (lower - 0.001, upper + 0.001):
        with pytest.raises(ValueError, match=name):
            Pendulum(**{parameter: outside})


@pytest.mark.parametrize(
    ("amplitude", "damping_ratio", "name"),
    [
        (0.9, 0.0, "начальный угол"),
        (30.1, 0.0, "начальный угол"),
        (3.0, -0.001, "относительное затухание"),
        (3.0, 0.051, "относительное затухание"),
    ],
)
def test_simulation_limits(amplitude: float, damping_ratio: float, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        simulate(Pendulum(), amplitude, damping_ratio)
