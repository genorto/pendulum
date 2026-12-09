from math import pi, radians, sin, sqrt

import numpy as np
import pytest

from src.analysis import summarize
from src.physics import Pendulum, simulate


PENDULUM = Pendulum(rod_mass=0.30, rod_length=0.40, disk_mass=0.20, disk_radius=0.10)
INERTIA = 0.067
MGD = 0.16 * 9.81
FREQUENCY = sqrt(MGD / INERTIA)


def test_moment_of_inertia_and_mgd() -> None:
    assert PENDULUM.inertia == pytest.approx(INERTIA)
    assert PENDULUM.mgd == pytest.approx(MGD)


@pytest.mark.parametrize("amplitude_deg", [1.0, 3.0, 5.0, 15.0, 30.0])
def test_undamped_motion(amplitude_deg: float) -> None:
    motion = simulate(PENDULUM, amplitude_deg)
    amplitude = radians(amplitude_deg)
    sine_squared = sin(amplitude / 2) ** 2
    period_factor = (
        1
        + sine_squared / 4
        + 9 * sine_squared**2 / 64
        + 25 * sine_squared**3 / 256
        + 1225 * sine_squared**4 / 16384
    )
    expected_period = 2 * pi / FREQUENCY * period_factor
    initial_energy = 2 * MGD * sine_squared
    expected_energy = 0.5 * INERTIA * motion.angular_velocity**2
    expected_energy += MGD * (1 - np.cos(motion.angle))

    assert len(motion.downward_crossings) == 10
    np.testing.assert_allclose(np.diff(motion.downward_crossings), expected_period, rtol=1e-7)
    result = summarize(motion, PENDULUM, amplitude_deg, 0.0)
    assert result.analytical_period == pytest.approx(expected_period, rel=1e-7)
    np.testing.assert_allclose(motion.energy, expected_energy, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(expected_energy / initial_energy, 1.0, rtol=0, atol=5e-7)


@pytest.mark.parametrize("damping_ratio", [0.03, 0.05])
def test_damped_motion_and_energy_balance(damping_ratio: float) -> None:
    amplitude = radians(1.0)
    motion = simulate(PENDULUM, 1.0, damping_ratio)
    decay_rate = damping_ratio * FREQUENCY
    damped_frequency = sqrt(FREQUENCY * FREQUENCY - decay_rate * decay_rate)
    phase = damped_frequency * motion.time
    envelope = np.exp(-decay_rate * motion.time)
    angle = amplitude * envelope * (np.cos(phase) + decay_rate / damped_frequency * np.sin(phase))
    velocity = -amplitude * FREQUENCY**2 / damped_frequency * envelope * np.sin(phase)
    initial_energy = 2 * MGD * sin(amplitude / 2) ** 2
    expected_energy = 0.5 * INERTIA * velocity**2 + MGD * (1 - np.cos(angle))

    np.testing.assert_allclose(motion.angle / amplitude, angle / amplitude, rtol=0, atol=2e-4)
    np.testing.assert_allclose(
        motion.angular_velocity / (amplitude * FREQUENCY),
        velocity / (amplitude * FREQUENCY),
        rtol=0,
        atol=2e-4,
    )
    np.testing.assert_allclose(
        np.diff(motion.downward_crossings), 2 * pi / damped_frequency, rtol=2e-5
    )
    np.testing.assert_allclose(
        motion.energy / initial_energy, expected_energy / initial_energy, rtol=0, atol=1e-4
    )
    np.testing.assert_allclose(
        (motion.energy + motion.dissipated_energy) / initial_energy, 1.0, rtol=0, atol=5e-7
    )
    assert np.all(np.diff(motion.energy) / initial_energy <= 5e-8)
