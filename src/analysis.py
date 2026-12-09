from dataclasses import dataclass
from math import pi, radians, sin, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad

from src.physics import Motion, Pendulum


def damped_frequency(pendulum: Pendulum, damping_ratio: float) -> float:
    return pendulum.frequency * sqrt(1.0 - damping_ratio * damping_ratio)


def _undamped_period(pendulum: Pendulum, amplitude_deg: float) -> float:
    sine_squared = sin(radians(amplitude_deg) / 2.0) ** 2

    def integrand(phi: float) -> float:
        return 1.0 / sqrt(1.0 - sine_squared * sin(phi) ** 2)

    integral, _ = quad(integrand, 0.0, pi / 2.0)
    return 4.0 * integral / pendulum.frequency


def linearized_angle(
    time: NDArray[np.float64],
    pendulum: Pendulum,
    amplitude_deg: float,
    damping_ratio: float,
) -> NDArray[np.float64]:
    frequency = damped_frequency(pendulum, damping_ratio)
    decay_rate = damping_ratio * pendulum.frequency
    phase = frequency * time
    return radians(amplitude_deg) * np.exp(-decay_rate * time) * (
        np.cos(phase) + decay_rate / frequency * np.sin(phase)
    )


@dataclass(frozen=True)
class Summary:
    measured_period: float
    analytical_period: float
    energy_balance_error: float
    final_energy_fraction: float
    linear_angle_difference_deg: float


def summarize(
    motion: Motion, pendulum: Pendulum, amplitude_deg: float, damping_ratio: float
) -> Summary:
    initial_energy = motion.energy[0]
    balance = (motion.energy + motion.dissipated_energy - initial_energy) / initial_energy
    reference = linearized_angle(motion.time, pendulum, amplitude_deg, damping_ratio)
    if damping_ratio == 0.0:
        analytical_period = _undamped_period(pendulum, amplitude_deg)
    else:
        analytical_period = 2.0 * pi / damped_frequency(pendulum, damping_ratio)
    return Summary(
        measured_period=float(np.mean(np.diff(motion.downward_crossings))),
        analytical_period=analytical_period,
        energy_balance_error=float(np.max(np.abs(balance))),
        final_energy_fraction=float(motion.energy[-1] / initial_energy),
        linear_angle_difference_deg=float(np.rad2deg(np.max(np.abs(motion.angle - reference)))),
    )
