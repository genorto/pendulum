from dataclasses import dataclass
from math import isfinite, pi, radians, sin, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp


MASS_LIMITS_KG = (0.05, 1.0)
ROD_LENGTH_LIMITS_M = (0.20, 1.20)
DISK_RADIUS_LIMITS_M = (0.03, 0.20)
AMPLITUDE_LIMITS_DEG = (1.0, 30.0)
DAMPING_RATIO_LIMITS = (0.0, 0.05)


def _validate_range(name: str, value: float, limits: tuple[float, float]) -> None:
    lower, upper = limits
    if not lower <= value <= upper:
        raise ValueError(f"Допустимый диапазон для параметра «{name}» — от {lower:g} до {upper:g}")


@dataclass(frozen=True)
class Pendulum:
    rod_mass: float = 0.30
    rod_length: float = 0.60
    disk_mass: float = 0.50
    disk_radius: float = 0.08
    gravity: float = 9.81

    def __post_init__(self) -> None:
        _validate_range("масса стержня, кг", self.rod_mass, MASS_LIMITS_KG)
        _validate_range("длина стержня, м", self.rod_length, ROD_LENGTH_LIMITS_M)
        _validate_range("масса диска, кг", self.disk_mass, MASS_LIMITS_KG)
        _validate_range("радиус диска, м", self.disk_radius, DISK_RADIUS_LIMITS_M)
        if not isfinite(self.gravity) or self.gravity <= 0.0:
            raise ValueError("Ускорение свободного падения должно быть конечным и положительным")
        inertia, mgd = self.inertia, self.mgd
        if not all(isfinite(value) and value > 0.0 for value in (inertia, mgd)):
            raise ValueError("Момент инерции или произведение Mgd вне численного диапазона")
        frequency = self.frequency
        if not isfinite(frequency) or frequency <= 0.0:
            raise ValueError("Собственная частота вне численного диапазона")

    @property
    def inertia(self) -> float:
        disk_center = self.rod_length + self.disk_radius
        rod_inertia = self.rod_mass * self.rod_length * self.rod_length / 3.0
        disk_inertia = self.disk_mass * self.disk_radius * self.disk_radius / 2.0
        return rod_inertia + disk_inertia + self.disk_mass * disk_center * disk_center

    @property
    def mgd(self) -> float:
        disk_center = self.rod_length + self.disk_radius
        mass_times_distance = self.rod_mass * self.rod_length / 2.0 + self.disk_mass * disk_center
        return self.gravity * mass_times_distance

    @property
    def frequency(self) -> float:
        return sqrt(self.mgd / self.inertia)


@dataclass(frozen=True)
class Motion:
    time: NDArray[np.float64]
    angle: NDArray[np.float64]
    angular_velocity: NDArray[np.float64]
    energy: NDArray[np.float64]
    dissipated_energy: NDArray[np.float64]
    downward_crossings: NDArray[np.float64]


def _downward_crossing(_time: float, state: NDArray[np.float64]) -> float:
    return float(state[0])


_downward_crossing.direction = -1


def simulate(
    pendulum: Pendulum,
    amplitude_deg: float,
    damping_ratio: float = 0.0,
    *,
    steps_per_period: int = 50,
) -> Motion:
    _validate_range("начальный угол, градусы", amplitude_deg, AMPLITUDE_LIMITS_DEG)
    _validate_range("относительное затухание", damping_ratio, DAMPING_RATIO_LIMITS)
    if steps_per_period < 4:
        raise ValueError("Требуется не менее четырёх шагов на период")

    amplitude = radians(amplitude_deg)
    inertia, mgd = pendulum.inertia, pendulum.mgd
    frequency_squared = mgd / inertia
    frequency = sqrt(frequency_squared)
    decay_rate = damping_ratio * frequency
    damping = 2.0 * decay_rate * inertia
    energy_scale = 2.0 * mgd * sin(amplitude / 2.0) ** 2
    velocity_scale = amplitude * frequency
    period = 2.0 * pi / frequency
    duration = 10.0 * period
    scales = np.array([amplitude, velocity_scale, energy_scale])
    if not isfinite(duration) or np.any(~np.isfinite(scales)) or np.any(1e-10 * scales <= 0.0):
        raise ValueError("Масштабы времени или состояния вне численного диапазона")

    def derivatives(_time: float, state: NDArray[np.float64]) -> tuple[float, float, float]:
        angle, velocity, _ = state
        acceleration = -frequency_squared * sin(angle) - 2.0 * decay_rate * velocity
        dissipated_power = damping * velocity * velocity
        return velocity, acceleration, dissipated_power

    solution = solve_ivp(
        derivatives,
        (0.0, duration),
        [amplitude, 0.0, 0.0],
        method="RK45",
        t_eval=np.linspace(0.0, duration, 1001),
        events=_downward_crossing,
        max_step=period / steps_per_period,
        rtol=1e-8,
        atol=1e-10 * scales,
    )
    if not solution.success:
        raise RuntimeError(f"Интегрирование завершилось с ошибкой. {solution.message}")

    angle, angular_velocity, dissipated_energy = solution.y
    kinetic_energy = 0.5 * inertia * angular_velocity * angular_velocity
    potential_energy = 2.0 * mgd * np.sin(angle / 2.0) ** 2
    return Motion(
        solution.t,
        angle,
        angular_velocity,
        kinetic_energy + potential_energy,
        dissipated_energy,
        solution.t_events[0],
    )
