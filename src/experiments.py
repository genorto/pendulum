from dataclasses import replace
from pathlib import Path

import numpy as np

from src.analysis import summarize
from src.physics import AMPLITUDE_LIMITS_DEG, Pendulum, simulate
from src.plotting import save_motion_plot


def main() -> None:
    pendulum = Pendulum()
    output = Path(__file__).resolve().parents[1] / "docs"
    output.mkdir(exist_ok=True)
    max_amplitude = AMPLITUDE_LIMITS_DEG[1]

    print("Амплитуда (°) | Численный период (с) | Теория (с) | Ошибка энергии")
    for amplitude in (1.0, 3.0, 5.0, 15.0, max_amplitude):
        motion = simulate(pendulum, amplitude)
        result = summarize(motion, pendulum, amplitude, 0.0)
        print(
            f"{amplitude:g} | {result.measured_period:.9f} | {result.analytical_period:.9f}"
            f" | {result.energy_balance_error:.3e}"
        )
    free = simulate(pendulum, max_amplitude)
    save_motion_plot(output / "free.png", free, pendulum, max_amplitude, 0.0)

    print("\nМасштаб длин | Численный период (с) | Теория (с)")
    for scale in (0.5, 1.0, 2.0):
        scaled = replace(
            pendulum,
            rod_length=scale * pendulum.rod_length,
            disk_radius=scale * pendulum.disk_radius,
        )
        result = summarize(simulate(scaled, 5.0), scaled, 5.0, 0.0)
        print(f"{scale:g} | {result.measured_period:.9f} | {result.analytical_period:.9f}")

    damping_ratio = 0.03
    damped = simulate(pendulum, 5.0, damping_ratio)
    save_motion_plot(output / "damped.png", damped, pendulum, 5.0, damping_ratio)
    result = summarize(damped, pendulum, 5.0, damping_ratio)
    print("\nСредний период с трением (с) | Линейная теория (с) | Конечная доля энергии")
    print(
        f"{result.measured_period:.9f} | {result.analytical_period:.9f}"
        f" | {result.final_energy_fraction:.8f}"
    )
    intervals = np.diff(damped.downward_crossings)
    print(f"Первый и последний периоды (с) {intervals[0]:.9f}, {intervals[-1]:.9f}")

    print(
        "\nУгол (°) | Затухание | T₀ / шаг | Разность периодов (с)"
        " | Разность углов (°) | Ошибка баланса"
    )
    for amplitude, ratio in ((max_amplitude, 0.0), (5.0, damping_ratio)):
        reference = simulate(pendulum, amplitude, ratio, steps_per_period=400)
        reference_period = summarize(reference, pendulum, amplitude, ratio).measured_period
        for steps in (50, 100):
            motion = simulate(pendulum, amplitude, ratio, steps_per_period=steps)
            result = summarize(motion, pendulum, amplitude, ratio)
            period_difference = abs(result.measured_period - reference_period)
            angle_difference = np.rad2deg(np.max(np.abs(motion.angle - reference.angle)))
            print(
                f"{amplitude:g} | {ratio:g} | {steps} | {period_difference:.3e}"
                f" | {angle_difference:.3e} | {result.energy_balance_error:.3e}"
            )


if __name__ == "__main__":
    main()
