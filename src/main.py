import argparse
from pathlib import Path

from src.analysis import summarize
from src.physics import (
    AMPLITUDE_LIMITS_DEG,
    DAMPING_RATIO_LIMITS,
    DISK_RADIUS_LIMITS_M,
    MASS_LIMITS_KG,
    ROD_LENGTH_LIMITS_M,
    Pendulum,
    simulate,
)


def _range_help(label: str, limits: tuple[float, float]) -> str:
    lower, upper = limits
    return f"{label} (от {lower:g} до {upper:g})"


def main() -> None:
    defaults = Pendulum()
    parser = argparse.ArgumentParser(description="Колебания физического маятника")
    parser.add_argument(
        "--rod-mass",
        type=float,
        default=defaults.rod_mass,
        help=_range_help("масса стержня, кг", MASS_LIMITS_KG),
    )
    parser.add_argument(
        "--rod-length",
        type=float,
        default=defaults.rod_length,
        help=_range_help("длина стержня, м", ROD_LENGTH_LIMITS_M),
    )
    parser.add_argument(
        "--disk-mass",
        type=float,
        default=defaults.disk_mass,
        help=_range_help("масса диска, кг", MASS_LIMITS_KG),
    )
    parser.add_argument(
        "--disk-radius",
        type=float,
        default=defaults.disk_radius,
        help=_range_help("радиус диска, м", DISK_RADIUS_LIMITS_M),
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=5.0,
        help=_range_help("начальный угол, градусы", AMPLITUDE_LIMITS_DEG),
    )
    parser.add_argument(
        "--damping-ratio",
        type=float,
        default=0.0,
        help=_range_help("относительное затухание", DAMPING_RATIO_LIMITS),
    )
    parser.add_argument("--plot", type=Path, help="путь для сохранения графика, например motion.png")
    args = parser.parse_args()

    try:
        pendulum = Pendulum(args.rod_mass, args.rod_length, args.disk_mass, args.disk_radius)
        motion = simulate(pendulum, args.amplitude, args.damping_ratio)
    except ValueError as error:
        parser.error(str(error))

    result = summarize(motion, pendulum, args.amplitude, args.damping_ratio)
    print(f"Момент инерции {pendulum.inertia:.8g} кг·м²")
    print(f"Период по траектории угла {result.measured_period:.9f} с")
    approximation = "по интегралу" if args.damping_ratio == 0.0 else "в линейной модели"
    print(f"Период {approximation} {result.analytical_period:.9f} с")
    print(f"Максимальная относительная ошибка баланса энергии {result.energy_balance_error:.3e}")
    print(f"Остаток механической энергии {result.final_energy_fraction:.6%}")
    print(f"Отклонение угла от линейной модели {result.linear_angle_difference_deg:.3e}°")

    if args.plot is not None:
        from src.plotting import save_motion_plot

        try:
            save_motion_plot(args.plot, motion, pendulum, args.amplitude, args.damping_ratio)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"График сохранён в {args.plot}")


if __name__ == "__main__":
    main()
