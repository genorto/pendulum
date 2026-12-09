from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.analysis import linearized_angle
from src.physics import Motion, Pendulum


def save_motion_plot(
    path: Path,
    motion: Motion,
    pendulum: Pendulum,
    amplitude_deg: float,
    damping_ratio: float,
) -> None:
    reference = linearized_angle(motion.time, pendulum, amplitude_deg, damping_ratio)
    figure = Figure(figsize=(9, 6), layout="constrained")
    angle_axes, energy_axes = figure.subplots(2, 1, sharex=True)
    title = "Колебания без трения" if damping_ratio == 0.0 else "Затухающие колебания"
    figure.suptitle(title)
    angle_axes.plot(motion.time, np.rad2deg(motion.angle), label="Численное решение")
    angle_axes.plot(motion.time, np.rad2deg(reference), "--", label="Линейное приближение")
    angle_axes.set_ylabel("Угол, °")
    angle_axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)

    initial_energy = motion.energy[0]
    if damping_ratio == 0.0:
        energy_axes.plot(motion.time, (motion.energy - initial_energy) / initial_energy)
        energy_axes.set_ylabel("$(E-E_0)/E_0$")
    else:
        energy_axes.plot(motion.time, motion.energy / initial_energy, label="Механическая энергия")
        energy_axes.plot(motion.time, motion.dissipated_energy / initial_energy, label="Потери")
        energy_axes.plot(
            motion.time,
            (motion.energy + motion.dissipated_energy) / initial_energy,
            "--",
            label="Сумма",
        )
        energy_axes.set_ylabel("Доля начальной энергии")
        energy_axes.legend(loc="center right")

    energy_axes.set_xlabel("Время, с")
    for axes in (angle_axes, energy_axes):
        axes.grid(alpha=0.25)

    figure.savefig(path, dpi=160)
