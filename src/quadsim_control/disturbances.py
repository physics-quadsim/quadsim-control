"""Внешние воздействия (задача 5).

Ветер — функция времени t -> вектор скорости воздуха (м/с, мировая СК).
Груз, смещение ЦМ, отказ мотора — функции DroneParams -> новые DroneParams
(через dataclasses.replace, исходные параметры не менять).

ЗАГЛУШКИ: ветер нулевой (кроме постоянного), параметры не меняются.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from quadsim_core import DroneParams


class Wind(Protocol):
    def __call__(self, t: float) -> np.ndarray: ...


@dataclass
class ConstantWind:
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __call__(self, t: float) -> np.ndarray:
        return np.asarray(self.v, dtype=float)


@dataclass
class Gust:
    """Порыв по форме «1 − cos» (стандартная модель дискретного порыва в авиации)."""

    base: np.ndarray = field(default_factory=lambda: np.zeros(3))
    amplitude: np.ndarray = field(default_factory=lambda: np.array([6.0, 0.0, 0.0]))
    t_start: float = 2.0
    duration: float = 1.5

    def __call__(self, t: float) -> np.ndarray:
        # TODO(управление): base + amplitude * ½(1 − cos(2π (t − t_start)/duration)) внутри порыва
        return np.asarray(self.base, dtype=float)


@dataclass
class Turbulence:
    """Средний ветер + случайные пульсации (например, процесс Орнштейна–Уленбека)."""

    mean: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sigma: float = 1.5  # м/с, СКО пульсаций
    tau: float = 1.0  # с, время корреляции
    seed: int | None = 0

    def __call__(self, t: float) -> np.ndarray:
        # TODO(управление): добавить случайные пульсации
        return np.asarray(self.mean, dtype=float)


def add_payload(params: DroneParams, mass: float, position=(0.0, 0.0, -0.05)) -> DroneParams:
    """Подвесить точечный груз (оси тела, от центра рамы): новая масса, ЦМ, тензор инерции
    (теорема Гюйгенса–Штейнера)."""
    # TODO(управление): реализовать
    return params


def shift_com(params: DroneParams, offset) -> DroneParams:
    """Сместить центр масс (оси тела)."""
    # TODO(управление): реализовать
    return params


def fail_motor(params: DroneParams, motor: int, health: float = 0.0) -> DroneParams:
    """Отказ мотора. motor — номер 1..4 (как на схеме в quadsim-core), health 0 = полный отказ."""
    # TODO(управление): реализовать
    return params
