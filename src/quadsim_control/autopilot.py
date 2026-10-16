"""Режим автоматической стабилизации (задача 6): каскад ПИД-регуляторов.

    цель (x, y, z, рыскание)
      │  ПИД по положению (медленный внешний контур)
      ▼
    желаемое ускорение -> суммарная тяга + желаемые крен/тангаж
      │  ПИД по углам (быстрый внутренний контур)
      ▼
    желаемые моменты τx, τy, τz
      │  микшер
      ▼
    тяги T1..T4

Регулятор знает только НОМИНАЛЬНЫЕ параметры дрона: про груз, смещение ЦМ
и отказ мотора он не знает, их должна компенсировать обратная связь.

ЗАГЛУШКА: всегда отдаёт тягу зависания mg/4 на каждый мотор.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from quadsim_core import DroneParams, State

from .mixer import Mixer


@dataclass
class Target:
    pos: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 2.0]))  # м, мир
    yaw: float = 0.0  # рад


class Autopilot:
    def __init__(self, params: DroneParams):
        self.params = params
        self.mixer = Mixer(params)
        # TODO(управление): завести PID для x, y, z, крена, тангажа, рыскания

    def reset(self) -> None:
        # TODO(управление): сбросить все PID
        pass

    def __call__(self, state: State, target: Target, dt: float) -> np.ndarray:
        """Состояние + цель -> тяги 4 моторов (Н)."""
        # TODO(управление): внешний контур -> желаемые углы и тяга -> внутренний контур -> микшер
        return self.mixer(self.params.mass * self.params.g, np.zeros(3))
