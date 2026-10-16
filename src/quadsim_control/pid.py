"""Универсальный ПИД-регулятор (задача 6).

ЗАГЛУШКА: update() возвращает 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PID:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_limit: float = np.inf  # ограничение интеграла (anti-windup)
    out_limit: float = np.inf  # ограничение выхода

    integral: float = field(default=0.0, init=False)

    def update(self, error: float, dt: float, d_error: float | None = None) -> float:
        """error — ошибка (цель − факт).

        d_error — производная ошибки, если она известна напрямую (например, −скорость
        для позиции или −ω для угла). Если None — посчитать численно по прошлой ошибке.
        """
        # TODO(управление): P + I (с anti-windup) + D, ограничение выхода
        return 0.0

    def reset(self) -> None:
        self.integral = 0.0
