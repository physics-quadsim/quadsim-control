"""Универсальный ПИД-регулятор (задача 6)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PID:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_limit: float = np.inf
    out_limit: float = np.inf
    i_zone: float = np.inf

    integral: float = field(default=0.0, init=False)
    prev_error: float | None = field(default=None, init=False)

    def update(self, error: float, dt: float, d_error: float | None = None) -> float:
        """error — ошибка (цель − факт).

        d_error — производная ошибки, если она известна напрямую (например, −скорость
        для позиции или −ω для угла). Если None — считается численно по прошлой ошибке.

        Anti-windup: интеграл ограничен i_limit, копится только при |error| < i_zone
        и не копится, пока выход упирается в out_limit в ту же сторону, что и ошибка.
        """
        if d_error is None:
            d_error = 0.0 if self.prev_error is None or dt <= 0 else (error - self.prev_error) / dt
        self.prev_error = error

        integral = self.integral
        if abs(error) < self.i_zone:
            integral = float(np.clip(integral + error * dt, -self.i_limit, self.i_limit))
        out = self.kp * error + self.ki * integral + self.kd * d_error
        saturated = abs(out) > self.out_limit and out * error > 0
        if not saturated:
            self.integral = integral
        else:
            out = self.kp * error + self.ki * self.integral + self.kd * d_error
        return float(np.clip(out, -self.out_limit, self.out_limit))

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = None
