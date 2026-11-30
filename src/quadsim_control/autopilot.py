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
и отказ мотора он не знает, их компенсирует обратная связь (интегральные звенья).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from quadsim_core import DroneParams, State
from quadsim_core import quaternion as Q

from .mixer import Mixer
from .pid import PID


@dataclass
class Target:
    pos: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 2.0]))
    yaw: float = 0.0


@dataclass
class Gains:
    """Коэффициенты по умолчанию подобраны для DroneParams() (1 кг, рама 450 мм)."""

    pos_xy: tuple[float, float, float] = (1.5, 0.4, 2.4)
    pos_z: tuple[float, float, float] = (5.0, 2.0, 5.0)
    att_rp: tuple[float, float, float] = (160.0, 120.0, 22.0)
    att_yaw: tuple[float, float, float] = (25.0, 10.0, 8.0)
    a_xy_max: float = 5.0
    a_up_max: float = 6.0
    a_down_max: float = 4.0
    i_pos_limit: float = 4.0
    i_zone_xy: float = 1.0
    i_zone_z: float = 1.2
    i_att_limit: float = 0.5
    tilt_max: float = np.radians(35)


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class Autopilot:
    def __init__(self, params: DroneParams, gains: Gains | None = None):
        self.params = params
        self.gains = g = gains or Gains()
        self.mixer = Mixer(params)

        def pos(k, a_max, zone):
            kp, ki, kd = k
            return PID(kp, ki, kd, i_limit=g.i_pos_limit, out_limit=a_max, i_zone=zone)

        def att(k):
            kp, ki, kd = k
            return PID(kp, ki, kd, i_limit=g.i_att_limit)

        self.pid_pos = [
            pos(g.pos_xy, g.a_xy_max, g.i_zone_xy),
            pos(g.pos_xy, g.a_xy_max, g.i_zone_xy),
            pos(g.pos_z, g.a_up_max, g.i_zone_z),
        ]
        self.pid_att = [att(g.att_rp), att(g.att_rp), att(g.att_yaw)]

    def reset(self) -> None:
        for pid in (*self.pid_pos, *self.pid_att):
            pid.reset()

    def __call__(self, state: State, target: Target, dt: float) -> np.ndarray:
        """Состояние + цель -> тяги 4 моторов (Н)."""
        p, g = self.params, self.gains

        err = np.asarray(target.pos, dtype=float) - state.pos
        a = np.array(
            [pid.update(e, dt, -v) for pid, e, v in zip(self.pid_pos, err, state.vel, strict=True)]
        )
        a_xy = np.hypot(a[0], a[1])
        if a_xy > g.a_xy_max:
            a[:2] *= g.a_xy_max / a_xy
        a[2] = max(a[2], -g.a_down_max)

        f = a + np.array([0.0, 0.0, p.g])
        roll, pitch, yaw = Q.to_euler(state.quat)
        c, s = np.cos(yaw), np.sin(yaw)
        fx, fy = c * f[0] + s * f[1], -s * f[0] + c * f[1]
        pitch_d = np.clip(np.arctan2(fx, f[2]), -g.tilt_max, g.tilt_max)
        roll_d = np.clip(np.arctan2(-fy, np.hypot(fx, f[2])), -g.tilt_max, g.tilt_max)
        total = p.mass * max(float(f @ Q.to_matrix(state.quat)[:, 2]), 0.0)

        att_err = np.array([roll_d - roll, pitch_d - pitch, _wrap(target.yaw - yaw)])
        alpha = np.array(
            [
                pid.update(e, dt, -w)
                for pid, e, w in zip(self.pid_att, att_err, state.omega, strict=True)
            ]
        )
        return self.mixer(total, np.diag(p.inertia) * alpha)
