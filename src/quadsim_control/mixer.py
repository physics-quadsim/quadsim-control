"""Микшер: желаемые [T_сумм, τx, τy, τz] -> тяги 4 моторов.

Это обратная операция к quadsim_core.allocation_matrix: геометрию моторов
берём из core, чтобы нумерация не разъехалась.

Если моторы не вытягивают запрос, первым жертвуем моментом рыскания
(он нужен меньше всего), остальное обрезается в [0, max_thrust].
"""

from __future__ import annotations

import numpy as np
from quadsim_core import DroneParams, allocation_matrix


class Mixer:
    def __init__(self, params: DroneParams):
        self.params = params
        self.A_inv = np.linalg.inv(allocation_matrix(params))

    def __call__(self, total_thrust: float, torque: np.ndarray) -> np.ndarray:
        lo, hi = 0.0, self.params.max_thrust
        base = self.A_inv @ np.array([total_thrust, torque[0], torque[1], 0.0])
        yaw = self.A_inv[:, 3] * torque[2]
        scale = 1.0
        if np.all((base >= lo) & (base <= hi)):
            for b, y in zip(base, yaw, strict=True):
                if b + y > hi:
                    scale = min(scale, (hi - b) / y)
                elif b + y < lo:
                    scale = min(scale, (lo - b) / y)
        else:
            scale = 0.0
        return np.clip(base + scale * yaw, lo, hi)
