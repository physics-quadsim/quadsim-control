"""Микшер: желаемые [T_сумм, τx, τy, τz] -> тяги 4 моторов.

Это обратная операция к quadsim_core.allocation_matrix: геометрию моторов
берём из core, чтобы нумерация не разъехалась.

ЗАГЛУШКА: делит суммарную тягу поровну и игнорирует моменты.
"""

from __future__ import annotations

import numpy as np
from quadsim_core import DroneParams


class Mixer:
    def __init__(self, params: DroneParams):
        self.params = params
        # TODO(управление): self.A_inv = np.linalg.inv(allocation_matrix(params))

    def __call__(self, total_thrust: float, torque: np.ndarray) -> np.ndarray:
        # TODO(управление): A_inv @ [T, τx, τy, τz], обрезать в [0, max_thrust]
        return np.full(4, total_thrust / 4.0)
