"""Внешние воздействия (задача 5).

Ветер — функция времени t -> вектор скорости воздуха (м/с, мировая СК).
Груз, смещение ЦМ, отказ мотора — функции DroneParams -> новые DroneParams
(через dataclasses.replace, исходные параметры не меняются).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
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
    """Порыв по форме «1 − cos» (стандартная модель дискретного порыва в авиации):

    w(t) = base + amplitude · ½(1 − cos(2π (t − t_start) / duration)),  t_start ≤ t ≤ t_start + duration
    """

    base: np.ndarray = field(default_factory=lambda: np.zeros(3))
    amplitude: np.ndarray = field(default_factory=lambda: np.array([6.0, 0.0, 0.0]))
    t_start: float = 2.0
    duration: float = 1.5

    def __call__(self, t: float) -> np.ndarray:
        base = np.asarray(self.base, dtype=float)
        s = t - self.t_start
        if s < 0 or s > self.duration:
            return base
        return base + np.asarray(self.amplitude, dtype=float) * 0.5 * (
            1 - np.cos(2 * np.pi * s / self.duration)
        )


@dataclass
class Turbulence:
    """Средний ветер + случайные пульсации — процесс Орнштейна–Уленбека по каждой оси:

        dw = −w/τ dt + σ √(2/τ) dW

    Стационарное СКО пульсаций равно sigma, время корреляции — tau. Шаг по времени
    считается точно (без ошибки дискретизации), поэтому результат не зависит от dt.
    Время должно идти вперёд; если t уменьшилось (сброс) — процесс начинается заново.
    """

    mean: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sigma: float = 1.5
    tau: float = 1.0
    seed: int | None = 0

    def __post_init__(self) -> None:
        self._restart()

    def _restart(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._t: float | None = None
        self._w = np.zeros(3)

    def __call__(self, t: float) -> np.ndarray:
        if self._t is not None and t < self._t:
            self._restart()
        if self._t is not None and t > self._t:
            decay = np.exp(-(t - self._t) / self.tau)
            self._w = self._w * decay + self.sigma * np.sqrt(1 - decay**2) * self._rng.normal(
                size=3
            )
        self._t = t
        return np.asarray(self.mean, dtype=float) + self._w


def _parallel_axis(m: float, r: np.ndarray) -> np.ndarray:
    """Вклад точечной массы m на плече r в тензор инерции (теорема Гюйгенса–Штейнера)."""
    return m * (r @ r * np.eye(3) - np.outer(r, r))


def add_payload(params: DroneParams, mass: float, position=(0.0, 0.0, -0.05)) -> DroneParams:
    """Подвесить точечный груз (оси тела, от центра рамы): новая масса, ЦМ, тензор инерции
    относительно нового ЦМ (теорема Гюйгенса–Штейнера)."""
    if mass <= 0:
        return replace(params)
    r = np.asarray(position, dtype=float)
    m0, c0 = params.mass, np.asarray(params.com_offset, dtype=float)
    m = m0 + mass
    c = (m0 * c0 + mass * r) / m
    inertia = params.inertia + _parallel_axis(m0, c0 - c) + _parallel_axis(mass, r - c)
    return replace(params, mass=m, com_offset=c, inertia=inertia)


def shift_com(params: DroneParams, offset) -> DroneParams:
    """Сместить центр масс (оси тела, от центра рамы). Тензор инерции относительно ЦМ
    считается неизменным: масса перераспределена, а не добавлена."""
    return replace(params, com_offset=np.asarray(offset, dtype=float).copy())


def fail_motor(params: DroneParams, motor: int, health: float = 0.0) -> DroneParams:
    """Отказ мотора. motor — номер 1..4 (как на схеме в quadsim-core), health 0 = полный отказ."""
    if not 1 <= motor <= 4:
        raise ValueError(f"мотор нумеруется 1..4, получено {motor}")
    h = np.asarray(params.motor_health, dtype=float).copy()
    h[motor - 1] = float(np.clip(health, 0.0, 1.0))
    return replace(params, motor_health=h)
