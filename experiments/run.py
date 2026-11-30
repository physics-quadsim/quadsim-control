"""Вычислительные эксперименты (задача 9).

    uv run python experiments/run.py               # все сценарии
    uv run python experiments/run.py wind payload  # только выбранные

Каждый сценарий прогоняется без визуализации дважды: с автостабилизацией (каскад ПИД)
и без неё (все моторы держат номинальную тягу зависания mg/4). Результаты:
results/<сценарий>.csv, results/<сценарий>.png и сводная таблица results/summary.csv.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from quadsim_core import DroneParams, State, effective_thrust, step
from quadsim_core import quaternion as Q

from quadsim_control import (
    Autopilot,
    ConstantWind,
    Gust,
    Target,
    Turbulence,
    add_payload,
    fail_motor,
    shift_com,
)

DT = 0.002
RESULTS = Path(__file__).resolve().parents[1] / "results"
NOMINAL = DroneParams()
START = np.array([0.0, 0.0, 2.0])

Event = tuple[float, Callable[[DroneParams], DroneParams]]


@dataclass
class Scenario:
    name: str
    title: str
    wind: Callable[[], Callable[[float], np.ndarray]] = lambda: ConstantWind()
    events: list[Event] = field(default_factory=list)
    target: Target = field(default_factory=lambda: Target(pos=START.copy()))
    t_end: float = 10.0
    open_loop: bool = True


SCENARIOS = [
    Scenario(
        "step",
        "Перелёт в точку (3, −2, 3) с разворотом на 60°",
        target=Target(pos=np.array([3.0, -2.0, 3.0]), yaw=np.radians(60)),
        open_loop=False,
    ),
    Scenario(
        "wind",
        "Постоянный ветер 5 м/с на восток + турбулентность σ = 1 м/с",
        wind=lambda: Turbulence(mean=np.array([5.0, 0.0, 0.0]), sigma=1.0, seed=1),
        t_end=15.0,
    ),
    Scenario(
        "gust",
        "Боковой порыв «1 − cos» 8 м/с длительностью 1.5 с",
        wind=lambda: Gust(amplitude=np.array([0.0, 8.0, 0.0]), t_start=1.0, duration=1.5),
    ),
    Scenario(
        "payload",
        "Груз 300 г, подвешен на 8 см впереди и ниже центра рамы",
        events=[(1.0, lambda p: add_payload(p, 0.3, (0.08, 0.0, -0.08)))],
    ),
    Scenario(
        "com",
        "Смещение центра масс на (3, 2, 0) см",
        events=[(1.0, lambda p: shift_com(p, (0.03, 0.02, 0.0)))],
    ),
    Scenario(
        "motor_degraded",
        "Мотор 1 теряет 40 % тяги",
        events=[(1.0, lambda p: fail_motor(p, 1, 0.6))],
    ),
    Scenario(
        "motor_failure",
        "Полный отказ мотора 3",
        events=[(1.0, lambda p: fail_motor(p, 3, 0.0))],
        t_end=5.0,
    ),
]


def simulate(sc: Scenario, controlled: bool) -> pd.DataFrame:
    params = NOMINAL
    events = sorted(sc.events, key=lambda e: e[0])
    wind = sc.wind()
    autopilot = Autopilot(NOMINAL)
    hover = np.full(4, NOMINAL.hover_thrust)
    s = State(pos=START.copy())
    rows = []
    n = round(sc.t_end / DT)
    for k in range(n + 1):
        t = k * DT
        while events and events[0][0] <= t + 1e-12:
            params = events.pop(0)[1](params)
        w = wind(t)
        cmd = autopilot(s, sc.target, DT) if controlled else hover
        thrust = effective_thrust(params, cmd)
        rows.append((t, *s.pos, *s.vel, *np.degrees(Q.to_euler(s.quat)), *s.omega, *thrust, *w))
        if k < n:
            s = step(s, params, cmd, w, DT)
    cols = ["t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "p", "q", "r"]
    cols += ["T1", "T2", "T3", "T4", "wind_x", "wind_y", "wind_z"]
    df = pd.DataFrame(rows, columns=cols)
    df["dev"] = np.linalg.norm(df[["x", "y", "z"]].to_numpy() - sc.target.pos, axis=1)
    df["tilt"] = np.degrees(
        np.arccos(np.clip(np.cos(np.radians(df["roll"])) * np.cos(np.radians(df["pitch"])), -1, 1))
    )
    return df


def metrics(sc: Scenario, df: pd.DataFrame, mode: str) -> dict:
    last = df[df["t"] >= sc.t_end - 1.0]
    crashed = bool((df["z"] <= 1e-6).any())
    return {
        "scenario": sc.name,
        "mode": mode,
        "max_dev_m": df["dev"].max(),
        "rms_dev_m": float(np.sqrt((df["dev"] ** 2).mean())),
        "final_dev_m": last["dev"].mean(),
        "max_tilt_deg": df["tilt"].max(),
        "crashed": crashed,
    }


def plot(sc: Scenario, runs: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    fig.suptitle(sc.title)
    for mode, df in runs.items():
        ax[0].plot(df["t"], df["dev"], label=mode)
    ax[0].set_ylabel("отклонение от цели, м")
    ax[0].legend()

    df = runs["с ПИД"]
    for col, label in (("roll", "крен"), ("pitch", "тангаж"), ("yaw", "рыскание")):
        ax[1].plot(df["t"], df[col], label=label)
    ax[1].set_ylabel("углы (с ПИД), °")
    ax[1].legend()

    for i in range(1, 5):
        ax[2].plot(df["t"], df[f"T{i}"], label=f"T{i}")
    ax[2].axhline(NOMINAL.hover_thrust, color="gray", lw=0.8, ls="--")
    ax[2].set_ylabel("тяги (с ПИД), Н")
    ax[2].set_xlabel("t, с")
    ax[2].legend(ncol=4)

    for a in ax:
        a.grid(alpha=0.3)
        for t_event, _ in sc.events:
            a.axvline(t_event, color="red", lw=0.8, alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    names = [sc.name for sc in SCENARIOS]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("only", nargs="*", metavar="сценарий", help=f"из: {', '.join(names)}")
    parser.add_argument("--out", type=Path, default=RESULTS, help="куда сохранить результаты")
    args = parser.parse_args()
    unknown = set(args.only) - set(names)
    if unknown:
        parser.error(f"нет таких сценариев: {', '.join(sorted(unknown))}")
    args.out.mkdir(parents=True, exist_ok=True)

    summary = []
    for sc in SCENARIOS:
        if args.only and sc.name not in args.only:
            continue
        runs = {"с ПИД": simulate(sc, controlled=True)}
        if sc.open_loop:
            runs["без ПИД"] = simulate(sc, controlled=False)
        frames = []
        for mode, df in runs.items():
            summary.append(metrics(sc, df, mode))
            frames.append(df.assign(mode=mode))
        pd.concat(frames).to_csv(args.out / f"{sc.name}.csv", index=False)
        plot(sc, runs, args.out / f"{sc.name}.png")
        print(f"✓ {sc.name}")

    table = pd.DataFrame(summary)
    table.to_csv(args.out / "summary.csv", index=False)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print(table.to_string(index=False))
    print(f"\nрезультаты: {args.out}")


if __name__ == "__main__":
    main()
