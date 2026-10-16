import numpy as np
import pytest
from quadsim_core import DroneParams, State, allocation_matrix

from quadsim_control import PID, Autopilot, ConstantWind, Mixer, Target, add_payload, fail_motor

P = DroneParams()
TODO = pytest.mark.xfail(reason="TODO(управление): ещё не реализовано", strict=False)


# ---------- контракт: проходит всегда, в том числе на заглушках ----------


def test_autopilot_returns_4_thrusts():
    thrust = Autopilot(P)(State(), Target(), 0.002)
    assert thrust.shape == (4,)


def test_wind_returns_vector():
    assert ConstantWind(np.array([1.0, 0, 0]))(0.0).shape == (3,)


# ---------- спецификация: уберите @TODO, когда реализуете ----------


@TODO
def test_pid_basic():
    pid = PID(kp=2.0, ki=1.0, kd=0.5)
    assert pid.update(1.0, dt=0.1, d_error=0.0) == pytest.approx(2.0 + 0.1)


@TODO
def test_mixer_inverts_allocation():
    """Микшер и core должны одинаково понимать геометрию моторов."""
    wrench = np.array([P.mass * P.g, 0.01, -0.02, 0.005])
    thrust = Mixer(P)(wrench[0], wrench[1:])
    np.testing.assert_allclose(allocation_matrix(P) @ thrust, wrench, atol=1e-12)


@TODO
def test_payload_parallel_axis():
    p = add_payload(P, 0.5, (0.0, 0.0, -0.1))
    assert p.mass == pytest.approx(1.5)
    assert p.com_offset[2] == pytest.approx(-0.5 * 0.1 / 1.5)
    assert p.inertia[0, 0] > P.inertia[0, 0]


@TODO
def test_fail_motor_numbering_is_1_based():
    assert list(fail_motor(P, 3).motor_health) == [1, 1, 0, 1]
