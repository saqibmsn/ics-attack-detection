"""Closed-loop simulation of a water tank under PI level control.

    A dh/dt = q_max * u - k * sqrt(h)

The defender sees only what a real SCADA historian would record: the
sensor value reaching the controller (possibly spoofed) and the pump
command the controller sent (possibly overridden on the way to the pump).
The true level and the command the pump actually received stay hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .attacks import Attack, NoAttack


@dataclass(frozen=True)
class TankParams:
    area: float = 1.0          # m^2
    k_out: float = 0.5         # outflow coefficient, m^2.5/s
    q_max: float = 1.0         # pump capacity, m^3/s
    dt: float = 0.1            # s
    noise_std: float = 0.01    # level sensor noise, m
    h0: float = 1.0            # initial level, m


@dataclass(frozen=True)
class PIParams:
    kp: float = 2.0
    ki: float = 0.4


def setpoint(t: float) -> float:
    """Level reference: 1.0 m with a 1.2 m step between t = 100 s and 200 s."""
    return 1.2 if 100.0 <= t < 200.0 else 1.0


@dataclass
class Trace:
    t: np.ndarray
    ref: np.ndarray
    y: np.ndarray            # sensor value seen by the controller and historian
    u: np.ndarray            # command sent by the controller, watermark included
    h_true: np.ndarray       # hidden
    u_applied: np.ndarray    # hidden
    attack: Attack = field(default_factory=NoAttack)
    watermark_std: float = 0.0
    params: TankParams = field(default_factory=TankParams)


def simulate(
    duration: float = 700.0,
    attack: Attack | None = None,
    watermark_std: float = 0.0,
    seed: int = 0,
    params: TankParams = TankParams(),
    pi: PIParams = PIParams(),
) -> Trace:
    """Run the loop. watermark_std > 0 adds a private Gaussian excitation to
    the pump command (physical watermarking, Mo and Sinopoli 2009)."""
    attack = attack or NoAttack()
    rng = np.random.default_rng(seed)
    n = int(round(duration / params.dt))
    t = np.arange(n) * params.dt
    ref, y, u, h_true, u_app = (np.zeros(n) for _ in range(5))

    h, integ = params.h0, params.k_out * np.sqrt(params.h0) / params.q_max / pi.ki
    for i in range(n):
        ref[i] = setpoint(t[i])
        measured = h + rng.normal(0.0, params.noise_std)
        y[i] = attack.sensor(i, t[i], measured, y)

        err = ref[i] - y[i]
        u_pi = pi.kp * err + pi.ki * integ
        if 0.0 < u_pi < 1.0:          # conditional integration as anti-windup
            integ += err * params.dt
        u[i] = float(np.clip(u_pi + rng.normal(0.0, watermark_std) if watermark_std else u_pi, 0.0, 1.0))

        u_app[i] = attack.actuator(i, t[i], u[i])
        h_true[i] = h
        h = max(h + params.dt * (params.q_max * u_app[i] - params.k_out * np.sqrt(max(h, 0.0))) / params.area, 0.0)

    return Trace(t, ref, y, u, h_true, u_app, attack, watermark_std, params)
