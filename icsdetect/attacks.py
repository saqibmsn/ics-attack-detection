"""Attack models on the sensor and actuator channels of the loop.

Each attack acts between start and end (seconds). sensor() returns the value
the controller will see; actuator() returns the command the pump will run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Attack:
    start: float = 400.0
    end: float = 550.0
    name: str = "attack"

    def active(self, t: float) -> bool:
        return self.start <= t < self.end

    def sensor(self, i: int, t: float, measured: float, history: np.ndarray) -> float:
        return measured

    def actuator(self, i: int, t: float, command: float) -> float:
        return command


@dataclass
class NoAttack(Attack):
    name: str = "none"

    def active(self, t: float) -> bool:
        return False


@dataclass
class SensorBias(Attack):
    """Constant offset on the level reading: the controller drains the tank
    while the operator screen still shows the set point."""

    bias: float = 0.08
    name: str = "sensor bias"

    def sensor(self, i, t, measured, history):
        return measured + self.bias if self.active(t) else measured


@dataclass
class SensorRamp(Attack):
    """Slowly growing offset, designed to stay under fixed alarm limits."""

    rate: float = 0.001  # m/s
    name: str = "stealthy ramp"

    def sensor(self, i, t, measured, history):
        return measured + self.rate * (t - self.start) if self.active(t) else measured


@dataclass
class ActuatorOverride(Attack):
    """The pump runs a forced command regardless of what the PLC sends."""

    forced: float = 0.3
    name: str = "actuator override"

    def actuator(self, i, t, command):
        return self.forced if self.active(t) else command


@dataclass
class Replay(Attack):
    """Stuxnet-style: replay a recording of normal sensor data while
    overriding the pump. Loop data looks normal to anyone watching it."""

    forced: float = 0.3
    dt: float = 0.1
    name: str = "replay + override"

    def sensor(self, i, t, measured, history):
        if not self.active(t):
            return measured
        length = int(round((self.end - self.start) / self.dt))
        start_i = int(round(self.start / self.dt))
        return float(history[start_i - length + (i - start_i)])

    def actuator(self, i, t, command):
        return self.forced if self.active(t) else command


def default_attacks() -> list[Attack]:
    return [SensorBias(), SensorRamp(), ActuatorOverride(), Replay()]
