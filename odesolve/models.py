"""Right hand sides for the physics problems the solver ships with."""
from __future__ import annotations

import math

from .core import G


def projectile(state, k: float = 0.0):
    """Projectile with quadratic air drag. state = [x, y, vx, vy].

    k = 0 gives the vacuum parabola; larger k is stronger drag.
    """
    if k < 0:
        raise ValueError("the drag coefficient must not be negative")
    vx, vy = state[2], state[3]
    speed = math.hypot(vx, vy)
    return [vx, vy, -k * speed * vx, -k * speed * vy - G]


def rc_charge(state, resistance: float, capacitance: float, source: float = 1.0):
    """RC circuit charging: dV/dt = (Vin - V) / (R C)."""
    if resistance <= 0 or capacitance <= 0:
        raise ValueError("resistance and capacitance must be positive")
    return [(source - state[0]) / (resistance * capacitance)]


def spring(state, stiffness: float, damping: float = 0.0, mass: float = 1.0):
    """Damped harmonic oscillator. state = [x, v]."""
    if mass <= 0:
        raise ValueError("mass must be positive")
    if stiffness <= 0:
        raise ValueError("stiffness must be positive")
    x, v = state[0], state[1]
    return [v, (-stiffness * x - damping * v) / mass]


def cooling(state, k: float, ambient: float = 25.0):
    """Newton cooling: dT/dt = -k (T - Tamb)."""
    if k < 0:
        raise ValueError("the cooling constant must not be negative")
    return [-k * (state[0] - ambient)]


def energy_spring(state, stiffness: float, mass: float = 1.0) -> float:
    """Total mechanical energy of the oscillator, 0.5 m v^2 + 0.5 k x^2."""
    x, v = state[0], state[1]
    return 0.5 * mass * v * v + 0.5 * stiffness * x * x


def projectile_range(solution) -> float:
    """Horizontal distance where the height crosses zero, interpolated.

    The last sample above the ground and the first below it are joined
    linearly, which removes the dependence on where a step happens to land.
    """
    prev = None
    for row in solution.y:
        if row[1] < 0:
            if prev is None:
                return 0.0
            x0, y0 = prev[0], prev[1]
            x1, y1 = row[0], row[1]
            if y0 == y1:
                return x1
            return x0 + (x1 - x0) * (y0 / (y0 - y1))
        prev = row
    return prev[0] if prev else 0.0


def projectile_apex(solution):
    """(time, height) of the highest sampled point: time from t, height from y."""
    best_t, best_y = 0.0, -float("inf")
    for t, row in zip(solution.t, solution.y):
        if row[1] > best_y:
            best_y = row[1]
            best_t = t
    return best_t, best_y
