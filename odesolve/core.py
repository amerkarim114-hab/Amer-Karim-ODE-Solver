"""ODE integrators: classical RK4 and adaptive Dormand-Prince RK45.

Amer Karim, MIT License, 2026. Gravitational acceleration is 9.8 m/s^2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

G = 9.8


class OdeError(ValueError):
    """Raised for inputs that cannot be integrated."""


Vector = list


@dataclass
class Solution:
    """Result of one integration."""

    t: list
    y: list
    steps: int = 0
    rejected: int = 0
    method: str = ""
    h_min: float = 0.0
    h_max: float = 0.0

    @property
    def final(self) -> list:
        return list(self.y[-1]) if self.y else []

    @property
    def duration(self) -> float:
        return self.t[-1] - self.t[0] if self.t else 0.0

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "steps": self.steps,
            "rejected": self.rejected,
            "points": len(self.t),
            "h_min": self.h_min,
            "h_max": self.h_max,
            "final": self.final,
            "duration": self.duration,
        }


def _check(f: Callable, t0: float, y0: Sequence[float], t_end: float, h: float) -> list:
    if not callable(f):
        raise OdeError("the right hand side must be callable")
    if not y0:
        raise OdeError("the initial state must not be empty")
    if not math.isfinite(t0) or not math.isfinite(t_end):
        raise OdeError("times must be finite")
    if t_end <= t0:
        raise OdeError("t_end must be greater than t0")
    if not (h > 0):
        raise OdeError("the step must be positive")
    return [float(v) for v in y0]


def rk4(f: Callable[[float, Sequence[float]], Sequence[float]], t0: float,
        y0: Sequence[float], t_end: float, h: float) -> Solution:
    """Classical fourth order Runge-Kutta with a fixed step."""
    y = _check(f, t0, y0, t_end, h)
    t = float(t0)
    sol = Solution(t=[t], y=[list(y)], method="rk4", h_min=h, h_max=h)
    while t < t_end - 1e-15:
        step = min(h, t_end - t)
        try:
            k1 = list(f(t, y))
            k2 = list(f(t + step / 2, [yi + step / 2 * ki for yi, ki in zip(y, k1)]))
            k3 = list(f(t + step / 2, [yi + step / 2 * ki for yi, ki in zip(y, k2)]))
            k4 = list(f(t + step, [yi + step * ki for yi, ki in zip(y, k3)]))
            y = [yi + step / 6 * (a + 2 * b + 2 * c + d)
                 for yi, a, b, c, d in zip(y, k1, k2, k3, k4)]
        except OverflowError:
            raise OdeError("the solution overflowed; the problem may blow up") from None
        if not all(math.isfinite(v) for v in y):
            raise OdeError("the solution left the finite range")
        t += step
        sol.t.append(t)
        sol.y.append(list(y))
        sol.steps += 1
    return sol


# Dormand-Prince 5(4) coefficients
_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_B5 = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
_B4 = (5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40)


def rk45(f: Callable[[float, Sequence[float]], Sequence[float]], t0: float,
         y0: Sequence[float], t_end: float, *, rtol: float = 1e-8,
         atol: float = 1e-10, h0: float | None = None,
         h_max: float | None = None, max_steps: int = 200000) -> Solution:
    """Adaptive Dormand-Prince RK45 with a local error test per step."""
    y = _check(f, t0, y0, t_end, 1e-6)
    if not (rtol > 0) or not (atol > 0):
        raise OdeError("tolerances must be positive")
    span = float(t_end) - float(t0)
    h = h0 if h0 else span / 100.0
    if h <= 0:
        raise OdeError("the initial step must be positive")
    h = min(h, span)
    h_cap = h_max if h_max else span
    t = float(t0)
    sol = Solution(t=[t], y=[list(y)], method="rk45", h_min=h, h_max=h)
    while t < t_end - 1e-15:
        h = min(h, h_cap, t_end - t)
        # k[0] is f(t, y); each further stage is built from the k values.
        try:
            stages = [list(f(t, y))]
            for i in range(1, 7):
                yi = list(y)
                for j, a in enumerate(_A[i]):
                    if a == 0.0:
                        continue
                    for m in range(len(y)):
                        yi[m] += h * a * stages[j][m]
                stages.append(list(f(t + _C[i] * h, yi)))
        except OverflowError:
            raise OdeError("the solution overflowed; the problem may blow up") from None
        n = len(y)
        y5 = [y[k] + h * sum(_B5[i] * stages[i][k] for i in range(7)) for k in range(n)]
        y4 = [y[k] + h * sum(_B4[i] * stages[i][k] for i in range(7)) for k in range(n)]
        scale = [atol + rtol * max(abs(a), abs(b)) for a, b in zip(y5, y)]
        err = max((abs(a - b) / s) for a, b, s in zip(y5, y4, scale)) if y else 0.0
        if not math.isfinite(err):
            raise OdeError("the error estimate is not finite")
        if err <= 1.0:
            t = t + h if t + h < t_end else t_end
            y = y5
            sol.t.append(t)
            sol.y.append(list(y))
            sol.steps += 1
            sol.h_min = min(sol.h_min, h)
            sol.h_max = max(sol.h_max, h)
            factor = 5.0 if err == 0.0 else min(5.0, max(0.2, 0.9 * err ** -0.2))
            h *= factor
        else:
            sol.rejected += 1
            h *= max(0.1, 0.9 * err ** -0.2)
            if h < 1e-14 * max(1.0, abs(t)):
                raise OdeError("the step size collapsed; the problem may be singular")
        if sol.steps > max_steps:
            raise OdeError("too many steps")
    return sol


def convergence_order(f: Callable, exact: Callable, t0: float, y0: Sequence[float],
                      t_end: float, h: float) -> tuple:
    """Measured order of RK4 by halving the step twice."""
    e1 = _global_error(rk4(f, t0, y0, t_end, h), exact)
    e2 = _global_error(rk4(f, t0, y0, t_end, h / 2), exact)
    e3 = _global_error(rk4(f, t0, y0, t_end, h / 4), exact)
    if e1 == 0 or e2 == 0 or e3 == 0:
        return float("inf")
    return math.log2(e1 / e2), math.log2(e2 / e3)


def _global_error(sol: Solution, exact: Callable) -> float:
    worst = 0.0
    for t, y in zip(sol.t, sol.y):
        want = exact(t)
        worst = max(worst, max(abs(a - b) for a, b in zip(y, want)))
    return worst
