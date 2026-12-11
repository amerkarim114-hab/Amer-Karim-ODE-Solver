"""Amer Karim ODE Solver - Runge-Kutta integrators for physics problems.

MIT License, Copyright (c) 2026 Amer Karim.
"""
from .core import G, OdeError, Solution, convergence_order, rk4, rk45
from .models import (
    cooling,
    energy_spring,
    projectile,
    projectile_apex,
    projectile_range,
    rc_charge,
    spring,
)

__all__ = [
    "G", "OdeError", "Solution", "convergence_order", "rk4", "rk45",
    "cooling", "energy_spring", "projectile", "projectile_apex",
    "projectile_range", "rc_charge", "spring",
]
__version__ = "1.0.0"
