"""Command line interface for Amer Karim ODE Solver."""
from __future__ import annotations

import argparse
import json
import math
import sys

from .core import G, OdeError, rk4, rk45
from .models import (cooling, energy_spring, projectile, projectile_apex,
                     projectile_range, rc_charge, spring)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="odesolve",
        description="Amer Karim ODE Solver - RK4 and adaptive RK45",
    )
    p.add_argument("--model", required=True,
                   choices=["projectile", "rc", "spring", "cooling"])
    p.add_argument("--t-end", type=float, default=2.0, help="end time, s")
    p.add_argument("--h", type=float, default=0.01, help="fixed step for rk4, s")
    p.add_argument("--rtol", type=float, default=1e-8, help="relative tolerance for rk45")
    p.add_argument("--method", default="rk45", choices=["rk4", "rk45"])
    p.add_argument("--speed", type=float, default=20.0, help="projectile speed, m/s")
    p.add_argument("--angle", type=float, default=45.0, help="launch angle, degrees")
    p.add_argument("--drag", type=float, default=0.0, help="quadratic drag coefficient")
    p.add_argument("--resistance", type=float, default=1000.0, help="R, ohm")
    p.add_argument("--capacitance", type=float, default=1e-3, help="C, farad")
    p.add_argument("--stiffness", type=float, default=10.0, help="k, N/m")
    p.add_argument("--damping", type=float, default=0.0, help="c, N s/m")
    p.add_argument("--mass", type=float, default=1.0, help="m, kg")
    p.add_argument("--json", action="store_true", help="machine readable output")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.model == "projectile":
            a = math.radians(args.angle)
            y0 = [0.0, 0.0, args.speed * math.cos(a), args.speed * math.sin(a)]
            f = lambda t, y: projectile(y, args.drag)  # noqa: E731
            extra = {}
        elif args.model == "rc":
            y0 = [0.0]
            f = lambda t, y: rc_charge(y, args.resistance, args.capacitance)  # noqa: E731
            extra = {"tau": args.resistance * args.capacitance}
        elif args.model == "spring":
            y0 = [1.0, 0.0]
            f = lambda t, y: spring(y, args.stiffness, args.damping, args.mass)  # noqa: E731
            extra = {"energy0": energy_spring(y0, args.stiffness, args.mass)}
        else:
            y0 = [90.0]
            f = lambda t, y: cooling(y, 0.1)  # noqa: E731
            extra = {}
        if args.method == "rk4":
            sol = rk4(f, 0.0, y0, args.t_end, args.h)
        elif args.model == "projectile":
            # A parabola is integrated exactly by a 5th order method, so the
            # adaptive step would jump over the apex. Cap the step so the
            # trajectory is sampled finely enough to report apex and range.
            sol = rk45(f, 0.0, y0, args.t_end, rtol=args.rtol,
                       h_max=max(args.t_end / 400.0, 1e-4))
        else:
            sol = rk45(f, 0.0, y0, args.t_end, rtol=args.rtol)
    except (OdeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.json:
            print(json.dumps({"status": "error", "message": str(exc)}))
        return 2

    payload = {"status": "ok", "g": G, "model": args.model, **sol.as_dict(), **extra}
    if args.model == "projectile":
        t_apex, y_apex = projectile_apex(sol)
        payload["apex"] = {"t": t_apex, "y": y_apex}
        payload["range"] = projectile_range(sol)
    if args.model == "spring":
        energies = [energy_spring(y, args.stiffness, args.mass) for y in sol.y]
        payload["energy_drift"] = max(energies) - min(energies)

    if args.json:
        print(json.dumps(payload))
        return 0
    print("Amer Karim ODE Solver")
    print(f"model {args.model}   method {sol.method}   t_end {args.t_end:g} s")
    print(f"steps {sol.steps}   rejected {sol.rejected}   points {len(sol.t)}")
    print("final state " + " ".join("%.6g" % v for v in sol.final))
    if args.model == "projectile":
        print(f"apex {payload['apex']['y']:.4f} m at t {payload['apex']['t']:.4f} s")
        print(f"range {payload['range']:.4f} m")
    if args.model == "spring":
        print(f"energy drift {payload['energy_drift']:.3e} J")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
