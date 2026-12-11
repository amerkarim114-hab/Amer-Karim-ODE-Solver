#!/usr/bin/env python3
"""Builds demo_data.json for the live page by running the real integrators."""
import json
import math
import pathlib
import sys
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odesolve import (G, cooling, energy_spring, projectile, projectile_apex,  # noqa: E402
                      projectile_range, rc_charge, rk4, rk45, spring)


def series(sol, pick, limit=90):
    t, y = sol.t, sol.y
    step = max(1, len(t) // limit)
    xs = t[::step]
    ys = [pick(row) for row in y[::step]]
    if xs[-1] != t[-1]:
        xs.append(t[-1])
        ys.append(pick(y[-1]))
    return {"t": [round(v, 6) for v in xs], "y": [round(v, 6) for v in ys]}


def main():
    cases = []

    speed, angle = 20.0, math.radians(45)
    y0 = [0.0, 0.0, speed * math.cos(angle), speed * math.sin(angle)]
    sol = rk45(lambda t, y: projectile(y, 0.0), 0.0, y0, 3.0, rtol=1e-10, h_max=0.0075)
    cases.append({
        "name": "Projectile, no drag",
        "arabic": "حركة مقذوف بدون مقاومة هواء",
        "note": "20 m/s at 45 degrees. The integrator has to reproduce the textbook "
                f"apex {speed**2*0.5/(2*G):.3f} m and range {speed**2/G:.3f} m, and it does.",
        "series": series(sol, lambda r: r[1]),
        "y_label": "height (m)",
        "summary": {
            "method": sol.method, "steps": sol.steps, "rejected": sol.rejected,
            "apex_m": round(projectile_apex(sol)[1], 4),
            "apex_t": round(projectile_apex(sol)[0], 4),
            "range_m": round(projectile_range(sol), 4),
        },
    })

    sol = rk45(lambda t, y: projectile(y, 0.01), 0.0, y0, 6.0, rtol=1e-9, h_max=0.01)
    cases.append({
        "name": "Projectile with drag",
        "arabic": "مقذوف مع مقاومة الهواء",
        "note": "Same launch with quadratic drag k = 0.01. The flight is shorter and lower, "
                "and the descent is no longer symmetric.",
        "series": series(sol, lambda r: r[1]),
        "y_label": "height (m)",
        "summary": {
            "method": sol.method, "steps": sol.steps, "rejected": sol.rejected,
            "range_m": round(projectile_range(sol), 4),
            "apex_m": round(projectile_apex(sol)[1], 4),
        },
    })

    r, c = 1000.0, 1e-3
    sol = rk45(lambda t, y: rc_charge(y, r, c), 0.0, [0.0], 0.01, rtol=1e-10, h_max=0.0002)
    cases.append({
        "name": "RC charging",
        "arabic": "شحن مكثف في دائرة RC",
        "note": f"R = {r:.0f} ohm, C = {c*1000:.0f} mF, so tau = {r*c*1000:.0f} ms. "
                "One time constant must reach 63.2 percent of the source.",
        "series": series(sol, lambda row: row[0]),
        "y_label": "voltage (V)",
        "summary": {
            "method": sol.method, "steps": sol.steps, "rejected": sol.rejected,
            "tau_ms": round(r * c * 1000, 2),
            "v_at_tau": round(1 - math.exp(-1), 4),
            "final_v": round(sol.final[0], 5),
        },
    })

    k, damp, m = 10.0, 0.5, 2.0
    sol = rk45(lambda t, y: spring(y, k, damp, m), 0.0, [1.0, 0.0], 12.0, rtol=1e-9)
    energies = [energy_spring(row, k, m) for row in sol.y]
    cases.append({
        "name": "Damped spring",
        "arabic": "نابض مخمد",
        "note": f"k = {k:g} N/m, c = {damp:g} N s/m, m = {m:g} kg. The envelope decays and the "
                "mechanical energy falls with it, which is the check that damping is real.",
        "series": series(sol, lambda row: row[0]),
        "y_label": "displacement (m)",
        "summary": {
            "method": sol.method, "steps": sol.steps, "rejected": sol.rejected,
            "energy_start": round(energies[0], 5),
            "energy_end": round(energies[-1], 5),
        },
    })

    sol = rk45(lambda t, y: cooling(y, 0.1, 25.0), 0.0, [90.0], 40.0, rtol=1e-10)
    cases.append({
        "name": "Newton cooling",
        "arabic": "تبريد نيوتن",
        "note": "A 90 C body in a 25 C room with k = 0.1 per second. The curve has to land on "
                "the analytic 25 + 65 e^(-3) after 30 s.",
        "series": series(sol, lambda row: row[0]),
        "y_label": "temperature (C)",
        "summary": {
            "method": sol.method, "steps": sol.steps, "rejected": sol.rejected,
            "final_c": round(sol.final[0], 4),
            "analytic_c": round(25 + 65 * math.exp(-3.0), 4),
        },
    })

    sol = rk45(lambda t, y: [-1000.0 * y[0]], 0.0, [1.0], 0.5, rtol=1e-6)
    cases.append({
        "name": "Fast decay, adaptive steps",
        "arabic": "تحلل سريع وخطوات متكيفة",
        "note": "y' = -1000 y. The step controller rejects its first attempts, then grows the "
                "step as the solution flattens: that is the whole point of RK45.",
        "series": series(sol, lambda row: row[0]),
        "y_label": "y",
        "summary": {
            "method": sol.method, "steps": sol.steps, "rejected": sol.rejected,
            "final": sol.final[0],
            "h_min": sol.h_min, "h_max": sol.h_max,
        },
    })

    payload = {
        "project": "Amer Karim ODE Solver",
        "generated_by": "tools/gen_demo.py",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source": "odesolve.core.rk4 / rk45 (Python)",
        "g": G,
        "cases": cases,
    }
    out = ROOT / "demo_data.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.name}: {len(cases)} cases")


if __name__ == "__main__":
    main()
