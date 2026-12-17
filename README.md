<!-- ak-author -->
<p align="center">
  <a href="https://eng-amer-karim.vercel.app"><img src="author.png" width="88" height="88" alt="Eng. Amer Karim"></a><br>
  <a href="https://eng-amer-karim.vercel.app"><b>Eng. Amer Karim</b> — Senior 2027 · One Day or Day One</a>
</p>

---

# Amer Karim ODE Solver

Two Runge-Kutta integrators for the differential equations that show up in the Thanawiya physics
course, plus the models they are usually pointed at: projectile motion with quadratic drag, an RC
circuit charging, a damped spring, and Newton cooling. Pure Python, no dependencies, `g = 9.8 m/s²`.

Built by **Amer Karim**.

- Live page: https://amerkarim114-hab.github.io/Amer-Karim-ODE-Solver/
- Source: https://github.com/amerkarim114-hab/Amer-Karim-ODE-Solver

## What is inside

| Piece | What it does |
|---|---|
| `rk4` | classical fourth order Runge-Kutta, fixed step |
| `rk45` | Dormand-Prince 5(4) with per-step error control, adaptive step, rejected-step count |
| `convergence_order` | measures the order of RK4 by halving the step twice |
| `projectile`, `rc_charge`, `spring`, `cooling` | the right hand sides, each validating its own parameters |
| `energy_spring`, `projectile_range`, `projectile_apex` | derived quantities used by the tests and the page |

## Use

```bash
python -m odesolve --model projectile --speed 20 --angle 45 --t-end 3
```

```
Amer Karim ODE Solver
model projectile   method rk45   t_end 3 s
steps 401   rejected 0   points 402
final state 42.4264 -1.67359 14.1421 -15.2579
apex 10.2041 m at t 1.4400 s
range 40.8163 m
```

`--json` returns the same thing as an object. Exit code `0` on success, `2` on bad input.

| Flag | Meaning |
|---|---|
| `--model` | `projectile`, `rc`, `spring`, `cooling` |
| `--method` | `rk45` (default) or `rk4` |
| `--t-end`, `--h`, `--rtol` | end time, fixed step for RK4, tolerance for RK45 |
| `--speed`, `--angle`, `--drag` | projectile parameters |
| `--resistance`, `--capacitance` | RC parameters |
| `--stiffness`, `--damping`, `--mass` | spring parameters |

## Library

```python
from odesolve import rk45, projectile, projectile_range

sol = rk45(lambda t, y: projectile(y, k=0.01), 0.0, [0, 0, 14.14, 14.14], 6.0, rtol=1e-9)
print(sol.steps, sol.rejected, sol.final, projectile_range(sol))
```

`Solution` holds `t`, `y`, `steps`, `rejected`, `h_min`, `h_max`, `method`, with `final` and
`as_dict()`.

## Tests

`python -m pytest -q` runs 23 tests:

- RK4 against the exact exponential, and its measured order (must land near 4).
- RK45 accuracy at `rtol = 1e-8` in under 60 steps, and looser tolerances taking fewer steps.
- Rejected steps on a stiff start (`y' = -1000y`), with the step range widening.
- Energy drift under `1e-6` for the undamped oscillator over 10 s.
- Projectile in vacuum against `v²sin²θ/2g`, `v sinθ/g` and `v²/g`, then drag shortening the
  range and lowering the apex monotonically.
- RC charging against `1 - e^(-t/τ)`, Newton cooling against `25 + 65e^(-3)`, damped spring losing
  energy.
- Every error path: bad span, zero step, empty state, non-positive tolerance, non-callable right
  hand side, blow-up (`y' = y²`) reported as an error instead of a silent infinity, and each model
  rejecting its own bad parameters.
- A two dimensional coupled system integrated to machine precision at the period.

CI runs the suite on Python 3.10–3.13, checks the projectile against the textbook, checks that the
adaptive solver really rejects steps, checks bad input is refused, and regenerates the demo data.

## The live page

`index.html` reads `demo_data.json`, written by `tools/gen_demo.py` from six real integrations:
vacuum projectile, projectile with drag, RC charging, damped spring, Newton cooling, and a stiff
decay that shows the step controller rejecting and then growing the step. Each card plots the
series the integrator actually produced.

## Limits

- Fixed-step RK4 and adaptive RK45 only: no implicit or stiff-specific integrators, no symplectic
  method, no event detection (the range is interpolated between the last two samples).
- The projectile uses quadratic drag with a constant coefficient, and no lift or wind.
- Error control is local per step; the reported final value is only as good as the tolerance.

## License

MIT, Copyright (c) 2026 Amer Karim. See [LICENSE](LICENSE).
