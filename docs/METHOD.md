# Method

## RK4

For `y' = f(t, y)` with step `h`:

```
k1 = f(t, y)
k2 = f(t + h/2, y + h k1/2)
k3 = f(t + h/2, y + h k2/2)
k4 = f(t + h,   y + h k3)
y(t+h) = y + h (k1 + 2k2 + 2k3 + k4)/6
```

Fourth order: halving the step divides the global error by about 16. The test suite measures this
instead of trusting the textbook: `convergence_order` integrates the same problem at `h`, `h/2` and
`h/4` and reports `log2(e1/e2)` and `log2(e2/e3)`, which must land between 3.7 and 4.4.

## RK45 (Dormand-Prince)

Seven stages, two solutions of different order from the same stages:

```
y5 = y + h Σ b5_i k_i      (fifth order)
y4 = y + h Σ b4_i k_i      (fourth order)
err = max_i |y5_i - y4_i| / (atol + rtol max(|y5_i|, |y_i|))
```

A step is accepted when `err <= 1`, and the next step is scaled by `0.9 err^(-1/5)`, clamped to
`[0.2, 5]`. A rejected step is retried at the smaller size and counted, so the run reports how much
work the controller did. If the step collapses below `1e-14` the solver raises instead of grinding.

Note the first stage is `k1 = f(t, y)`; an earlier version of this code stored the state where `k1`
belonged, which is invisible for `y' = y` and wrong for everything else. The test
`test_rk45_is_accurate_and_cheap` and the measured-order check are what caught it.

## Sampling versus accuracy

A parabola is integrated exactly by a fifth order method, so the adaptive step happily jumps over
the apex. The CLI therefore caps the step for the projectile model (`h_max = t_end/400`) so the
trajectory is sampled finely enough to report an apex and a range. That cap changes where the
answer is *sampled*, not how accurate it is: the range is found by interpolating the crossing of
`y = 0` between the last two samples, which reproduces `v²/g` to `1e-3 m`.

## Models

```
projectile:  x' = vx,  y' = vy,  vx' = -k |v| vx,  vy' = -k |v| vy - g      g = 9.8
RC:          V' = (Vin - V) / (R C)
spring:      x' = v,   v' = (-k x - c v) / m
cooling:     T' = -k (T - Tamb)
```

Each model validates its own parameters (positive `R`, `C`, `m`, `k`, non-negative drag and cooling
constants) and raises `ValueError` otherwise, so a nonsense call cannot produce a smooth-looking
curve.

## Energy check

For the undamped oscillator the solver reports `0.5 m v² + 0.5 k x²`. Over 10 s at `rtol = 1e-9` the
spread of that energy must stay under `1e-6 J`; a drifting energy would mean the step control is
lying about its own accuracy.
