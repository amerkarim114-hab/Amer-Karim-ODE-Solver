"""Tests for the integrators and the physics models."""
import math

import pytest

from odesolve import (G, OdeError, cooling, convergence_order, energy_spring,
                      projectile, projectile_apex, projectile_range, rc_charge,
                      rk4, rk45, spring)


def test_gravity_is_the_curriculum_value():
    assert G == 9.8


def decay(t, y):
    return [-y[0]]


def exact_decay(t):
    return [math.exp(-t)]


def test_rk4_matches_the_exponential():
    sol = rk4(decay, 0.0, [1.0], 2.0, 0.01)
    assert sol.steps == 200
    assert abs(sol.final[0] - math.exp(-2.0)) < 1e-9
    assert sol.t[0] == 0.0 and abs(sol.t[-1] - 2.0) < 1e-12


def test_rk4_is_fourth_order():
    o1, o2 = convergence_order(decay, exact_decay, 0.0, [1.0], 2.0, 0.2)
    assert 3.7 < o1 < 4.4
    assert 3.7 < o2 < 4.4


def test_rk45_is_accurate_and_cheap():
    sol = rk45(decay, 0.0, [1.0], 2.0, rtol=1e-8, atol=1e-10)
    assert abs(sol.final[0] - math.exp(-2.0)) < 1e-7
    assert sol.steps < 60
    assert sol.method == "rk45"


def test_rk45_looser_tolerance_takes_fewer_steps():
    tight = rk45(decay, 0.0, [1.0], 2.0, rtol=1e-10)
    loose = rk45(decay, 0.0, [1.0], 2.0, rtol=1e-4)
    assert loose.steps < tight.steps
    assert abs(loose.final[0] - math.exp(-2.0)) < 1e-3


def test_rk45_rejects_steps_on_a_stiff_start():
    sol = rk45(lambda t, y: [-1000.0 * y[0]], 0.0, [1.0], 0.5, rtol=1e-6)
    assert sol.steps > 0
    assert sol.rejected > 0          # the first steps are rejected and retried
    assert sol.h_min < sol.h_max
    assert sol.final[0] < 1e-9       # decays by e^-500, so it must be tiny


def test_rk45_energy_drift_on_the_oscillator():
    k = 10.0
    sol = rk45(lambda t, y: spring(y, k), 0.0, [1.0, 0.0], 10.0, rtol=1e-9)
    energies = [energy_spring(y, k) for y in sol.y]
    assert max(energies) - min(energies) < 1e-6
    assert abs(energies[0] - 5.0) < 1e-12


def test_projectile_without_drag_matches_the_textbook():
    speed, angle = 20.0, math.radians(45)
    y0 = [0.0, 0.0, speed * math.cos(angle), speed * math.sin(angle)]
    sol = rk45(lambda t, y: projectile(y, 0.0), 0.0, y0, 3.0,
               rtol=1e-10, h_max=3.0 / 400)
    t_apex, y_apex = projectile_apex(sol)
    assert y_apex == pytest.approx(speed ** 2 * math.sin(angle) ** 2 / (2 * G), abs=1e-3)
    assert t_apex == pytest.approx(speed * math.sin(angle) / G, abs=1e-2)
    assert projectile_range(sol) == pytest.approx(speed ** 2 / G, abs=1e-3)


def test_drag_shortens_the_flight_and_lowers_the_apex():
    speed, angle = 20.0, math.radians(45)
    y0 = [0.0, 0.0, speed * math.cos(angle), speed * math.sin(angle)]
    ranges, apexes = [], []
    for k in (0.0, 0.005, 0.02):
        sol = rk45(lambda t, y: projectile(y, k), 0.0, y0, 6.0, rtol=1e-9, h_max=0.01)
        ranges.append(projectile_range(sol))
        apexes.append(projectile_apex(sol)[1])
    assert ranges[0] > ranges[1] > ranges[2]
    assert apexes[0] > apexes[1] > apexes[2]


def test_rc_charging_matches_the_analytic_solution():
    r, c = 1000.0, 1e-3
    sol = rk45(lambda t, y: rc_charge(y, r, c), 0.0, [0.0], 0.02, rtol=1e-10)
    tau = r * c
    assert sol.final[0] == pytest.approx(1 - math.exp(-0.02 / tau), abs=1e-8)


def test_newton_cooling_matches_the_analytic_solution():
    sol = rk45(lambda t, y: cooling(y, 0.1, 25.0), 0.0, [90.0], 30.0, rtol=1e-10)
    assert sol.final[0] == pytest.approx(25.0 + 65.0 * math.exp(-3.0), abs=1e-6)


def test_damped_spring_loses_energy():
    k, c, m = 10.0, 0.5, 2.0
    sol = rk45(lambda t, y: spring(y, k, c, m), 0.0, [1.0, 0.0], 20.0, rtol=1e-9)
    e0 = energy_spring(sol.y[0], k, m)
    e1 = energy_spring(sol.final, k, m)
    assert e1 < e0
    assert e1 > 0


def test_integrator_rejects_bad_input():
    with pytest.raises(OdeError):
        rk4(decay, 0.0, [1.0], 0.0, 0.1)
    with pytest.raises(OdeError):
        rk4(decay, 0.0, [1.0], 1.0, 0.0)
    with pytest.raises(OdeError):
        rk4(decay, 0.0, [], 1.0, 0.1)
    with pytest.raises(OdeError):
        rk45(decay, 0.0, [1.0], 1.0, rtol=0.0)
    with pytest.raises(OdeError):
        rk45(decay, 0.0, [1.0], 1.0, rtol=1e-6, h0=-1.0)
    with pytest.raises(OdeError):
        rk4("not callable", 0.0, [1.0], 1.0, 0.1)


def test_blow_up_is_reported_not_hidden():
    with pytest.raises(OdeError):
        rk4(lambda t, y: [y[0] ** 2], 0.0, [1.0], 2.0, 0.1)


def test_model_parameter_checks():
    with pytest.raises(ValueError):
        projectile([0, 0, 1, 1], -1.0)
    with pytest.raises(ValueError):
        rc_charge([0.0], 0.0, 1e-3)
    with pytest.raises(ValueError):
        rc_charge([0.0], 1000.0, 0.0)
    with pytest.raises(ValueError):
        spring([1.0, 0.0], 0.0)
    with pytest.raises(ValueError):
        spring([1.0, 0.0], 10.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        cooling([20.0], -0.1)


def test_solution_as_dict():
    sol = rk4(decay, 0.0, [1.0], 1.0, 0.1)
    d = sol.as_dict()
    assert d["method"] == "rk4"
    assert d["points"] == len(sol.t)
    assert d["duration"] == pytest.approx(1.0)
    assert d["final"] == sol.final


def test_two_dimensional_system():
    def f(t, y):
        return [y[1], -y[0], y[3], -4.0 * y[2]]

    sol = rk45(f, 0.0, [1.0, 0.0, 0.0, 1.0], 2 * math.pi, rtol=1e-10)
    assert sol.final[0] == pytest.approx(1.0, abs=1e-6)
    assert sol.final[2] == pytest.approx(0.0, abs=1e-6)
