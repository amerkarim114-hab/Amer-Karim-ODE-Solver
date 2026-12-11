"""Tests for the command line interface."""
import json
import subprocess
import sys

import pytest


def run(*args):
    return subprocess.run([sys.executable, "-m", "odesolve", *args],
                          capture_output=True, text=True, check=False)


def test_projectile_json_matches_theory():
    proc = run("--model", "projectile", "--speed", "20", "--angle", "45",
               "--t-end", "3", "--json")
    assert proc.returncode == 0, proc.stderr
    d = json.loads(proc.stdout)
    assert d["status"] == "ok" and d["g"] == 9.8
    assert d["apex"]["y"] == pytest.approx(400 * 0.5 / (2 * 9.8), abs=1e-2)
    assert d["range"] == pytest.approx(400 / 9.8, abs=1e-2)


def test_rk4_method_is_selectable():
    proc = run("--model", "rc", "--method", "rk4", "--h", "1e-4", "--t-end", "0.01", "--json")
    assert proc.returncode == 0, proc.stderr
    d = json.loads(proc.stdout)
    assert d["method"] == "rk4"
    assert d["points"] > 50


def test_spring_reports_energy_drift():
    proc = run("--model", "spring", "--stiffness", "10", "--t-end", "5", "--json")
    d = json.loads(proc.stdout)
    assert d["energy_drift"] < 1e-5


def test_text_output_names_the_project():
    proc = run("--model", "cooling", "--t-end", "1")
    assert proc.returncode == 0
    assert "Amer Karim ODE Solver" in proc.stdout
    assert "final state" in proc.stdout


def test_bad_model_exits_nonzero():
    proc = run("--model", "nope")
    assert proc.returncode != 0


def test_impossible_time_span_exits_two_with_json():
    proc = run("--model", "cooling", "--t-end", "-1", "--json")
    assert proc.returncode == 2
    d = json.loads(proc.stdout)
    assert d["status"] == "error"
    assert "t_end" in d["message"]
