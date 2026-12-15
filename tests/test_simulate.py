"""Tests for simulate.py. Run with:  pytest"""

import csv
import json
import math

import pytest

import simulate

# A typical underdamped system (damping ratio zeta = 0.05).
BASE = {"m": 1.0, "c": 0.1, "k": 1.0, "x0": 1.0, "v0": 0.0, "dt": 0.01, "t_end": 20.0}


def analytical_underdamped(t, m, c, k, x0, v0):
    """Exact solution x(t) of m x'' + c x' + k x = 0 for zeta < 1."""
    omega0 = math.sqrt(k / m)              # natural frequency
    zeta = c / (2.0 * math.sqrt(k * m))    # damping ratio
    omega_d = omega0 * math.sqrt(1.0 - zeta**2)  # damped frequency
    a = x0
    b = (v0 + zeta * omega0 * x0) / omega_d
    return math.exp(-zeta * omega0 * t) * (a * math.cos(omega_d * t) + b * math.sin(omega_d * t))


def run(**changes):
    params = simulate.validate_params({**BASE, **changes})
    return simulate.simulate(params)


@pytest.mark.parametrize(
    "changes",
    [
        {},                                   # default case
        {"x0": 0.0, "v0": 2.0},               # start from rest position with speed
        {"m": 2.0, "c": 1.0, "k": 8.0, "dt": 0.005},  # different parameters
    ],
)
def test_matches_analytical_solution(changes):
    p = {**BASE, **changes}
    rows = run(**changes)
    max_error = max(
        abs(x - analytical_underdamped(t, p["m"], p["c"], p["k"], p["x0"], p["v0"]))
        for t, x, _, _ in rows
    )
    assert max_error < 1e-6


def test_energy_never_increases():
    rows = run()
    energies = [row[3] for row in rows]
    for before, after in zip(energies, energies[1:]):
        # tiny tolerance for floating-point rounding
        assert after <= before + 1e-12


def test_energy_almost_constant_without_damping():
    rows = run(c=0.0)
    e0 = rows[0][3]
    assert abs(rows[-1][3] - e0) / e0 < 1e-6


def test_ends_exactly_at_t_end_when_not_a_multiple_of_dt():
    rows = run(dt=0.03, t_end=1.0)
    assert rows[-1][0] == pytest.approx(1.0)
    times = [row[0] for row in rows]
    assert times == sorted(times)


def test_number_of_rows():
    rows = run(dt=0.1, t_end=10.0)
    assert len(rows) == 101  # 100 steps + initial state


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"m": 0}, "'m' must be > 0"),
        ({"k": -1}, "'k' must be > 0"),
        ({"c": -0.1}, "'c' must be >= 0"),
        ({"dt": 0}, "'dt' must be > 0"),
        ({"t_end": -5}, "'t_end' must be > 0"),
        ({"dt": 30.0}, "must not be larger"),
        ({"dt": 1.0}, "Time step too large"),
        ({"m": "heavy"}, "must be a number"),
        ({"m": True}, "must be a number"),
        ({"m": float("nan")}, "must be finite"),
        ({"extra": 1}, "Unknown parameter"),
    ],
)
def test_invalid_input_is_rejected(changes, message):
    with pytest.raises(simulate.InputError, match=message):
        simulate.validate_params({**BASE, **changes})


def test_missing_parameter():
    data = dict(BASE)
    del data["k"]
    with pytest.raises(simulate.InputError, match="Missing parameter"):
        simulate.validate_params(data)


def test_command_line_writes_files(tmp_path):
    input_file = tmp_path / "input.json"
    input_file.write_text(json.dumps(BASE))
    out_dir = tmp_path / "out"

    assert simulate.main(["--input", str(input_file), "--output-dir", str(out_dir)]) == 0

    with open(out_dir / "output.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["t", "x", "v", "energy"]
    assert len(rows) == 2001 + 1  # header + 2001 data rows
    assert (out_dir / "plot.png").stat().st_size > 0


def test_command_line_bad_file_returns_error(tmp_path, capsys):
    code = simulate.main(["--input", str(tmp_path / "nope.json"), "--output-dir", str(tmp_path)])
    assert code == 1
    assert "Input file not found" in capsys.readouterr().err
