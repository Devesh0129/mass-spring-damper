"""Mass-spring-damper simulation.

Solves the free (unforced) damped oscillator

    m * x'' + c * x' + k * x = 0

with the classical 4th-order Runge-Kutta method (RK4) and writes the
result to a CSV file and a PNG plot.

Usage:
    python simulate.py --input input.json --output-dir out/
"""

import argparse
import csv
import json
import math
import os
import sys

# Matplotlib is only needed for the plot. The "Agg" backend draws to a file
# and does not need a screen, so it also works inside Docker.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)

REQUIRED_KEYS = ("m", "c", "k", "x0", "v0", "dt", "t_end")

# RK4 is only stable if |lambda| * dt is below about 2.8, where lambda are
# the eigenvalues of the system (see fastest_rate below). We use a much
# smaller limit so that the result is also *accurate*, not just stable.
MAX_RATE_DT = 0.5


class InputError(ValueError):
    """Raised when the input parameters are invalid."""


def load_params(path):
    """Read the parameters from a JSON file and return them as a dict."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise InputError(f"Input file not found: {path}")
    except json.JSONDecodeError as err:
        raise InputError(f"Input file is not valid JSON: {err}")

    if not isinstance(data, dict):
        raise InputError("Input JSON must be an object like {\"m\": 1.0, ...}")
    return data


def validate_params(data):
    """Check that all parameters exist and make physical sense.

    Returns a new dict with every value converted to float.
    """
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise InputError(f"Missing parameter(s): {', '.join(missing)}")

    unknown = [key for key in data if key not in REQUIRED_KEYS]
    if unknown:
        raise InputError(f"Unknown parameter(s): {', '.join(unknown)}")

    params = {}
    for key in REQUIRED_KEYS:
        value = data[key]
        # bool is a subclass of int in Python, so reject it explicitly.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InputError(f"Parameter '{key}' must be a number, got {value!r}")
        try:
            # Very large integers (e.g. 10**400) cannot become a float.
            number = float(value)
        except OverflowError:
            raise InputError(f"Parameter '{key}' is too large")
        if not math.isfinite(number):
            raise InputError(f"Parameter '{key}' must be finite, got {value!r}")
        params[key] = number

    if params["m"] <= 0:
        raise InputError("Mass 'm' must be > 0")
    if params["k"] <= 0:
        raise InputError("Spring stiffness 'k' must be > 0")
    if params["c"] < 0:
        raise InputError("Damping 'c' must be >= 0")
    if params["dt"] <= 0:
        raise InputError("Time step 'dt' must be > 0")
    if params["t_end"] <= 0:
        raise InputError("End time 't_end' must be > 0")
    if params["dt"] > params["t_end"]:
        raise InputError("Time step 'dt' must not be larger than 't_end'")

    rate = fastest_rate(params["m"], params["c"], params["k"])
    if rate * params["dt"] > MAX_RATE_DT:
        raise InputError(
            f"Time step too large for an accurate result: |lambda|*dt = "
            f"{rate * params['dt']:.3f} > {MAX_RATE_DT}. "
            f"Use dt <= {MAX_RATE_DT / rate:.4g}"
        )
    return params


def fastest_rate(m, c, k):
    """Largest |lambda| of the system m*x'' + c*x' + k*x = 0.

    The eigenvalues are lambda = (-c +- sqrt(c^2 - 4*m*k)) / (2*m).
    - Underdamped (c^2 < 4mk): both are complex with |lambda| = sqrt(k/m).
    - Overdamped (c^2 > 4mk): both are real; the "fast" one has
      |lambda| = (c + sqrt(c^2 - 4*m*k)) / (2*m), which can be much larger
      than sqrt(k/m) when the damping is strong.
    The time step must resolve the fastest one, otherwise RK4 blows up.
    """
    discriminant = c * c - 4.0 * m * k
    if discriminant <= 0:
        return math.sqrt(k / m)
    return (c + math.sqrt(discriminant)) / (2.0 * m)


def acceleration(x, v, m, c, k):
    """x'' from the equation of motion: x'' = -(c*v + k*x) / m."""
    return -(c * v + k * x) / m


def rk4_step(x, v, dt, m, c, k):
    """Advance position x and velocity v by one RK4 step of size dt."""
    # Each k?x is a slope for x (= velocity), each k?v a slope for v (= acceleration).
    k1x, k1v = v, acceleration(x, v, m, c, k)
    k2x, k2v = v + 0.5 * dt * k1v, acceleration(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v, m, c, k)
    k3x, k3v = v + 0.5 * dt * k2v, acceleration(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v, m, c, k)
    k4x, k4v = v + dt * k3v, acceleration(x + dt * k3x, v + dt * k3v, m, c, k)

    x_new = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
    v_new = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return x_new, v_new


def energy(x, v, m, k):
    """Total mechanical energy: kinetic + potential."""
    return 0.5 * m * v * v + 0.5 * k * x * x


def simulate(params):
    """Run the simulation and return a list of rows (t, x, v, energy).

    If t_end is not a multiple of dt, the last step is shortened so that
    the simulation ends exactly at t_end.
    """
    m, c, k = params["m"], params["c"], params["k"]
    dt, t_end = params["dt"], params["t_end"]
    x, v, t = params["x0"], params["v0"], 0.0

    # Number of steps; the small tolerance avoids an extra tiny step
    # caused by floating-point rounding (e.g. 10 / 0.1 = 99.99999...).
    n_steps = math.ceil(t_end / dt - 1e-9)

    rows = [(t, x, v, energy(x, v, m, k))]
    for i in range(1, n_steps + 1):
        step = min(dt, t_end - t)
        x, v = rk4_step(x, v, step, m, c, k)
        # Compute t from the step index to avoid adding up rounding errors.
        t = t_end if i == n_steps else i * dt
        rows.append((t, x, v, energy(x, v, m, k)))
    return rows


def write_csv(rows, path):
    """Write the simulation rows to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "x", "v", "energy"])
        writer.writerows(rows)


def write_plot(rows, path):
    """Plot position and energy over time and save it as a PNG."""
    t = [row[0] for row in rows]
    x = [row[1] for row in rows]
    e = [row[3] for row in rows]

    fig, (ax_x, ax_e) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax_x.plot(t, x)
    ax_x.set_ylabel("position x")
    ax_x.set_title("Mass-spring-damper")
    ax_x.grid(True)
    ax_e.plot(t, e, color="tab:red")
    ax_e.set_ylabel("energy")
    ax_e.set_xlabel("time t")
    ax_e.grid(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Simulate a mass-spring-damper system.")
    parser.add_argument("--input", required=True, help="Path to the input JSON file")
    parser.add_argument("--output-dir", required=True, help="Folder for output.csv and plot.png")
    args = parser.parse_args(argv)

    try:
        params = validate_params(load_params(args.input))
    except InputError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    os.makedirs(args.output_dir, exist_ok=True)
    rows = simulate(params)
    csv_path = os.path.join(args.output_dir, "output.csv")
    png_path = os.path.join(args.output_dir, "plot.png")
    write_csv(rows, csv_path)
    write_plot(rows, png_path)

    print(f"Simulated {len(rows) - 1} steps up to t = {rows[-1][0]:g}")
    print(f"Wrote {csv_path} and {png_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
