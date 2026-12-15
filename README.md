# Mass-spring-damper simulation

A small Python program that simulates a mass on a spring with a damper
(friction), reads its parameters from a JSON file and writes the motion to a
CSV file and a PNG plot. It runs locally or in Docker.

## Physics

The mass `m` is pulled back by the spring (force `-k*x`) and slowed down by
the damper (force `-c*v`). Newton's second law gives

```
m * x'' + c * x' + k * x = 0
```

| Symbol | Meaning | Unit (SI) |
|---|---|---|
| `m` | mass | kg |
| `c` | damping coefficient | N·s/m |
| `k` | spring stiffness | N/m |
| `x0`, `v0` | start position and velocity | m, m/s |
| `dt` | time step | s |
| `t_end` | end time | s |

Useful quantities:

- natural frequency `omega0 = sqrt(k/m)`
- damping ratio `zeta = c / (2*sqrt(k*m))`:
  `zeta < 1` underdamped (it oscillates), `zeta = 1` critically damped,
  `zeta > 1` overdamped (it creeps back without oscillating)
- energy `E = 1/2*m*v^2 + 1/2*k*x^2`. With `c >= 0` it can only go down.

The second-order equation is written as two first-order equations
(`x' = v`, `v' = -(c*v + k*x)/m`) and solved with the classical
4th-order Runge-Kutta method (RK4). To keep the result accurate, the program
rejects time steps with `|lambda| * dt > 0.5`, where `lambda` are the
eigenvalues `(-c ± sqrt(c^2 - 4mk)) / (2m)`. For an underdamped system
`|lambda| = omega0`; for a strongly damped system the fast eigenvalue is much
larger, so a smaller `dt` is needed.

## Input

`input.json` (all values are numbers, all keys are required):

```json
{
  "m": 1.0,
  "c": 0.2,
  "k": 4.0,
  "x0": 1.0,
  "v0": 0.0,
  "dt": 0.01,
  "t_end": 20.0
}
```

Invalid input (missing keys, unknown keys, non-numbers, `m <= 0`, `k <= 0`,
`c < 0`, `dt <= 0`, too large `dt`, ...) stops the program with a clear error
message and exit code 1.

## Output

In the output folder:

- `output.csv`: columns `t, x, v, energy`, one row per time step, starting at `t = 0`
- `plot.png`: position and energy over time

If `t_end` is not a multiple of `dt`, the last step is shortened so the
simulation ends exactly at `t_end`.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python simulate.py --input input.json --output-dir out/
```

## Run the tests

```bash
pytest
```

The tests compare the result with the exact (analytical) solution of the
underdamped case, check that the energy never increases, and check the input
validation and the command line.

## Run with Docker

```bash
docker build -t mass-spring-damper .
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)":/data mass-spring-damper
```

The current folder is mounted at `/data` in the container. The program reads
`/data/input.json` and writes to `/data/out/`, so the results appear in `out/`
on your computer. `--user` makes the output files belong to you instead of
root.

To use other file names:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)":/data mass-spring-damper \
  --input /data/my_input.json --output-dir /data/my_results
```

## Limitations

- Only free motion: no external force.
- Only one fixed-step integrator (RK4).
