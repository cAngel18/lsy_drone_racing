"""Seeded benchmark of a controller: success rate, lap time and compute time on random tracks.

Every episode uses its own seed for the track randomization of the environment and for the
controller. Two controllers, or two settings of one controller, therefore fly identical tracks, and
their lap times can be compared track by track (``compare``).

Usage:
    python benchmarks/mppi_benchmark.py --n_runs 100 --out results.csv
    python benchmarks/mppi_benchmark.py --delay_steps 1          # Commands arrive one step late
    python benchmarks/mppi_benchmark.py --settings '{"v_unseen": 3.0}'

``settings`` is passed to controllers that accept it, e.g. ``christians_mppi/mppi_controller.py``.
"""

from __future__ import annotations

import csv
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import gymnasium
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.utils import load_config, load_controller

if TYPE_CHECKING:
    from ml_collections import ConfigDict

    from lsy_drone_racing.control.controller import Controller

ROOT = Path(__file__).parents[1]


def make_env(config: ConfigDict) -> gymnasium.Env:
    """Create the race environment of a level config, as scripts/sim.py does."""
    env = gymnasium.make(
        config.env.id,
        freq=config.env.freq,
        sim_config=config.sim,
        sensor_range=config.env.sensor_range,
        control_mode=config.env.control_mode,
        track=config.env.track,
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=config.env.seed,
    )
    return JaxToNumpy(env)


def run_episode(
    env: gymnasium.Env, controller: Controller, obs: dict, info: dict, freq: int, delay_steps: int
) -> dict:
    """Fly one episode from the given initial observation and return its statistics.

    With ``delay_steps`` > 0, every command is applied that many control steps late. Until the
    first command arrives, the first command is applied.
    """
    n_gates = len(obs["gate_sequence"])
    reveal_step = np.full(len(obs["gates_visited"]), -1)
    reveal_step[np.asarray(obs["gates_visited"], dtype=bool)] = 0
    in_flight, compute_times, step = deque(), [], 0
    while True:
        t0 = time.perf_counter()
        action = controller.compute_control(obs, info)
        compute_times.append(time.perf_counter() - t0)
        if step == 0:
            in_flight.extend([action] * delay_steps)
        in_flight.append(action)
        obs, reward, terminated, truncated, info = env.step(in_flight.popleft())
        controller.step_callback(action, obs, reward, terminated, truncated, info)
        newly = np.asarray(obs["gates_visited"], dtype=bool) & (reveal_step < 0)
        reveal_step[newly] = step + 1
        if terminated or truncated:
            break
        step += 1

    gates_passed = int(obs["n_gates_passed"])
    success = gates_passed == n_gates
    # For failures: how long had the true pose of the target gate been known? (-1: never)
    target_known = -1
    if not success:
        target = int(obs["gate_sequence"][gates_passed])
        target_known = step + 1 - reveal_step[target] if reveal_step[target] >= 0 else -1
    times = np.asarray(compute_times[1:] or compute_times)
    return {
        "success": int(success),
        "time": step / freq,  # Same convention as scripts/sim.py
        "gates_passed": gates_passed,
        "timeout": int(truncated and not terminated),
        "target_known_steps": int(target_known),
        "compute_ms_mean": round(1e3 * float(times.mean()), 2),
        "compute_ms_max": round(1e3 * float(times.max()), 2),
    }


def benchmark(
    config: str = "level3.toml",
    controller: str | None = None,
    n_runs: int = 100,
    first_seed: int = 0,
    delay_steps: int = 0,
    settings: dict | None = None,
    out: str | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Fly ``n_runs`` seeded episodes and return one result row per episode.

    Args:
        config: Config file in ``config/``.
        controller: Controller file in ``lsy_drone_racing/control/`` (or an absolute path).
            Defaults to the controller of the config.
        n_runs: Number of episodes. Episode i uses the seed ``first_seed + i``.
        first_seed: Seed of the first episode.
        delay_steps: Apply every command this many control steps late.
        settings: Settings for controllers that accept a ``settings`` argument.
        out: CSV file for the result rows.
        verbose: Print a summary at the end.
    """
    cfg = load_config(ROOT / "config" / config)
    cfg.sim.render = False
    cfg.env.seed = first_seed
    controller_cls = load_controller(
        ROOT / "lsy_drone_racing/control" / (controller or cfg.controller.file)
    )
    env = make_env(cfg)
    kwargs = {"settings": settings} if settings else {}
    ctrl, rows = None, []
    for seed in range(first_seed, first_seed + n_runs):
        obs, info = env.reset(seed=seed)
        if ctrl is None:  # Build (and compile) the controller once and reuse it
            ctrl = controller_cls(obs, info, cfg, **kwargs)
        if hasattr(ctrl, "_seed"):
            ctrl._seed = seed
        ctrl.episode_reset()
        row = {"seed": seed, **run_episode(env, ctrl, obs, info, cfg.env.freq, delay_steps)}
        ctrl.episode_callback()
        rows.append(row)
    env.close()
    if out is not None:
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if verbose:
        print(summarize(rows))
    return rows


def summarize(rows: list[dict]) -> dict:
    """Success rate, lap time of the successful runs and compute time."""
    ok = [r for r in rows if r["success"]]
    times = np.array([r["time"] for r in ok])
    return {
        "runs": len(rows),
        "success_rate": round(len(ok) / len(rows), 3),
        "time_mean": round(float(times.mean()), 3) if len(ok) else None,
        "time_median": round(float(np.median(times)), 3) if len(ok) else None,
        "timeouts": sum(r["timeout"] for r in rows),
        "compute_ms_mean": round(float(np.mean([r["compute_ms_mean"] for r in rows])), 2),
        "compute_ms_max": round(float(np.max([r["compute_ms_max"] for r in rows])), 2),
    }


def compare(base: list[dict], new: list[dict]) -> dict:
    """Paired comparison of two result lists on the seeds they share."""
    a, b = {r["seed"]: r for r in base}, {r["seed"]: r for r in new}
    seeds = sorted(set(a) & set(b))
    both = [s for s in seeds if a[s]["success"] and b[s]["success"]]
    diff = np.array([b[s]["time"] - a[s]["time"] for s in both])
    return {
        "tracks": len(seeds),
        "success_base": round(float(np.mean([a[s]["success"] for s in seeds])), 3),
        "success_new": round(float(np.mean([b[s]["success"] for s in seeds])), 3),
        "fail_to_pass": sum(1 for s in seeds if not a[s]["success"] and b[s]["success"]),
        "pass_to_fail": sum(1 for s in seeds if a[s]["success"] and not b[s]["success"]),
        "both_finished": len(both),
        "time_diff_mean": round(float(diff.mean()), 3) if len(both) else None,
        "time_diff_sem": round(float(diff.std(ddof=1) / np.sqrt(len(both))), 3)
        if len(both) > 1
        else None,
    }


if __name__ == "__main__":
    fire.Fire(benchmark, serialize=lambda _: None)
