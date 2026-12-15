"""Paired, parallel evaluation of a controller (headless).

Every variant sees the same tracks: one worker process per seed, episodes are reset with
``env.reset(seed=seed * 1000 + ep)``. Reports success rate, lap time, tracking error per target gate
(if the controller exposes its planned path as ``_path_p``), controller compute time and where
the drone crashed (nearest true gate / obstacle pole / floor).

Examples:

    pixi run python scripts/eval_controller.py --controller pp_racer_mpcc.py --control-mode attitude
    pixi run python scripts/eval_controller.py --controller pp_racer_mpcc.py --control-mode attitude \
        --set Q_CONTOUR=800 --set pp_racer_x.F_MAX=12 --out results/mpcc_q800.json

``--set NAME=VALUE`` overrides a module-level constant of the controller module before the first
episode; ``--set module.NAME=VALUE`` targets another loaded module whose name ends with ``module``
(e.g. the parent ``pp_racer_x``). Values are parsed as Python literals.

Keep ``--jobs`` <= 6 (16 GB RAM; every worker is a JAX process, other sessions run sims too).
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GATE_HALF = 0.36  # [m] distance from gate centre to the frame posts (opening 0.4 m + frame)


def _parse_overrides(overrides: list[str]) -> list[tuple[str | None, str, object]]:
    out = []
    for item in overrides:
        name, _, raw = item.partition("=")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        mod, _, key = name.rpartition(".")
        out.append((mod or None, key, value))
    return out


def _apply_overrides(ctrl_module_name: str, overrides: list[tuple[str | None, str, object]]):
    for mod, key, value in overrides:
        if mod is None:
            target = sys.modules[ctrl_module_name]
        else:
            matches = [m for n, m in sys.modules.items() if n.split(".")[-1] == mod]
            if not matches:
                raise ValueError(f"--set: no loaded module named {mod!r}")
            target = matches[0]
        if not hasattr(target, key):
            raise ValueError(f"--set: {target.__name__} has no attribute {key!r}")
        setattr(target, key, value)


def _crash_site(pos: np.ndarray, gates_pos: np.ndarray, obst_pos: np.ndarray) -> tuple[str, float]:
    """Nearest true object to the final position: ('gate i' | 'obstacle j' | 'floor', distance)."""
    if pos[2] < 0.05:
        return "floor", float(pos[2])
    best, dist = "free", np.inf
    for j, o in enumerate(obst_pos):  # vertical poles
        d = float(np.linalg.norm(pos[:2] - o[:2]))
        if d < dist:
            best, dist = f"obstacle {j}", d
    for i, g in enumerate(gates_pos):  # frame: distance to the centre minus opening half-width
        d = abs(float(np.linalg.norm(pos - g)) - GATE_HALF)
        if d < dist:
            best, dist = f"gate {i}", d
    return best, dist


def _run_seed(args: tuple) -> list[dict]:
    seed, n_episodes, config_name, controller_file, control_mode, overrides = args
    import gymnasium
    from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

    from lsy_drone_racing.utils import load_config, load_controller

    config = load_config(ROOT / "config" / config_name)
    config.sim.render = False
    if control_mode:
        config.env.control_mode = control_mode
    ctrl_cls = load_controller(ROOT / "lsy_drone_racing/control" / controller_file)
    _apply_overrides(ctrl_cls.__module__, overrides)
    env = JaxToNumpy(
        gymnasium.make(
            config.env.id,
            freq=config.env.freq,
            sim_config=config.sim,
            sensor_range=config.env.sensor_range,
            control_mode=config.env.control_mode,
            track=config.env.track,
            disturbances=config.env.get("disturbances"),
            randomizations=config.env.get("randomizations"),
            seed=seed,
        )
    )
    dt = 1.0 / config.env.freq
    results = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed * 1000 + ep)
        data = env.unwrapped.data
        mass = float(np.asarray(data.sim_data.params.mass).reshape(-1)[0])
        gates_true = np.asarray(data.gates_pos).reshape(-1, 3)
        obst_true = np.asarray(data.obstacles_pos).reshape(-1, 3)
        ctrl = ctrl_cls(obs, info, config)
        n_seq = len(obs["gate_sequence"])
        err = [[] for _ in range(n_seq + 1)]  # tracking error per target gate index
        t_ctrl, step = [], 0
        terminated = truncated = finished_ctrl = False
        while True:
            t0 = time.perf_counter()
            action = ctrl.compute_control(obs, info)
            t1 = time.perf_counter()
            obs, _, terminated, truncated, info = env.step(action)
            t2 = time.perf_counter()
            finished_ctrl = ctrl.step_callback(action, obs, 0.0, terminated, truncated, info)
            t_ctrl.append((t1 - t0) + (time.perf_counter() - t2))
            path = getattr(ctrl, "_path_p", None)
            if path is not None and obs["pos"][2] > 0.05:
                d = float(np.min(np.linalg.norm(np.asarray(path) - obs["pos"], axis=1)))
                err[int(obs["n_gates_passed"])].append(d)
            step += 1
            if terminated or truncated or finished_ctrl:
                break
        ctrl.episode_callback()
        passed = int(obs["n_gates_passed"])
        success = passed == n_seq
        rec = {
            "seed": seed,
            "episode": ep,
            "success": bool(success),
            "time": step * dt if success else None,
            "gates_passed": passed,
            "end": "finish" if success else ("timeout" if truncated else "crash"),
            "mass": mass,
            "err_mean": float(np.mean(np.concatenate([e for e in err if e]))) if any(err) else None,
            "err_max": float(max(max(e) for e in err if e)) if any(err) else None,
            "err_by_gate": [float(np.mean(e)) if e else None for e in err],
            "ctrl_ms_mean": 1e3 * float(np.mean(t_ctrl)),
            "ctrl_ms_max": 1e3 * float(np.max(t_ctrl)),
            "overruns": int(np.sum(np.asarray(t_ctrl) > dt)),
            "solver_fails": getattr(ctrl, "_fails", None),
        }
        if not success:
            site, dist = _crash_site(np.asarray(obs["pos"]), gates_true, obst_true)
            rec.update(
                end_pos=[round(float(v), 3) for v in obs["pos"]],
                crash_site=site,
                crash_dist=round(dist, 3),
                target_gate=int(obs["gate_sequence"][min(passed, n_seq - 1)]),
            )
        results.append(rec)
        ctrl.episode_reset()
        print(
            f"seed {seed} ep {ep:2d}: {rec['end']:7s} gates {passed}"
            + (f" {rec['time']:.2f} s" if success else f" near {rec.get('crash_site')}")
            + (f" err {rec['err_mean'] * 100:.1f} cm" if rec["err_mean"] is not None else ""),
            flush=True,
        )
    env.close()
    return results


def _summary(results: list[dict], label: str) -> str:
    n = len(results)
    ok = [r for r in results if r["success"]]
    lines = [f"== {label}: {len(ok)}/{n} success"]
    if ok:
        t = np.array([r["time"] for r in ok])
        lines.append(f"   lap time  mean {t.mean():.2f} s  min {t.min():.2f}  max {t.max():.2f}")
    errs = [r for r in results if r["err_mean"] is not None]
    if errs:
        lines.append(
            f"   tracking  mean {100 * np.mean([r['err_mean'] for r in errs]):.1f} cm"
            f"  max {100 * max(r['err_max'] for r in errs):.1f} cm"
        )
        n_g = len(errs[0]["err_by_gate"])
        by_gate = []
        for g in range(n_g):
            vals = [r["err_by_gate"][g] for r in errs if r["err_by_gate"][g] is not None]
            by_gate.append(f"{100 * np.mean(vals):.1f}" if vals else "-")
        lines.append("   error per target gate [cm]: " + " | ".join(by_gate))
    lines.append(
        f"   compute   mean {np.mean([r['ctrl_ms_mean'] for r in results]):.1f} ms"
        f"  max {max(r['ctrl_ms_max'] for r in results):.1f} ms"
        f"  overruns {sum(r['overruns'] for r in results)}"
    )
    fails = [r["solver_fails"] for r in results if r["solver_fails"] is not None]
    if fails:
        lines.append(f"   solver failures {sum(fails)} (in {sum(f > 0 for f in fails)} episodes)")
    sites: dict[str, int] = {}
    for r in results:
        if not r["success"]:
            key = f"{r['end']} @ {r.get('crash_site', '?')}"
            sites[key] = sites.get(key, 0) + 1
    if sites:
        lines.append("   failures: " + ", ".join(f"{k} x{v}" for k, v in sorted(sites.items())))
    per_seed = {}
    for r in results:
        per_seed.setdefault(r["seed"], []).append(r["success"])
    lines.append(
        "   per seed: " + ", ".join(f"{s}: {sum(v)}/{len(v)}" for s, v in per_seed.items())
    )
    return "\n".join(lines)


def evaluate(
    controller: str,
    config: str = "level2.toml",
    control_mode: str | None = None,
    seeds: tuple | str = (1, 101, 201),
    episodes: int = 16,
    jobs: int = 3,
    set: tuple | str = (),  # noqa: A002 (CLI flag name)
    out: str | None = None,
) -> None:
    """Evaluate a controller on paired seeds in parallel worker processes.

    Args:
        controller: Controller file in ``lsy_drone_racing/control/`` (always pass it explicitly;
            the ``file`` entry in the config is changed by other sessions).
        config: Config file in ``config/``.
        control_mode: Override ``env.control_mode`` ("state" or "attitude").
        seeds: Seeds, one worker process each.
        episodes: Episodes per seed.
        jobs: Maximum number of parallel worker processes (<= 6).
        set: ``NAME=VALUE`` override(s) of module-level constants (repeatable).
        out: Optional JSON file for the per-episode records.
    """
    seeds = [int(s) for s in (seeds.split(",") if isinstance(seeds, str) else seeds)]
    overrides = _parse_overrides([set] if isinstance(set, str) else list(set))
    if jobs > 6:
        print("warning: more than 6 parallel sims risk OOM kills on this machine", file=sys.stderr)
    label = controller + "".join(f" {m + '.' if m else ''}{k}={v}" for m, k, v in overrides)
    t0 = time.time()
    tasks = [(s, episodes, config, controller, control_mode, overrides) for s in seeds]
    with ProcessPoolExecutor(min(jobs, len(seeds)), mp_context=get_context("spawn")) as pool:
        results = [r for chunk in pool.map(_run_seed, tasks) for r in chunk]
    print(_summary(results, label))
    print(f"   wall time {time.time() - t0:.0f} s")
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(
            controller=controller, config=config, control_mode=control_mode, seeds=seeds,
            episodes=episodes, overrides=[[m, k, v] for m, k, v in overrides],
        )
        path.write_text(json.dumps({"meta": meta, "episodes": results}, indent=1, default=str))
        print(f"   records written to {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--controller", required=True)
    ap.add_argument("--config", default="level2.toml")
    ap.add_argument("--control-mode", choices=["state", "attitude"])
    ap.add_argument("--seeds", default="1,101,201")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--out")
    a = ap.parse_args()
    evaluate(
        a.controller, a.config, a.control_mode, a.seeds, a.episodes, a.jobs, tuple(a.set), a.out
    )
