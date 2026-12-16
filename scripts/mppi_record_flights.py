"""Record flights of simple_mppi for the model fit (mppi_fit_model.py).

Per step: the state as the controller sees it, the command, the observer bias and the planned path.
usage: pixi run python scripts/mppi_record_flights.py CONFIG ENV_SEED EPISODES OUT.npy
       (OVERRIDES="{'model': 'crazyflow'}" ... to fly another setting)
Episodes are reset with seed ENV_SEED * 1000 + ep (eval seeds are 1, 101, 201: use others).
Used: level3.toml 7 and 8, pole_in_funnel.toml 9 and 10, 8 episodes each, model "crazyflow".
"""

# ruff: noqa: ANN001, ANN201, ANN202, D103

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Before any scipy import (crazyflow needs it)

import ast
import sys
from pathlib import Path

import gymnasium
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.control.simple_mppi import mppi_racer
from lsy_drone_racing.control.simple_mppi.mppi_racer import MPPIRacer
from lsy_drone_racing.utils import load_config

mppi_racer.OVERRIDES = ast.literal_eval(os.environ.get("OVERRIDES", "{}"))
ROOT = Path(__file__).parents[1]
cfg_name, env_seed, n_eps, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
config = load_config(ROOT / "config" / cfg_name)
config.sim.render = False
config.env.control_mode = "attitude"
env = JaxToNumpy(
    gymnasium.make(
        config.env.id,
        freq=config.env.freq,
        sim_config=config.sim,
        sensor_range=config.env.sensor_range,
        control_mode="attitude",
        track=config.env.track,
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=env_seed,
    )
)

flights = []
for ep in range(n_eps):
    obs, info = env.reset(seed=env_seed * 1000 + ep)
    ctrl = MPPIRacer(obs, info, config)
    X, U, B, P, G = [], [], [], [], []
    mass = float(np.asarray(env.unwrapped.data.sim_data.params.mass).reshape(-1)[0])
    while True:
        cmd = ctrl.compute_control(obs, info)
        X.append(np.asarray(ctrl.prev[0]))  # [pos, rpy, vel, rpy_rates, thrust estimate]
        U.append(cmd)
        B.append(ctrl.acc_bias.copy())
        P.append(np.asarray(ctrl.path))  # Planned positions, steps 1..H
        G.append(int(obs["n_gates_passed"]))
        obs, _, term, trunc, info = env.step(cmd)
        if term or trunc:
            break
    ok = int(obs["n_gates_passed"]) == len(obs["gate_sequence"])
    flights.append(
        dict(
            X=np.array(X, np.float32),
            U=np.array(U, np.float32),
            B=np.array(B, np.float32),
            P=np.array(P, np.float32),
            G=np.array(G),
            mass=mass,
            ok=ok,
            config=cfg_name,
            seed=env_seed * 1000 + ep,
        )
    )
    print(
        f"{cfg_name} {env_seed * 1000 + ep}: {len(X)} steps, {'finish' if ok else 'crash'}",
        flush=True,
    )
np.save(out, np.array(flights, dtype=object), allow_pickle=True)
print("saved", out)
