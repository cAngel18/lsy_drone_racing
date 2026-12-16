"""MPPI racer on the attitude interface: env glue, yaw hold and disturbance observer.

Run with ``control_mode = "attitude"``:
    python scripts/sim.py --config level3.toml --controller simple_mppi/mppi_racer.py

All settings: ``racing.Config``. Override some for a test with ``OVERRIDES``, e.g.
    scripts/eval_controller.py ... --set "OVERRIDES={'horizon': 50}"
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics.utils.rotation import ang_vel2rpy_rates
from crazyflow.sim.visualize import draw_line
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.simple_mppi import racing
from lsy_drone_racing.control.simple_mppi.mppi import MPPI
from lsy_drone_racing.control.simple_mppi.track import Track

if TYPE_CHECKING:
    from crazyflow import Sim
    from numpy.typing import NDArray

OVERRIDES: dict = {}


class MPPIRacer(Controller):
    """MPPI over [roll, pitch, thrust]; the yaw command is held at the start yaw."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Build the model, track and MPPI, and compile the MPPI step."""
        super().__init__(obs, info, config)
        if config.env.control_mode != "attitude":
            raise ValueError('MPPIRacer needs control_mode = "attitude".')
        cfg = racing.Config(**OVERRIDES)._replace(dt=1.0 / config.env.freq)
        self.cfg = cfg
        self.model = racing.load_model(config.sim.drone, cfg.model)
        self.track = Track(config, cfg)
        self.mppi = MPPI(
            partial(racing.rollout_step, cfg=cfg),
            cfg.n_samples,
            cfg.horizon,
            cfg.temperature,
            cfg.noise_std,
            cfg.noise_corr,
            u_min=(-cfg.max_tilt, -cfg.max_tilt, float(self.model["thrust_min"])),
            u_max=(cfg.max_tilt, cfg.max_tilt, float(self.model["thrust_max"])),
        )
        self.predict = jax.jit(partial(racing.model_step, dt=cfg.dt))
        self.hover = np.array([0.0, 0.0, racing.hover_thrust(self.model)], dtype=np.float32)
        self.seed = config.env.seed if config.env.seed >= 0 else np.random.randint(2**31)
        self.episode_reset()
        for _ in range(2):  # Compile now, not in the first steps of the race
            self.compute_control(obs, info)
        self.episode_reset()

    def episode_reset(self):
        """Hover plan, rotors idle, no disturbance estimate, yaw from the next observation."""
        self.state = self.mppi.init(self.hover, int(self.seed))
        self.u = self.hover  # Last input [roll, pitch, thrust]
        self.yaw = None
        self.thrust = float(self.model["thrust_min"])  # Not measured: follows the model
        self.acc_bias = np.zeros(3, dtype=np.float32)
        self.prev = None  # (model state, command) of the last step
        self.path = None

    def reset(self):
        """Reset between episodes."""
        self.episode_reset()

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """One MPPI step; returns [roll, pitch, yaw, thrust]."""
        rpy = R.from_quat(obs["quat"]).as_euler("xyz")
        if self.yaw is None:  # The env clips yaw commands to +-pi/2
            self.yaw = float(np.clip(rpy[2], -np.pi / 2, np.pi / 2))
        rpy[2] = self.yaw + (rpy[2] - self.yaw + np.pi) % (2 * np.pi) - np.pi  # Unwrap around it
        self.observe(obs)
        rates = ang_vel2rpy_rates(obs["quat"], obs["ang_vel"])
        drone = np.concatenate([obs["pos"], rpy, obs["vel"], rates, [self.thrust]])
        x0 = racing.initial_state(drone, self.u, int(obs["n_gates_passed"]))
        params = racing.Params(
            self.model, self.track.build(obs), jnp.asarray(self.acc_bias), jnp.float32(self.yaw)
        )
        self.state, u, states, _ = self.mppi.step(self.state, x0, params)
        self.u = np.asarray(u)
        self.path = states.drone[:, :3]
        cmd = np.array([self.u[0], self.u[1], self.yaw, self.u[2]], dtype=np.float32)
        self.prev = (jnp.asarray(drone, dtype=jnp.float32), cmd)
        return cmd

    def observe(self, obs: dict[str, NDArray[np.floating]]):
        """Thrust state and disturbance estimate: predict the last step with the model, compare.

        The disturbance is a world-frame acceleration bias, low-pass filtered from the difference
        between measured and predicted velocity (clipped to +-3 m/s^2). All rollouts add it.
        """
        if self.prev is None:
            return
        predicted = np.asarray(self.predict(*self.prev, self.model, jnp.asarray(self.acc_bias)))
        self.thrust = float(predicted[12])
        if obs["pos"][2] < 0.05:  # On the ground
            return
        acc_error = (obs["vel"] - predicted[6:9]) / self.cfg.dt
        self.acc_bias = np.clip(self.acc_bias + self.cfg.bias_gain * acc_error, -3.0, 3.0)
        self.acc_bias = self.acc_bias.astype(np.float32)

    def step_callback(self, *args: object) -> bool:
        """Never end the episode from the controller (the base class returns True)."""
        return False

    def render_callback(self, sim: Sim):
        """Draw the predicted path of the plan."""
        if self.path is not None:
            draw_line(sim, np.asarray(self.path), rgba=np.array([0.0, 1.0, 0.0, 1.0]))
