"""MPPI racing controller: glue between the env, the racing problem and the generic MPPI engine.

* ``mppi_engine.py``: The MPPI algorithm itself (sampling, rollouts, weighting, warm start).
* ``racing_problem.py``: Drone model and racing cost.
* ``perception.py``: Speed limit and pole clearance from what the drone knows about the track.
* This file: Builds the engine once, converts every observation into the rollout start state and
  the problem parameters, tracks the thrust state of the model, and estimates an acceleration bias
  to compensate for model mismatch.

Usage:
    Set ``control_mode = "attitude"`` in the ``[env]`` section of your level config, then
    ``python scripts/sim.py --config level2.toml --controller christians_mppi/mppi_controller.py``
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.sim.visualize import draw_line

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.christians_mppi import racing_problem as rp
from lsy_drone_racing.control.christians_mppi.mppi_engine import MPPI, MPPIConfig
from lsy_drone_racing.control.christians_mppi.perception import PerceptionConfig, TrackKnowledge

if TYPE_CHECKING:
    from crazyflow import Sim
    from numpy.typing import NDArray

# Drone model of the rollouts: "so_rpy", "so_rpy_rotor" (thrust lag) or "so_rpy_rotor_drag" (thrust
# lag and drag). The parameters are those of the drone in the config (sim.drone).
MODEL = "so_rpy_rotor_drag"

# MPPI hyperparameters. The input bounds are added from the drone model in __init__.
MPPI_SETTINGS = dict(
    n_samples=1024,  # 2048/4096 were not better
    horizon=40,  # 0.8 s lookahead at 50 Hz, anticipates the turn after a gate
    temperature=2.5,  # Scaled with the horizon (costs sum over it): ~2.0 per 30 steps
    noise_std=(0.2, 0.2, 0.0, 0.08),  # roll, pitch, yaw, thrust
    noise_corr=0.97,  # Smooth plans: main protection against actuation delay
)
# Overrides of the RacingConfig defaults (cost weights, ...), tuned for lap time on level 3
RACING_SETTINGS = dict(
    max_tilt=1.0,
    w_progress=1.15,  # Aggressiveness. Above this, laps only get riskier, not faster
    w_tilt=0.1,
    entry_dist=0.6,
    funnel_radius_entry=0.15,  # Narrow funnel: re-approach a gate instead of squeezing through
    funnel_radius_gate=0.08,
    drone_radius=0.09,  # The sim collides a 14 cm box, 0.07 clipped gate frames
    w_gate=1500.0,
)
# Overrides of the PerceptionConfig defaults. The speed limit lives here now: v_max
# where the track is known, reveal caps (a_lat) in front of objects that were not seen yet.
PERCEPTION_SETTINGS = dict(v_max=4.0)

# Disturbance observer
BIAS_GAIN = 0.1  # Low-pass gain of the acceleration bias estimate
BIAS_LIMIT = 3.0  # [m/s^2]


class MPPIController(Controller):
    """MPPI controller that commands collective thrust and attitude."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Set up the racing problem and the MPPI engine, and compile the MPPI step."""
        super().__init__(obs, info, config)
        print(f"Hello from {__file__}")
        if config.env.control_mode != "attitude":
            raise ValueError('MPPIRacer needs `control_mode = "attitude"` in [env].')

        self.racing_cfg = rp.RacingConfig(dt=1.0 / config.env.freq, **RACING_SETTINGS)
        self.model = rp.load_model_params(config.sim.drone, MODEL)
        self.hover = np.array([0.0, 0.0, 0.0, rp.hover_thrust(self.model)], dtype=np.float32)
        u_min, u_max = rp.input_bounds(self.model, self.racing_cfg)

        self.engine = MPPI(
            MPPIConfig(u_min=u_min, u_max=u_max, **MPPI_SETTINGS),
            dynamics=partial(rp.dynamics, cfg=self.racing_cfg),
            running_cost=partial(rp.running_cost, cfg=self.racing_cfg),
        )
        self._predict = jax.jit(partial(rp.model_step, dt=self.racing_cfg.dt))
        self.knowledge = TrackKnowledge(config, PerceptionConfig(**PERCEPTION_SETTINGS))

        limits = config.env.track.safety_limits
        self.pos_low = np.asarray(limits.pos_limit_low, dtype=np.float32)
        self.pos_high = np.asarray(limits.pos_limit_high, dtype=np.float32)
        seed = config.env.seed if config.env.seed >= 0 else np.random.randint(2**31)
        self._seed = int(seed)
        self.episode_reset()

        # Compile now instead of in the first control step of the race, then start fresh
        self.compute_control(obs, info)
        self._predict(self._drone_prev, self.hover, self.model, self._acc_bias)
        self.episode_reset()

    def episode_reset(self):
        """Reset the nominal plan, random key, thrust state and disturbance estimate."""
        self.mppi_state = self.engine.init(self.hover, seed=self._seed)
        self._u_last = self.hover.copy()
        self._acc_bias = np.zeros(3, dtype=np.float32)
        self._thrust = float(self.model["thrust_min"])  # Thrust state of the model, rotors idle
        self._drone_prev = None
        self.info = None  # MPPIInfo of the last step, for debugging and rendering

    def reset(self):
        """Reset internal variables."""
        self.episode_reset()

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Run one MPPI iteration and return the attitude command [roll, pitch, yaw, thrust]."""
        self._update_model_state(obs)
        drone = rp.obs_to_drone_state(obs, self._thrust)

        x0 = rp.initial_state(drone, self._u_last, int(obs["n_gates_passed"]))
        params = rp.RacingParams(
            model=self.model,
            track=rp.build_track(obs, self.pos_low, self.pos_high, self.racing_cfg),
            acc_bias=jnp.asarray(self._acc_bias),
            limits=self.knowledge.limits(obs),
        )
        self.mppi_state, u, self.info = self.engine.step(self.mppi_state, x0, params)

        action = np.asarray(u, dtype=np.float32)
        self._drone_prev, self._u_last = drone, action
        return action

    def _update_model_state(self, obs: dict[str, NDArray[np.floating]]):
        """Advance the thrust estimate and the disturbance estimate by the last control step.

        The thrust state is not measured, so it follows the model. For the disturbance, compare the
        predicted and measured velocity and low-pass filter the difference.
        """
        if self._drone_prev is None:
            return
        predicted = np.asarray(
            self._predict(
                self._drone_prev, jnp.asarray(self._u_last), self.model, jnp.asarray(self._acc_bias)
            )
        )
        self._thrust = float(predicted[12])
        if obs["pos"][2] < 0.05:  # On the ground, contacts dominate
            return
        acc_error = (obs["vel"] - predicted[6:9]) / self.racing_cfg.dt
        bias = self._acc_bias + BIAS_GAIN * acc_error
        self._acc_bias = np.clip(bias, -BIAS_LIMIT, BIAS_LIMIT).astype(np.float32)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Never finish the episode from the controller side."""
        return False

    def render_callback(self, sim: Sim):
        """Draw the path that the current MPPI plan is predicted to fly."""
        if self.info is not None:
            path = np.asarray(self.info.trajectory.drone[:, :3])
            draw_line(sim, path, rgba=np.array([0.0, 1.0, 0.0, 1.0]))
