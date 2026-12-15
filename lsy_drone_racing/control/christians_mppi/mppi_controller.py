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
    horizon=45,  # 0.9 s lookahead at 50 Hz. H50/H60: no faster, less reliable
    temperature=2.8,  # Scaled with the horizon (costs sum over it): ~2.0 per 30 steps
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
    funnel_side_cost=5.0,  # Soft funnel wall: no reward for diving into it from the side
    # Progress weight 0 at the start of the horizon, 2 at its end: where a rollout ends up counts
    # more than how early it gets there (towards the gate progress of Zhao et al. 2025)
    progress_ramp=1.0,
    drone_radius=0.09,  # The sim collides a 14 cm box, 0.07 clipped gate frames
    w_gate=1500.0,
)
# Overrides of the PerceptionConfig defaults. The speed limit lives here now: v_max
# where the track is known, reveal caps (a_lat) in front of objects that were not seen yet.
PERCEPTION_SETTINGS = dict(
    v_max=4.0,
    gate_across=True,  # In front of an opening: cap from the offset across it (2.3-2.7 m/s)
    cap_obstacles=False,  # Unseen poles: keep a wider berth instead of slowing down (except
    # poles that block a gate's approach line: those still cap the speed) ...
    clearance_gain=1.0,  # ... by their position uncertainty (0.25 + 0.21 m)
)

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

        # Rollouts step plan_step control periods at once (1 = every control step)
        plan_step = MPPI_SETTINGS.get("plan_step", 1)
        rollout_cfg = self.racing_cfg._replace(
            dt=plan_step * self.racing_cfg.dt,
            plan_step=plan_step,
            horizon=MPPI_SETTINGS["horizon"],
        )
        terminal = rollout_cfg.terminal_steps > 0
        self.engine = MPPI(
            MPPIConfig(u_min=u_min, u_max=u_max, **MPPI_SETTINGS),
            dynamics=partial(rp.dynamics, cfg=rollout_cfg),
            running_cost=partial(rp.running_cost, cfg=rollout_cfg),
            terminal_cost=partial(rp.terminal_cost, cfg=rollout_cfg) if terminal else None,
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
        self._yaw_hold = None  # Yaw command of the episode, set to the start yaw in the first step

    def reset(self):
        """Reset internal variables."""
        self.episode_reset()

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Run one MPPI iteration and return the attitude command [roll, pitch, yaw, thrust]."""
        self._update_model_state(obs)
        drone = rp.obs_to_drone_state(obs, self._thrust)
        drone = self._hold_yaw(drone)

        x0 = rp.initial_state(drone, self._u_last, int(obs["n_gates_passed"]))
        track = rp.build_track(obs, self.pos_low, self.pos_high, self.racing_cfg)
        blocking = np.asarray(track["pole_line_dist"]) < self.racing_cfg.funnel_clearance
        params = rp.RacingParams(
            model=self.model,
            track=track,
            acc_bias=jnp.asarray(self._acc_bias),
            limits=self.knowledge.limits(obs, blocking),
        )
        self.mppi_state, u, self.info = self.engine.step(self.mppi_state, x0, params)

        action = np.asarray(u, dtype=np.float32)
        self._drone_prev, self._u_last = drone, action
        return action

    def _hold_yaw(self, drone: jax.Array) -> jax.Array:
        """Hold the start yaw (as far as possible) and unwrap the measured yaw around it.

        Yaw is not sampled (noise 0), so the plan keeps whatever yaw it starts with. Starting from
        the hover plan (yaw 0), a drone that is set down facing backwards (e.g. yaw 3.1 on the real
        track) would turn by 180 deg during take-off. The env only accepts yaw commands within
        +-pi/2, so such a drone still turns, but by at most 90 deg. Near +-pi the measured yaw can
        jump by 2 pi; unwrapping it around the commanded yaw keeps the model from seeing a 6 rad
        yaw error.
        """
        yaw = float(drone[5])
        if self._yaw_hold is None:  # First step of the episode
            self._yaw_hold = float(np.clip(yaw, self.engine.u_min[2], self.engine.u_max[2]))
            plan = self.mppi_state.plan.at[:, 2].set(self._yaw_hold)
            self.mppi_state = self.mppi_state._replace(plan=plan)
            self._u_last = self._u_last.copy()
            self._u_last[2] = self._yaw_hold
        unwrapped = self._yaw_hold + (yaw - self._yaw_hold + np.pi) % (2 * np.pi) - np.pi
        return drone.at[5].set(unwrapped)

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
