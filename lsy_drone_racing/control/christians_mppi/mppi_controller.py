"""MPPI racing controller: glue between the environment and the parts of this package.

* ``mppi_engine.py``: The MPPI algorithm itself (sampling, rollouts, weighting, warm start).
* ``drone_model.py``: Drone model of the rollouts and its exact discretization.
* ``track.py``: Track geometry, progress measure and collision checks.
* ``racing_problem.py``: Rollout bookkeeping and the racing cost.
* ``state_estimator.py``: Thrust state, disturbance observer and command-delay compensation.
* ``reveal_boost.py``: Extra MPPI effort right after a gate or obstacle pose is revealed.
* This file: All settings, and the control step that connects the parts.

One control step:
    1. Estimate the drone state and predict it to the time the new command takes effect.
    2. Build the track from the observation, including which gates are still unconfirmed.
    3. Decide how hard to re-plan (one MPPI pass, or several right after a reveal).
    4. Run MPPI from the predicted state and send the first input of the plan.

Usage:
    Set ``control_mode = "attitude"`` in the ``[env]`` section of your level config, then
    ``python scripts/sim.py --config level3.toml --controller christians_mppi/mppi_controller.py``
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.sim.visualize import draw_line

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.christians_mppi import racing_problem as rp
from lsy_drone_racing.control.christians_mppi.drone_model import DroneModel
from lsy_drone_racing.control.christians_mppi.mppi_engine import MPPI, MPPIConfig
from lsy_drone_racing.control.christians_mppi.reveal_boost import RevealBoost
from lsy_drone_racing.control.christians_mppi.state_estimator import StateEstimator
from lsy_drone_racing.control.christians_mppi.track import build_track, crosses_gate

if TYPE_CHECKING:
    from crazyflow import Sim
    from numpy.typing import NDArray


@dataclass(frozen=True)
class Settings:
    """All settings of the controller. The cost weights are in ``racing``."""

    # Drone model of the rollouts: "so_rpy", "so_rpy_rotor" (thrust lag) or "so_rpy_rotor_drag"
    # (thrust lag and drag). The parameters are those of the drone in the config (sim.drone).
    model: str = "so_rpy_rotor_drag"

    # MPPI
    n_samples: int = 1024
    horizon: float = 0.8  # Lookahead [s], anticipates the turn after a gate
    steps_per_input: int = 2  # Prediction step in control steps: 2 -> 40 ms rollout steps at 50 Hz
    temperature: float = 2.5  # Higher = smoother and safer, but slower
    noise_std: tuple[float, ...] = (0.2, 0.2, 0.0, 0.08)  # roll, pitch, yaw, thrust
    noise_time: float = 0.66  # Correlation time of the input noise [s]. Smooth plans

    # Extra effort for a few control steps after a gate or obstacle pose is revealed
    boost_steps: int = 3
    boost_passes: int = 2  # MPPI passes per control step during the boost (1 = off)
    wide_fraction: float = 0.2  # Share of wide-noise samples during the boost (0 = off)
    wide_scale: float = 3.0

    # Time between a measurement and its command taking effect [s]. 0 in simulation. On the real
    # drone: compute time of one control step plus the radio link
    command_delay: float = 0.0

    # Disturbance observer
    bias_gain: float = 0.1  # Low-pass gain of the acceleration bias estimate
    bias_limit: float = 3.0  # [m/s^2]

    # Racing cost. Its dt and substeps follow from steps_per_input and are set by the controller
    racing: rp.RacingConfig = rp.RacingConfig()

    def updated(self, **changes: object) -> Settings:
        """Copy with changed values. Names of ``RacingConfig`` fields change the racing cost."""
        racing = {k: v for k, v in changes.items() if k in rp.RacingConfig._fields}
        other = {k: v for k, v in changes.items() if k not in racing}
        return replace(self, racing=self.racing._replace(**racing), **other)


class MPPIController(Controller):
    """MPPI controller that commands collective thrust and attitude."""

    def __init__(
        self,
        obs: dict[str, NDArray[np.floating]],
        info: dict,
        config: dict,
        settings: Settings | dict | None = None,
    ):
        """Set up the parts of the controller and compile the MPPI step.

        Args:
            obs: The initial observation of the environment.
            info: The initial environment information.
            config: The race configuration.
            settings: Controller settings, or a dict of changes to the defaults.
        """
        super().__init__(obs, info, config)
        if config.env.control_mode != "attitude":
            raise ValueError('MPPIController needs `control_mode = "attitude"` in [env].')
        if isinstance(settings, dict):
            settings = Settings().updated(**settings)
        self.settings = s = settings or Settings()

        dt_control = 1.0 / config.env.freq
        dt_predict = s.steps_per_input * dt_control
        self.racing_cfg = s.racing._replace(dt=dt_predict, substeps=s.steps_per_input)
        self.drone_model = DroneModel(config.sim.drone, s.model)
        self.model = self.drone_model.discretize(dt_predict)
        self.hover = np.array([0.0, 0.0, 0.0, self.drone_model.hover_thrust], dtype=np.float32)
        u_min, u_max = self.drone_model.input_bounds(self.racing_cfg.max_tilt)

        self.engine = MPPI(
            MPPIConfig(
                n_samples=s.n_samples,
                horizon=round(s.horizon / dt_predict),
                temperature=s.temperature,
                noise_std=s.noise_std,
                noise_corr=float(np.exp(-dt_predict / s.noise_time)),
                u_min=u_min,
                u_max=u_max,
                shift=1.0 / s.steps_per_input,
                wide_fraction=s.wide_fraction,
                wide_scale=s.wide_scale,
            ),
            dynamics=partial(rp.dynamics, cfg=self.racing_cfg),
            running_cost=partial(rp.running_cost, cfg=self.racing_cfg),
        )
        self.estimator = StateEstimator(
            self.drone_model, dt_control, s.command_delay, s.bias_gain, s.bias_limit
        )
        self.boost = RevealBoost(s.boost_steps, s.boost_passes, explore=s.wide_fraction > 0.0)
        self._crosses_gate = jax.jit(crosses_gate)
        self._initial_state = jax.jit(rp.initial_state)

        limits = config.env.track.safety_limits
        self.pos_low = np.asarray(limits.pos_limit_low, dtype=np.float32)
        self.pos_high = np.asarray(limits.pos_limit_high, dtype=np.float32)
        seed = config.env.seed if config.env.seed >= 0 else np.random.randint(2**31)
        self._seed = int(seed)
        self.episode_reset()

        # Compile now instead of in the first control steps of the race, then start fresh
        for _ in range(2):
            self.compute_control(obs, info)
        self.episode_reset()

    def episode_reset(self):
        """Reset the plan, the random key and everything learned about the previous flight."""
        self.mppi_state = self.engine.init(self.hover, seed=self._seed)
        self.estimator.reset()
        self.boost.reset()
        self._u_last = self.hover.copy()
        self.info = None  # MPPIInfo of the last step, for debugging and rendering

    def reset(self):
        """Reset internal variables."""
        self.episode_reset()

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Run one control step and return the attitude command [roll, pitch, yaw, thrust]."""
        # 1. Where the drone is now, and where it will be when the new command takes effect
        drone_now = self.estimator.update(obs)
        drone = self.estimator.ahead(drone_now)

        # 2. The track as currently known
        cfg = self.racing_cfg
        track = build_track(obs, self.pos_low, self.pos_high, cfg.entry_dist, cfg.pass_depth)
        gates_passed = int(obs["n_gates_passed"])
        if self.estimator.delay > 0.0:  # The drone may pass the target gate within the delay
            gates_passed += int(self._crosses_gate(drone_now[:3], drone[:3], gates_passed, track))

        # 3. How hard to re-plan
        n_passes, explore = self.boost.update(obs)

        # 4. Optimize the plan and apply its first input
        x0 = self._initial_state(drone, jnp.asarray(self._u_last), jnp.int32(gates_passed), track)
        params = rp.RacingParams(
            model=self.model, track=track, acc_bias=jnp.asarray(self.estimator.acc_bias)
        )
        self.mppi_state, u, self.info = self.engine.step(
            self.mppi_state, x0, params, n_passes, explore
        )
        action = np.asarray(u, dtype=np.float32)
        self.estimator.sent(action)
        self._u_last = action
        return action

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
