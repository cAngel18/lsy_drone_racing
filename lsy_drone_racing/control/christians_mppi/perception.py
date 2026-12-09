"""Perception-aware safety limits for the MPPI racer.

The env reveals the true pose of a gate or obstacle once the drone is within ``sensor_range`` (in
xy) of it. Before that, it reports the nominal pose, which may be off by up to the randomization
bounds of the level config. What the drone knows about the track therefore changes during the
race, and so does the speed at which it can race safely:

* The pose of an object is exact (visited, or not randomized at all): no reserve is needed, the
  MPPI may race past it at ``v_max``.
* The pose is uncertain by ``delta``: when the object is revealed, the drone has to correct its
  path by up to ``delta`` in the distance it has left (about ``sensor_range``). That bounds the
  speed it may have at the moment of the reveal:

      v_reveal = sensor_range / (t_react + sqrt(2 delta / a_lat))

  ``t_react`` covers the time until the correction actually starts (attitude lag, MPPI
  convergence), ``sqrt(2 delta / a_lat)`` is the time a sideways shift by delta takes at a
  constant lateral acceleration ``a_lat``.

``TrackKnowledge`` keeps the pose uncertainty of every object (prior from the config, zero once it
was in sensor range) and turns it into the ``SafetyLimits`` that the racing cost applies along the
rollouts: a speed cap around every uncertain object, a braking envelope in front of it (see
``racing_problem.speed_limit``) and a pole clearance that may grow with the pose uncertainty and
with the rollout speed (the drone's own tracking error, which remains once the map is exact).

Findings and tuning results: see README.md in this folder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.christians_mppi.racing_problem import SafetyLimits

if TYPE_CHECKING:
    from numpy.typing import NDArray

NO_CAP = 1e3  # Speed cap of objects whose pose is exact [m/s], i.e. no cap


class PerceptionConfig(NamedTuple):
    """How the safety limits follow from the pose uncertainty."""

    aware: bool = True  # False: treat every object as known (ablation: plain global v_max)
    v_max: float = 2.0  # Speed limit where the track is known [m/s]
    a_lat: float = 6.0  # Lateral acceleration available for a correction after a reveal [m/s^2]
    t_react: float = 0.1  # Delay until the correction starts [s]
    a_brake: float = 6.0  # Deceleration of the braking envelope towards uncertain objects [m/s^2]
    reveal_margin: float = 0.0  # Cap radius = sensor_range + reveal_margin [m]
    cap_obstacles: bool = True  # Also cap the speed around uncertain poles (not only gates)
    cap_gates_ahead: int = 0  # Cap only the next n target gates of the race (0: every gate)
    clearance: float = 0.25  # Soft clearance to poles whose pose is exact [m]
    clearance_gain: float = 0.0  # Extra clearance per metre of pole position uncertainty
    clearance_per_speed: float = 0.0  # Extra clearance per m/s of speed (tracking error) [s]


def randomization_bound(config: dict, name: str, dims: list[int]) -> float:
    """Largest pose offset [m] that the level config's randomization ``name`` can produce."""
    randomizations = config.env.get("randomizations") or {}
    if name not in randomizations:
        return 0.0
    rnd = randomizations[name]
    if rnd.fn == "uniform":
        low, high = np.asarray(rnd.kwargs.minval), np.asarray(rnd.kwargs.maxval)
        bound = np.maximum(np.abs(low), np.abs(high))
    elif rnd.fn == "normal":
        bound = 3.0 * np.broadcast_to(np.asarray(rnd.kwargs.get("scale", 1.0)), (3,))
    else:
        raise ValueError(f"Unknown randomization function {rnd.fn!r} for {name}")
    return float(np.linalg.norm(np.broadcast_to(bound, (3,))[dims]))


def reveal_speed(delta: NDArray, sensor_range: float, cfg: PerceptionConfig) -> NDArray:
    """Highest speed at the reveal from which a correction by delta [m] is still possible."""
    v = sensor_range / (cfg.t_react + np.sqrt(2.0 * delta / cfg.a_lat))
    return np.where(delta > 0.0, v, NO_CAP)


class TrackKnowledge:
    """Pose uncertainty of every gate and obstacle, and the safety limits that follow from it."""

    def __init__(self, config: dict, cfg: PerceptionConfig):
        """Read the sensor range and the prior pose uncertainty from the level config."""
        self.cfg = cfg
        self.sensor_range = float(config.env.sensor_range)
        # Gates: the full 3D position counts, the drone has to fly through the opening.
        # Obstacles are vertical poles, only their xy position matters.
        self.gate_prior = randomization_bound(config, "gate_pos", [0, 1, 2])
        self.obstacle_prior = randomization_bound(config, "obstacle_pos", [0, 1])
        if not cfg.aware:
            self.gate_prior = self.obstacle_prior = 0.0

    def uncertainty(self, obs: dict[str, NDArray]) -> tuple[NDArray, NDArray]:
        """Current pose uncertainty [m] of every gate and every obstacle."""
        gates = np.where(obs["gates_visited"], 0.0, self.gate_prior)
        obstacles = np.where(obs["obstacles_visited"], 0.0, self.obstacle_prior)
        return gates, obstacles

    def limits(self, obs: dict[str, NDArray]) -> SafetyLimits:
        """Safety limits for the rollouts of this control step."""
        cfg = self.cfg
        gates, obstacles = self.uncertainty(obs)
        gate_cap = reveal_speed(gates, self.sensor_range, cfg)
        obstacle_cap = reveal_speed(obstacles, self.sensor_range, cfg)
        if not cfg.cap_obstacles:
            obstacle_cap = np.full_like(obstacle_cap, NO_CAP)
        if cfg.cap_gates_ahead > 0:  # Only the gates the drone has to fly through soon
            passed = int(obs["n_gates_passed"])
            ahead = np.asarray(obs["gate_sequence"])[passed : passed + cfg.cap_gates_ahead]
            gate_cap = np.where(np.isin(np.arange(len(gate_cap)), ahead), gate_cap, NO_CAP)
        limits = SafetyLimits(
            v_max=cfg.v_max,
            a_brake=cfg.a_brake,
            reveal_radius=self.sensor_range + cfg.reveal_margin,
            gate_v_cap=gate_cap,
            obstacle_v_cap=obstacle_cap,
            obstacle_clearance=cfg.clearance + cfg.clearance_gain * obstacles,
            clearance_per_speed=cfg.clearance_per_speed,
        )
        return SafetyLimits(*(jnp.asarray(v, dtype=jnp.float32) for v in limits))
