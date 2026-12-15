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
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.christians_mppi.racing_problem import (
    OBSTACLE_RADIUS,
    STAND_HALF_WIDTH,
    SafetyLimits,
)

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
    # Also cap the speed around uncertain poles (not only gates). False: only around poles that
    # block the approach line of a gate (a wide berth via clearance_gain is impossible there).
    cap_obstacles: bool = True
    cap_gates_ahead: int = 0  # Cap only the next n target gates of the race (0: every gate)
    # Gates, "across" mode: in front of the opening (see racing_problem.speed_limit), an offset
    # along the gate normal only moves the crossing point, so only the offset across the opening
    # (horizontal axis of the gate, and z) needs a correction, and only down to gate_slack (opening
    # half width - drone radius - margin). Elsewhere, and with False: 3D bound.
    gate_across: bool = False
    gate_slack: float = 0.08  # [m], used with gate_across
    clearance: float = 0.25  # Soft clearance to poles whose pose is exact [m]
    clearance_gain: float = 0.0  # Extra clearance per metre of pole position uncertainty
    # Gate stands get the soft pole clearance too (their position is as uncertain as the gate's).
    # Without it, a wide berth around a pole can push the drone into the stand of another gate.
    stands: bool = True
    clearance_per_speed: float = 0.0  # Extra clearance per m/s of speed (tracking error) [s]


def randomization_box(config: dict, name: str) -> NDArray:
    """Largest offset per axis (x, y, z) [m] of the level config's randomization ``name``."""
    randomizations = config.env.get("randomizations") or {}
    if name not in randomizations:
        return np.zeros(3)
    rnd = randomizations[name]
    if rnd.fn == "uniform":
        low, high = np.asarray(rnd.kwargs.minval), np.asarray(rnd.kwargs.maxval)
        bound = np.maximum(np.abs(low), np.abs(high))
    elif rnd.fn == "normal":
        bound = 3.0 * np.asarray(rnd.kwargs.get("scale", 1.0))
    else:
        raise ValueError(f"Unknown randomization function {rnd.fn!r} for {name}")
    return np.broadcast_to(bound, (3,)).astype(float)


def randomization_bound(config: dict, name: str, dims: list[int]) -> float:
    """Largest pose offset [m] that the level config's randomization ``name`` can produce."""
    return float(np.linalg.norm(randomization_box(config, name)[dims]))


def gate_correction_across(gates_quat: NDArray, box: NDArray, slack: float) -> NDArray:
    """Largest correction [m] across each gate's opening that a gate offset within box requires.

    The box (x, y, z) is projected onto the gate's horizontal opening axis; z is the vertical axis
    of the opening. Each axis needs a correction only beyond the slack the opening leaves.
    """
    side = R.from_quat(gates_quat).as_matrix()[:, :, 1]  # Horizontal axis of the opening
    horizontal = np.abs(side[:, 0]) * box[0] + np.abs(side[:, 1]) * box[1]
    vertical = np.full_like(horizontal, box[2])
    return np.hypot(np.maximum(horizontal - slack, 0.0), np.maximum(vertical - slack, 0.0))


def reveal_speed(delta: NDArray, sensor_range: float, cfg: PerceptionConfig) -> NDArray:
    """Highest speed at the reveal from which a correction by delta [m] is still possible."""
    v = sensor_range / (cfg.t_react + np.sqrt(2.0 * delta / cfg.a_lat))
    return np.where(delta > 0.0, v, NO_CAP)


def limit_extra_clearance(xy: NDArray, base: NDArray, extra: NDArray) -> NDArray:
    """Extra clearances, limited so that they never close a gap that the base clearances leave.

    An unseen pole next to a known one could otherwise close the only passage: the drone hovers in
    front of it and never gets close enough to see the pole (deadlock). Each object may take at
    most half of the room that every passable gap next to it leaves.

    Args:
        xy: (n, 2) positions of the poles (and gate stands).
        base: (n,) clearance each object needs anyway [m].
        extra: (n,) extra clearance wanted for the pose uncertainty [m].
    """
    if len(xy) < 2:
        return extra
    room = np.linalg.norm(xy[:, None] - xy[None], axis=-1) - base[:, None] - base[None]
    passable = (room > 0.0) & ~np.eye(len(xy), dtype=bool)
    room = np.where(passable, room, np.inf)
    return np.minimum(extra, 0.5 * room.min(axis=1))


class TrackKnowledge:
    """Pose uncertainty of every gate and obstacle, and the safety limits that follow from it."""

    def __init__(self, config: dict, cfg: PerceptionConfig):
        """Read the sensor range and the prior pose uncertainty from the level config."""
        self.cfg = cfg
        self.sensor_range = float(config.env.sensor_range)
        # Gates: the full 3D position counts, the drone has to fly through the opening.
        # Obstacles are vertical poles, only their xy position matters.
        self.gate_box = randomization_box(config, "gate_pos")
        self.gate_prior = randomization_bound(config, "gate_pos", [0, 1, 2])
        self.stand_prior = randomization_bound(config, "gate_pos", [0, 1])  # Vertical, like poles
        self.obstacle_prior = randomization_bound(config, "obstacle_pos", [0, 1])
        if not cfg.aware:
            self.gate_box = np.zeros(3)
            self.gate_prior = self.stand_prior = self.obstacle_prior = 0.0

    def uncertainty(self, obs: dict[str, NDArray]) -> tuple[NDArray, NDArray]:
        """Current pose uncertainty [m] of every gate and every obstacle."""
        gates = np.where(obs["gates_visited"], 0.0, self.gate_prior)
        obstacles = np.where(obs["obstacles_visited"], 0.0, self.obstacle_prior)
        return gates, obstacles

    def gate_correction(self, obs: dict[str, NDArray]) -> NDArray:
        """Correction [m] across each gate's opening its uncertainty may require (gate_across)."""
        correction = gate_correction_across(obs["gates_quat"], self.gate_box, self.cfg.gate_slack)
        return np.where(obs["gates_visited"], 0.0, correction)

    def limits(self, obs: dict[str, NDArray], blocking: NDArray | None = None) -> SafetyLimits:
        """Safety limits for the rollouts of this control step.

        Args:
            obs: Observation of the env.
            blocking: Per pole, whether it blocks the approach line of a gate (see
                racing_problem.pole_line_distance). Such poles keep their speed cap even with
                cap_obstacles=False.
        """
        cfg = self.cfg
        gates, obstacles = self.uncertainty(obs)
        gate_cap = reveal_speed(gates, self.sensor_range, cfg)
        gate_cap_across = gate_cap
        if cfg.gate_across:
            gate_cap_across = reveal_speed(self.gate_correction(obs), self.sensor_range, cfg)
        obstacle_cap = reveal_speed(obstacles, self.sensor_range, cfg)
        if not cfg.cap_obstacles:
            keep = np.zeros(len(obstacle_cap), bool) if blocking is None else blocking
            obstacle_cap = np.where(keep, obstacle_cap, NO_CAP)
        if cfg.cap_gates_ahead > 0:  # Only the gates the drone has to fly through soon
            passed = int(obs["n_gates_passed"])
            ahead = np.asarray(obs["gate_sequence"])[passed : passed + cfg.cap_gates_ahead]
            is_ahead = np.isin(np.arange(len(gate_cap)), ahead)
            gate_cap = np.where(is_ahead, gate_cap, NO_CAP)
            gate_cap_across = np.where(is_ahead, gate_cap_across, NO_CAP)
        # Pole clearances, and the same for gate stands (wider than a pole by size_stand)
        stands = np.where(obs["gates_visited"], 0.0, self.stand_prior)
        size_stand = STAND_HALF_WIDTH - OBSTACLE_RADIUS
        n_obs = len(obstacles)
        xy, base = obs["obstacles_pos"][:, :2], np.full(n_obs, cfg.clearance)
        extra = cfg.clearance_gain * obstacles
        if cfg.stands:
            xy = np.concatenate([xy, obs["gates_pos"][:, :2]])
            base = np.concatenate([base, np.full(len(stands), cfg.clearance + size_stand)])
            extra = np.concatenate([extra, cfg.clearance_gain * stands])
        extra = limit_extra_clearance(xy, base, extra)
        obstacle_clearance = cfg.clearance + extra[:n_obs]
        stand_clearance = cfg.clearance + extra[n_obs:] if cfg.stands else np.zeros(len(stands))
        limits = SafetyLimits(
            v_max=cfg.v_max,
            a_brake=cfg.a_brake,
            reveal_radius=self.sensor_range + cfg.reveal_margin,
            gate_v_cap=gate_cap,
            gate_v_cap_across=gate_cap_across,
            obstacle_v_cap=obstacle_cap,
            obstacle_clearance=obstacle_clearance,
            stand_clearance=stand_clearance,
            clearance_per_speed=cfg.clearance_per_speed,
        )
        return SafetyLimits(*(jnp.asarray(v, dtype=jnp.float32) for v in limits))
