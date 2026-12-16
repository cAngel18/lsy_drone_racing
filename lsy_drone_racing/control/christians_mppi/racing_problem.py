"""The drone racing problem in the form the generic MPPI engine (``mppi_engine.py``) expects.

The engine needs two functions and their parameters:

* ``dynamics(x, u, params)``: One prediction step of the drone model (``drone_model.py``), plus the
  bookkeeping a race needs along a rollout (next gate to pass, crashed or not, input change,
  clearance to gates and poles along the path of the step).
* ``running_cost(x_next, u, params)``: Progress through the gate sequence, collision penalty, soft
  safety margins, speed limit and input regularization.
* ``params``: A ``RacingParams`` pytree with the discretized drone model, the current track
  (``track.py``) and the disturbance estimate. It is rebuilt in every control step.

Both functions also take a ``RacingConfig`` with the cost weights. It is fixed for the lifetime of
the controller, so bind it with ``functools.partial`` before handing the functions to the engine.

Rollout state ``x`` (a ``RolloutState`` pytree):
    drone: [pos(3), rpy(3), vel(3), rpy_rates(3), thrust(1)], the state of the drone model.
    in_gates: The position of the drone in the frame of every gate (see ``track.Location``).
    u_last: The input of the previous step, needed for the smoothness cost.
    du: Input change of the step that led to this state.
    gate: Index into the gate sequence of the next gate to pass (= number of gates passed).
    entered: Whether the drone has flown through the opening of that gate, but is not yet far
        enough behind it for the gate to count (see ``dynamics``).
    crashed: Whether the rollout has hit something so far.
    new_crash: Whether the rollout hit something in the step that led to this state.
    clearance: Soft safety-margin cost along the path of the step that led to this state.

Prediction step and cost weights: the rollouts may use a longer step than the control loop
(``RacingConfig.dt``, see ``mppi_controller.py``). The weights are stated for steps of
``REFERENCE_DT``. Costs that accumulate over time are scaled with the step length, so the total cost
of a flight, and with it the MPPI temperature, does not depend on the prediction step.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from lsy_drone_racing.control.christians_mppi.drone_model import ModelStep, model_step
from lsy_drone_racing.control.christians_mppi.track import (
    Location,
    Target,
    Track,
    distance_to_go,
    frame_distance,
    gate_crossed,
    gate_frame,
    locate,
    obstacle_collision,
    pole_distance,
    target_gate,
)

REFERENCE_DT = 0.02  # Step length for which the cost weights are stated [s]


class RacingConfig(NamedTuple):
    """Settings and cost weights of the racing problem, tuned for lap time on level 3."""

    dt: float = 0.04  # Prediction step of the rollouts [s]
    substeps: int = 2  # Gate frame checks along the path of one prediction step
    max_tilt: float = 1.0  # Roll and pitch command limit [rad]
    # Progress cost: remaining race distance, measured through an entry point in front of each gate
    entry_dist: float = 0.6  # Distance of the entry point in front of the gate [m]
    pass_depth: float = 0.03  # In the rollouts, a gate counts this far behind its plane [m]
    funnel_radius_entry: float = 0.15  # Narrow funnel: re-approach a gate, do not squeeze through
    funnel_radius_gate: float = 0.08
    w_progress: float = 2.2  # Aggressiveness: 2.0 finishes more laps, 2.6 flies faster laps
    # Collisions
    drone_radius: float = 0.09  # The sim collides a 14 cm box, plus margin [m]
    crash_cost: float = 1000.0  # Paid once per rollout at the first collision
    # Soft safety margins
    obstacle_safe_dist: float = 0.32  # Clearance to the poles [m], covers their position tolerance
    w_obstacle: float = 150.0  # Move along with w_progress, about 70 x w_progress
    gate_safe_dist: float = 0.15  # Clearance to the gate frames [m]
    w_gate: float = 1500.0
    z_min: float = 0.15  # Minimum altitude [m]
    w_ground: float = 100.0
    # Speed limit. v_max is the main speed/safety dial. In front of a gate whose true pose is not
    # known yet, the limit drops to v_unseen (see speed_limit)
    v_max: float = 4.0  # [m/s]
    v_unseen: float = 3.25  # Limit within unseen_radius of an unseen target gate [m/s]
    unseen_radius: float = 0.8  # Covers the sensor range plus the gate position tolerance [m]
    a_brake: float = 6.0  # Deceleration of the braking envelope in front of that radius [m/s^2]
    w_speed: float = 10.0
    # Input regularization
    w_tilt: float = 0.1
    w_smooth: tuple[float, float, float, float] = (5.0, 5.0, 0.0, 20.0)  # On input changes


class RolloutState(NamedTuple):
    """State carried through a rollout. See the module docstring for the fields."""

    drone: jax.Array
    in_gates: jax.Array
    u_last: jax.Array
    du: jax.Array
    gate: jax.Array
    entered: jax.Array
    crashed: jax.Array
    new_crash: jax.Array
    clearance: jax.Array


class RacingParams(NamedTuple):
    """Everything the rollout needs that may change from one control step to the next."""

    model: ModelStep  # Drone model, discretized for the prediction step
    track: Track  # Track layout as currently known
    acc_bias: jax.Array  # Estimated unmodelled acceleration [m/s^2]


# region Cost terms


def speed_limit(dist: jax.Array, target: Target, cfg: RacingConfig) -> jax.Array:
    """Allowed speed at the distance ``dist`` from the center of the target gate.

    The environment reveals the true pose of a gate only within sensor range. The drone then has
    to correct its path in the distance that is left, and how far it can still shift sideways
    depends on its speed: at 4 m/s about 5 cm, at 3.25 m/s about 10 cm (drone model, one control
    step of reaction time). So as long as the target gate is unseen, the speed is limited to
    ``v_unseen`` within ``unseen_radius`` of it. Farther away, the limit is the speed from which the
    drone can still brake to ``v_unseen`` with ``a_brake`` before it reaches that radius:

        v(d) = sqrt(v_unseen^2 + 2 a_brake (d - unseen_radius))

    Once the gate has been in sensor range, the limit is ``v_max`` again.
    """
    brake_dist = jnp.maximum(dist - cfg.unseen_radius, 0.0)
    envelope = jnp.sqrt(cfg.v_unseen**2 + 2.0 * cfg.a_brake * brake_dist)
    unseen = (target.unseen > 0.5) & ~target.finished
    return jnp.where(unseen, jnp.minimum(envelope, cfg.v_max), cfg.v_max)


def clearance_cost(
    frame_dist: jax.Array, pole_dist: jax.Array, height: jax.Array, track: Track, cfg: RacingConfig
) -> jax.Array:
    """Quadratic penalty for coming closer to gate frames and poles than the safety margins.

    Args:
        frame_dist: Distance to every gate frame at several points of the step, (substeps, n_gates).
        pole_dist: Horizontal distance to every pole at the end of the step, (n_obstacles,).
        height: Altitude at the end of the step.
        track: Track layout.
        cfg: Cost weights.
    """
    frame = jnp.mean(jnp.sum(jnp.maximum(cfg.gate_safe_dist - frame_dist, 0.0) ** 2, axis=-1))
    below_top = height < track.obstacles_pos[:, 2] + cfg.obstacle_safe_dist
    pole = jnp.sum(jnp.maximum(cfg.obstacle_safe_dist - pole_dist, 0.0) ** 2 * below_top)
    return cfg.w_gate * frame + cfg.w_obstacle * pole


# region MPPI interface


def initial_state(
    drone: jax.Array, u_last: jax.Array, gates_passed: jax.Array, track: Track
) -> RolloutState:
    """Rollout start state from the drone state, the last command and the race progress."""
    return RolloutState(
        drone=drone,
        in_gates=locate(drone[:3], track).in_gates,
        u_last=u_last,
        du=jnp.zeros_like(u_last),
        gate=gates_passed,
        entered=jnp.array(False),
        crashed=jnp.array(False),
        new_crash=jnp.array(False),
        clearance=jnp.float32(0.0),
    )


def dynamics(
    x: RolloutState, u: jax.Array, params: RacingParams, cfg: RacingConfig
) -> RolloutState:
    """Advance the drone by one prediction step and record the race events of that step."""
    track = params.track
    drone = model_step(x.drone, u, params.model, params.acc_bias)
    start, end = Location(x.drone[:3], x.in_gates), locate(drone[:3], track)

    # The environment counts a gate when the drone crosses its plane through the opening. In the
    # rollouts the gate only counts once the drone is also pass_depth behind the plane. On level 3
    # most gates are followed by a turn back. Without the margin, the plan then crosses the plane
    # by a millimetre and backs out, and a drone that is slightly off never passes. A few
    # centimetres are enough. A larger margin sends the drone deeper into the gate and costs
    # finished laps (10 cm: about 6 points)
    target = target_gate(x.gate, track)
    depth, _ = gate_frame(end, target)
    entered = (x.entered | gate_crossed(start, end, target)) & (depth >= 0.0)
    passed = entered & (depth >= cfg.pass_depth) & ~x.crashed

    # Gate frames: at racing speed a prediction step is about as long as a frame is thick, and
    # the safety margin around a frame is narrow. So the distance to the frames is evaluated at
    # several points along the path of the step, the last one is its end. The position in a gate
    # frame is linear in the position and can be interpolated
    fractions = jnp.arange(1, cfg.substeps + 1)[:, None, None] / cfg.substeps
    frame_dist = frame_distance(start.in_gates + fractions * (end.in_gates - start.in_gates))
    # Stands, poles and the flight space are wide enough to be checked at the end of the step
    pole_dist = pole_distance(end.pos, track)
    hit = jnp.any(frame_dist < cfg.drone_radius)
    hit |= obstacle_collision(end, pole_dist, track, cfg.drone_radius)
    return RolloutState(
        drone=drone,
        in_gates=end.in_gates,
        u_last=u,
        du=u - x.u_last,
        gate=x.gate + passed,
        entered=entered & ~passed,
        crashed=x.crashed | hit,
        new_crash=hit & ~x.crashed,
        clearance=clearance_cost(frame_dist, pole_dist, end.pos[2], track, cfg),
    )


def running_cost(
    x: RolloutState, u: jax.Array, params: RacingParams, cfg: RacingConfig
) -> jax.Array:
    """Cost of the prediction step that applied u and led to x."""
    target = target_gate(x.gate, params.track)
    along, yz = gate_frame(Location(x.drone[:3], x.in_gates), target)
    progress = cfg.w_progress * distance_to_go(
        along,
        yz,
        x.entered,
        target,
        cfg.entry_dist,
        cfg.pass_depth,
        cfg.funnel_radius_entry,
        cfg.funnel_radius_gate,
    )
    gate_dist = jnp.sqrt(along**2 + jnp.sum(yz**2))
    too_fast = jnp.linalg.norm(x.drone[6:9]) - speed_limit(gate_dist, target, cfg)
    speeding = cfg.w_speed * jnp.maximum(too_fast, 0.0) ** 2
    too_low = cfg.w_ground * jnp.maximum(cfg.z_min - x.drone[2], 0.0) ** 2
    tilt = cfg.w_tilt * (u[0] ** 2 + u[1] ** 2)
    input_change = jnp.sum(jnp.asarray(cfg.w_smooth) * x.du**2)

    # Costs per unit of time grow with the step length. The input change of one step grows with the
    # step length as well (for a given rate of change), so its sum over the horizon has to shrink
    time_weight = cfg.dt / REFERENCE_DT
    cost = time_weight * (progress + x.clearance + speeding + too_low + tilt)
    cost += input_change / time_weight
    cost += cfg.crash_cost * x.new_crash
    return cost
