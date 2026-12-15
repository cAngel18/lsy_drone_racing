"""The drone racing problem in the form the generic MPPI engine (``mppi_engine.py``) expects.

This module provides the three ingredients of the engine:

* ``dynamics(x, u, params)``: One of the identified drone models of Crazyflow (``so_rpy``,
  ``so_rpy_rotor`` or ``so_rpy_rotor_drag``), plus the bookkeeping a race needs along a rollout
  (next gate to pass, crashed or not, input change).
* ``running_cost(x_next, u, params)``: Progress through the gate sequence, collision penalties,
  soft safety margins and input regularization.
* ``params``: A ``RacingParams`` pytree with the model parameters, the current (sensed) track
  layout and the disturbance estimate. It is rebuilt from the observation in every control step.

Both functions also take a ``RacingConfig`` with the cost weights. It is fixed for the lifetime of
the controller, so bind it with ``functools.partial`` before handing the functions to the engine.

Rollout state ``x`` (a ``RolloutState`` pytree):
    drone: [pos(3), rpy(3), vel(3), rpy_rates(3), thrust(1)], the state of the drone model.
    u_last: The input of the previous step, needed for the smoothness cost.
    du: Input change of the step that led to this state.
    gate: Index into the gate sequence of the next gate to pass (= number of gates passed).
    crashed: Whether the rollout has hit something so far.
    new_crash: Whether the rollout hit something in the step that led to this state.
    t: Number of rollout steps taken so far.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.utils.rotation import ang_vel2rpy_rates
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Collision geometry from lsy_drone_racing/envs/assets/{gate,obstacle}.xml, expressed in the gate
# frame. Gates are passed along their local x-axis, the frame lies in the local y-z plane.
GATE_INNER = 0.2  # Half width of the gate opening [m]
GATE_OUTER = 0.36  # Half width of the outer frame [m]
GATE_HALF_THICKNESS = 0.01  # [m]
STAND_HALF_WIDTH = 0.05  # The stand below each gate [m]
OBSTACLE_RADIUS = 0.015  # Obstacles are thin vertical poles [m]
FUNNEL_OFFSET_WEIGHT = 5.0  # Funnel search: 1 cm aim offset counts like 0.05 rad tilt [rad/m]
FUNNEL_CLEARANCE_MARGIN = 0.03  # See relaxed_pole_clearance [m]


class RacingConfig(NamedTuple):
    """Model settings and cost weights of the racing problem."""

    dt: float = 0.02  # Rollout step length [s], set to plan_step / env freq
    # Control periods per rollout step (MPPIConfig.plan_step). The running cost is a sum over the
    # steps, so it is scaled to keep the same weight per second (input changes: per change rate).
    plan_step: int = 1
    max_tilt: float = 0.6  # Roll and pitch command limit [rad]
    # Progress cost: remaining race distance, measured through an entry point in front of each gate
    entry_dist: float = 0.4  # Distance of the entry point in front of the gate [m]
    funnel_radius_entry: float = 0.25  # Radius of the approach funnel at the entry point [m]
    funnel_radius_gate: float = 0.1  # Radius of the approach funnel at the gate [m]
    # Tilted funnel: if a pole stands within funnel_clearance of the straight approach line, the
    # funnel axis is turned about the vertical through the gate center (up to funnel_max_tilt).
    funnel_max_tilt: float = 0.8  # [rad], 0 disables tilting
    funnel_tilt_step: float = 0.1  # [rad]
    # Max. shift of the aim point in the opening [m], 0 disables. Keep it <= GATE_INNER -
    # gate_safe_dist, otherwise the aim point itself violates the soft gate-frame margin.
    funnel_max_offset: float = 0.04
    funnel_offset_step: float = 0.04  # [m]
    funnel_clearance: float = 0.25  # Required xy distance of every pole to the approach line [m]
    # If even the best approach line passes a pole closer than funnel_clearance, lower that pole's
    # soft clearance to what the line achieves (minus a margin). Otherwise the pole and gate-frame
    # margins cannot both be met, the soft costs fight, and the drone hovers in front of the gate.
    funnel_relax_clearance: bool = True
    # Soft funnel wall: outside the funnel (but between entry plane and gate), the distance is at
    # most the straight distance to the gate + funnel_side_cost * distance outside the funnel. 0:
    # hard wall (via the entry point), which rewards diving into the narrow end from the side.
    funnel_side_cost: float = 0.0
    w_progress: float = 1.0
    # Terminal value: continue the progress cost for terminal_steps more steps at the final
    # velocity (see terminal_cost). Credits speed towards the target at the end of the horizon,
    # which the running cost alone ignores. 0 disables the terminal cost.
    terminal_steps: int = 0
    # Progress weight along the horizon: w_progress * (1 + progress_ramp * (2 t / horizon - 1)),
    # same mean. > 0 weights where the rollout ends up more than how early it gets there (the
    # telescoping gate-progress objective of Zhao et al. 2025 is the extreme, terminal-only case).
    progress_ramp: float = 0.0
    horizon: int = 45  # Rollout steps, set by the controller from MPPI_SETTINGS
    # Collisions
    drone_radius: float = 0.07  # Used for collision checks [m]
    crash_cost: float = 1000.0  # Paid once per rollout at the first collision
    # Soft safety margins. Pole clearance and speed limit depend on what the drone knows about the
    # track and are part of the params (``SafetyLimits``, computed in perception.py).
    w_obstacle: float = 100.0
    gate_safe_dist: float = 0.15  # Clearance to the gate frames [m]
    w_gate: float = 100.0
    z_min: float = 0.15  # Minimum altitude [m]
    w_ground: float = 100.0
    w_speed: float = 10.0
    # Input regularization
    w_tilt: float = 0.5
    w_smooth: tuple[float, float, float, float] = (5.0, 5.0, 0.0, 20.0)  # On input changes


class RolloutState(NamedTuple):
    """State carried through a rollout. See the module docstring for the fields."""

    drone: jax.Array
    u_last: jax.Array
    du: jax.Array
    gate: jax.Array
    crashed: jax.Array
    new_crash: jax.Array
    t: jax.Array


class SafetyLimits(NamedTuple):
    """Situation-dependent speed limit and pole clearance, recomputed in every control step.

    perception.py derives them from how well the drone knows each gate and obstacle. They are
    traced arguments of the jitted MPPI step, so new values never trigger a recompile.
    """

    v_max: jax.Array  # Speed limit where the track is known [m/s]
    a_brake: jax.Array  # Deceleration of the braking envelope towards unknown objects [m/s^2]
    reveal_radius: jax.Array  # xy distance to an unknown object at which its cap must hold [m]
    gate_v_cap: jax.Array  # (n_gates,) Speed cap at the reveal radius of each gate [m/s]
    gate_v_cap_across: jax.Array  # (n_gates,) Same, but in front of the opening (see speed_limit)
    obstacle_v_cap: jax.Array  # (n_obstacles,) Same for the poles
    obstacle_clearance: jax.Array  # (n_obstacles,) Soft clearance to each pole at zero speed [m]
    stand_clearance: jax.Array  # (n_gates,) Same for the stand below each gate (a pole as well)
    clearance_per_speed: jax.Array  # Extra pole clearance per m/s of rollout speed [s]


class RacingParams(NamedTuple):
    """Everything the rollout needs that may change from one control step to the next."""

    model: dict[str, jax.Array]  # Drone model parameters, see load_model_params
    track: dict[str, jax.Array]  # Track layout, see build_track
    acc_bias: jax.Array  # Estimated unmodelled acceleration [m/s^2]
    limits: SafetyLimits  # Speed limit and clearances, see perception.py


# region Model


def load_model_params(drone: str, dynamics: str = "so_rpy_rotor_drag") -> dict[str, jax.Array]:
    """Identified parameters of the given drone, e.g. "cf21B_500", for one of Crazyflow's models.

    ``dynamics`` is "so_rpy", "so_rpy_rotor" (adds a thrust lag) or "so_rpy_rotor_drag" (adds a
    thrust lag and drag). Effects that a model does not have are switched off here (infinitely
    fast thrust, zero drag), so ``model_step`` covers all three.
    """
    p = load_params(Dynamics(dynamics), drone)
    keys = ("mass", "gravity_vec", "acc_coef", "cmd_f_coef")
    keys += ("rpy_coef", "rpy_rates_coef", "cmd_rpy_coef")
    model = {k: jnp.asarray(p[k], dtype=jnp.float32) for k in keys}
    # The fitted yaw settles at 0.88x its command (-cmd_rpy_coef / rpy_coef), the sim's yaw exactly
    # at the command. Irrelevant near yaw 0, but a held yaw of 1.5 rad would be off by 0.2 rad and
    # turn every predicted roll/pitch acceleration with it. Roll and pitch keep their fitted gain
    # (0.89), which predicts the flown positions better than 1.
    rpy_dc_gain = jnp.array([1.0, 1.0, 1.0 / (-model["cmd_rpy_coef"][2] / model["rpy_coef"][2])])
    model["cmd_rpy_coef"] = model["cmd_rpy_coef"] * rpy_dc_gain
    model["thrust_dyn_coef"] = jnp.float32(p.get("thrust_dyn_coef", np.inf))  # [1/s]
    model["drag_matrix"] = jnp.asarray(p.get("drag_matrix", np.zeros((3, 3))), dtype=jnp.float32)
    model["thrust_min"] = jnp.float32(4 * p["thrust_min"])  # Collective thrust limits [N]
    model["thrust_max"] = jnp.float32(4 * p["thrust_max"])
    return model


def hover_thrust(model: dict[str, jax.Array]) -> float:
    """Collective thrust command that keeps the drone hovering."""
    weight = model["mass"] * -model["gravity_vec"][2]
    return float((weight - model["acc_coef"]) / model["cmd_f_coef"])

# TODO: hier das mit dem thrust nochmal verstehen, wieso nicht umrechnung wie in hover_thrust
def input_bounds(model: dict[str, jax.Array], cfg: RacingConfig) -> tuple[tuple, tuple]:
    """Lower and upper bounds of the attitude command [roll, pitch, yaw, thrust].

    The env clips the yaw command to +-pi/2 (``build_action_space``), so the rollouts must too.
    """
    u_min = (-cfg.max_tilt, -cfg.max_tilt, -np.pi / 2, float(model["thrust_min"]))
    u_max = (cfg.max_tilt, cfg.max_tilt, np.pi / 2, float(model["thrust_max"]))
    return u_min, u_max


def obs_to_drone_state(obs: dict[str, NDArray[np.floating]], thrust: float) -> jax.Array:
    """Convert the observation into the model state [pos, rpy, vel, rpy_rates, thrust].

    The thrust that the rotors currently produce is not observed, so the caller passes its estimate.
    """
    rpy = R.from_quat(obs["quat"]).as_euler("xyz")
    rpy_rates = ang_vel2rpy_rates(obs["quat"], obs["ang_vel"])
    x = np.concatenate([obs["pos"], rpy, obs["vel"], rpy_rates, [thrust]])
    return jnp.asarray(x, dtype=jnp.float32)


def rotation_matrix(rpy: jax.Array) -> jax.Array:
    """Rotation from the body to the world frame, matches R.from_euler("xyz", rpy).as_matrix().

    Written out by hand so that jax.jit can trace it. The third column is the thrust direction.
    """
    cr, sr = jnp.cos(rpy[0]), jnp.sin(rpy[0])
    cp, sp = jnp.cos(rpy[1]), jnp.sin(rpy[1])
    cy, sy = jnp.cos(rpy[2]), jnp.sin(rpy[2])
    return jnp.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )

# TODO: try to understand model
def model_step(
    x: jax.Array, u: jax.Array, model: dict, acc_bias: jax.Array, dt: float
) -> jax.Array:
    """One semi-implicit Euler step of the drone model (``crazyflow.dynamics.so_rpy_rotor_drag``).

    Roll, pitch and yaw follow their commands as a fitted second-order system. The thrust follows
    its command as a first-order lag (rotor spin-up), and a drag force that is linear in the body
    velocity slows the drone down. With the parameters of ``so_rpy`` or ``so_rpy_rotor`` the
    missing effects vanish, see load_model_params.

    Args:
        x: State [pos(3), rpy(3), vel(3), rpy_rates(3), thrust(1)].
        u: Command [roll, pitch, yaw, thrust], the env's attitude action format.
        model: Model parameters from load_model_params.
        acc_bias: Estimated unmodelled acceleration [m/s^2].
        dt: Step length [s].
    """
    pos, rpy, vel, rpy_rates, thrust = x[0:3], x[3:6], x[6:9], x[9:12], x[12]
    rpy_acc = (
        model["rpy_coef"] * rpy
        + model["rpy_rates_coef"] * rpy_rates
        + model["cmd_rpy_coef"] * u[:3]
    )
    rpy_rates = rpy_rates + dt * rpy_acc
    rpy = rpy + dt * rpy_rates
    # The command is constant during the step, so the lag has an exact solution. The force uses
    # the average thrust of the step. Without a lag (so_rpy) both equal the command.
    k = model["thrust_dyn_coef"]
    decay = jnp.exp(-k * dt)
    thrust_next = u[3] + (thrust - u[3]) * decay
    thrust_mean = u[3] + (thrust - u[3]) * (1.0 - decay) / (k * dt)
    rot = rotation_matrix(rpy)
    force = (model["acc_coef"] + model["cmd_f_coef"] * thrust_mean) * rot[:, 2]
    force = force + rot @ (model["drag_matrix"] @ (rot.T @ vel))  # Drag acts in the body frame
    acc = force / model["mass"] + model["gravity_vec"] + acc_bias
    vel = vel + dt * acc
    pos = pos + dt * vel
    return jnp.concatenate([pos, rpy, vel, rpy_rates, thrust_next[None]])


# region Track


def build_track(
    obs: dict[str, NDArray[np.floating]],
    pos_low: NDArray[np.floating],
    pos_high: NDArray[np.floating],
    cfg: RacingConfig,
) -> dict[str, jax.Array]:
    """Track layout from the current observation. Computed with numpy, outside of jit.

    Gates and obstacles are needed in two forms: all gates for collision checks, and the gates in
    the order of the race ("passes", one entry per gate in the sequence) for progress and gate
    passing. Shapes and dtypes are always the same, so the jitted MPPI step never recompiles.
    """
    gates_pos = np.asarray(obs["gates_pos"], dtype=np.float32)
    gates_rot = R.from_quat(obs["gates_quat"]).as_matrix().astype(np.float32)
    seq = np.asarray(obs["gate_sequence"], dtype=np.int32)
    direction = np.asarray(obs["gate_sequence_direction"], dtype=np.float32)

    obstacles_pos = np.asarray(obs["obstacles_pos"], dtype=np.float32)

    pass_pos, pass_rot = gates_pos[seq], gates_rot[seq]
    pass_normal = pass_rot[:, :, 0] * direction[:, None]  # Points in the passing direction
    # Where the drone comes from before each pass: the previous gate, or its position for the first
    came_from = np.concatenate([np.asarray(obs["pos"], np.float32)[None], pass_pos[:-1]])
    pass_side = pass_rot[:, :, 1]  # Horizontal axis of the gate opening
    pass_axis, pass_aim = approach_lines(
        pass_pos, pass_normal, pass_side, came_from, obstacles_pos, cfg
    )
    pass_entry = pass_aim - cfg.entry_dist * pass_axis
    pole_line_dist = pole_line_distance(pass_entry, pass_aim, obstacles_pos)
    pole_clearance_cap = relaxed_pole_clearance(pole_line_dist, cfg)

    # remaining[k]: path length from the center of pass k to the finish. The path leads from each
    # gate center through the entry point of the next gate to its center.
    segments = np.linalg.norm(pass_entry[1:] - pass_pos[:-1], axis=-1) + cfg.entry_dist
    remaining = np.append(np.cumsum(segments[::-1])[::-1], 0.0)

    track = {
        "gates_pos": gates_pos,
        "gates_rot": gates_rot,
        "pass_pos": pass_pos,
        "pass_rot": pass_rot,
        "pass_dir": direction,
        "pass_entry": pass_entry,
        "pass_axis": pass_axis,
        "pass_aim": pass_aim,
        "pole_line_dist": pole_line_dist,
        "pole_clearance_cap": pole_clearance_cap,
        "remaining": remaining,
        "obstacles_pos": obstacles_pos,
        "pos_low": np.asarray(pos_low),
        "pos_high": np.asarray(pos_high),
    }
    return {k: jnp.asarray(v, dtype=jnp.float32) for k, v in track.items()}


def _segment_distance_xy(points: NDArray, a: NDArray, b: NDArray) -> NDArray:
    """Horizontal distance of every point (n, 3) to the segment a -> b."""
    p, a, b = points[:, :2], a[:2], b[:2]
    ab = b - a
    t = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=-1)


def approach_lines(
    pass_pos: NDArray,
    pass_normal: NDArray,
    pass_side: NDArray,
    came_from: NDArray,
    obstacles_pos: NDArray,
    cfg: RacingConfig,
) -> tuple[NDArray, NDArray]:
    """Approach line of every pass: its direction (axis) and the point it aims at in the opening.

    By default the funnel runs along the gate normal through the gate center. A pole within
    funnel_clearance of the line from the entry point to the aim point blocks it: the progress cost
    would pull the drone through the pole, or into a hover in front of it (local minimum). Then all
    combinations of a tilt about the vertical (up to funnel_max_tilt) and an aim offset along the
    gate's horizontal axis (up to funnel_max_offset) are scored, and the smallest change that clears
    every pole is used (change = |tilt| + FUNNEL_OFFSET_WEIGHT |offset|; ties: the entry point
    closer to where the drone comes from). If nothing clears, the line with the largest clearance is
    used.
    """
    axes, aims = pass_normal.copy(), pass_pos.copy()
    if (cfg.funnel_max_tilt <= 0.0 and cfg.funnel_max_offset <= 0.0) or len(obstacles_pos) == 0:
        return axes, aims
    n_t = int(round(max(cfg.funnel_max_tilt, 0.0) / cfg.funnel_tilt_step))
    n_o = int(round(max(cfg.funnel_max_offset, 0.0) / cfg.funnel_offset_step))
    tilts = np.arange(-n_t, n_t + 1) * cfg.funnel_tilt_step
    offsets = np.arange(-n_o, n_o + 1) * cfg.funnel_offset_step
    for k in range(len(pass_pos)):
        center, normal, side = pass_pos[k], pass_normal[k], pass_side[k]
        entry = center - cfg.entry_dist * normal
        if _segment_distance_xy(obstacles_pos, entry, center).min() >= cfg.funnel_clearance:
            continue  # Nothing in the way: keep the straight funnel
        best, best_key = None, None
        for t in tilts:
            c, s = np.cos(t), np.sin(t)
            axis = np.array([c * normal[0] - s * normal[1], s * normal[0] + c * normal[1],
                             normal[2]], dtype=np.float32)
            for o in offsets:
                aim = center + o * side
                entry = aim - cfg.entry_dist * axis
                clear = _segment_distance_xy(obstacles_pos, entry, aim).min()
                change = abs(t) + FUNNEL_OFFSET_WEIGHT * abs(o)
                detour = np.linalg.norm((entry - came_from[k])[:2])
                # Clearing lines first (smallest change, then shortest detour), else max clearance
                key = (0, change, detour) if clear >= cfg.funnel_clearance else (1, -clear, change)
                if best_key is None or key < best_key:
                    best, best_key = (axis, aim), key
        axes[k], aims[k] = best
    return axes, aims


def pole_line_distance(pass_entry: NDArray, pass_aim: NDArray, obstacles_pos: NDArray) -> NDArray:
    """Xy distance [m] of each pole to the nearest approach line (entry point to aim point).

    A pole closer than funnel_clearance blocks the approach of a gate: the drone cannot keep a wide
    berth from it, see relaxed_pole_clearance and perception.PerceptionConfig.cap_obstacles.
    """
    dist = np.full(len(obstacles_pos), 1e3, dtype=np.float32)
    for entry, aim in zip(pass_entry, pass_aim):
        dist = np.minimum(dist, _segment_distance_xy(obstacles_pos, entry, aim))
    return dist


def relaxed_pole_clearance(line_dist: NDArray, cfg: RacingConfig) -> NDArray:
    """Upper bound of each pole's soft clearance (large = no bound), see funnel_relax_clearance.

    A pole closer than funnel_clearance to the (already adapted) approach line of some pass gets the
    distance that line keeps from it, minus FUNNEL_CLEARANCE_MARGIN, but at least the collision
    distance plus FUNNEL_CLEARANCE_MARGIN. The hard collision check is not affected.
    """
    cap = np.full(len(line_dist), 1e3, dtype=np.float32)
    if not cfg.funnel_relax_clearance:
        return cap
    floor = cfg.drone_radius + OBSTACLE_RADIUS + FUNNEL_CLEARANCE_MARGIN
    relaxed = np.maximum(line_dist - FUNNEL_CLEARANCE_MARGIN, floor)
    return np.where(line_dist < cfg.funnel_clearance, relaxed, cap).astype(np.float32)


def n_passes(track: dict[str, jax.Array]) -> int:
    """Number of gate passes in the race (static, known at trace time)."""
    return track["pass_pos"].shape[0]


def gate_local(pos: jax.Array, k: jax.Array, track: dict) -> tuple[jax.Array, jax.Array]:
    """Position in the frame of pass k: 
    returns (signed distance along the passing direction/perpendicular to the gate, 
    y-z/parallel to the gate)."""
    k = jnp.minimum(k, n_passes(track) - 1)
    local = track["pass_rot"][k].T @ (pos - track["pass_pos"][k])
    return local[0] * track["pass_dir"][k], local[1:]


def gates_local(pos: jax.Array, track: dict) -> jax.Array:
    """Position in the frame of every gate, shape (n_gates, 3). Used for collision."""
    return jnp.einsum("gji,gj->gi", track["gates_rot"], pos - track["gates_pos"])  # R^T (p - c)


# region Cost terms

# TODO: revisit
def distance_to_go(pos: jax.Array, k: jax.Array, track: dict, cfg: RacingConfig) -> jax.Array:
    """Remaining race distance when pass k is the next target.

    Inside a funnel in front of the gate we measure the distance to the gate center. Outside of
    it, we measure the distance to the entry point in front of the gate plus the distance from the
    entry point to the gate. This keeps the drone from approaching gates from the side, and the
    cost is (almost) continuous when a gate is passed and the target switches to the next one.
    """
    kc = jnp.minimum(k, n_passes(track) - 1)
    # Funnel frame: along the approach axis towards the aim point (the gate normal through the gate
    # center, or tilted / shifted in the opening around a pole, see approach_lines)
    center, entry = track["pass_aim"][kc], track["pass_entry"][kc]
    axis = track["pass_axis"][kc]
    along = jnp.dot(pos - center, axis)
    lateral = jnp.linalg.norm(pos - center - along * axis)

    frac = jnp.clip(-along / cfg.entry_dist, 0.0, 1.0)  # 0 at the gate, 1 at the entry point
    radius = cfg.funnel_radius_gate + (cfg.funnel_radius_entry - cfg.funnel_radius_gate) * frac
    in_zone = (along > -cfg.entry_dist) & (along <= 0.0)
    in_funnel = in_zone & (lateral < radius)
    via_entry = jnp.linalg.norm(pos - entry) + cfg.entry_dist
    direct = jnp.linalg.norm(pos - center)
    to_gate = jnp.where(in_funnel, direct, via_entry)
    if cfg.funnel_side_cost > 0.0:  # Continuous at the side wall, see RacingConfig
        side = direct + cfg.funnel_side_cost * jnp.maximum(lateral - radius, 0.0)
        to_gate = jnp.where(in_zone, jnp.minimum(side, via_entry), via_entry)
    return jnp.where(k >= n_passes(track), 0.0, to_gate + track["remaining"][kc])

# TODO: revisit
def gate_passed(pos_prev: jax.Array, pos: jax.Array, k: jax.Array, track: dict) -> jax.Array:
    """Whether the segment pos_prev -> pos passes through the opening of pass k correctly."""
    x0, yz0 = gate_local(pos_prev, k, track)
    x1, yz1 = gate_local(pos, k, track)
    crossed = (x0 < 0.0) & (x1 >= 0.0)
    alpha = -x0 / jnp.where(crossed, x1 - x0, 1.0)  # Interpolate the plane intersection
    yz = yz0 + alpha * (yz1 - yz0)
    return crossed & jnp.all(jnp.abs(yz) < GATE_INNER) & (k < n_passes(track))

# TODO: revisit
def collision(pos: jax.Array, track: dict, cfg: RacingConfig) -> jax.Array:
    """Collision with any gate frame, gate stand, obstacle pole, or the safety limits."""
    r = cfg.drone_radius
    local = gates_local(pos, track)
    ax, ay, z = jnp.abs(local[:, 0]), jnp.abs(local[:, 1]), local[:, 2]
    square_dist = jnp.maximum(ay, jnp.abs(z))  # Gates are square, so use the inf-norm
    frame = (
        (ax < GATE_HALF_THICKNESS + r)
        & (square_dist > GATE_INNER - r)
        & (square_dist < GATE_OUTER + r)
    )
    stand = (ax < STAND_HALF_WIDTH + r) & (ay < STAND_HALF_WIDTH + r) & (z < -GATE_OUTER)

    obstacles = track["obstacles_pos"]
    d_pole = jnp.linalg.norm(pos[:2] - obstacles[:, :2], axis=-1)
    pole = (d_pole < OBSTACLE_RADIUS + r) & (pos[2] < obstacles[:, 2] + r)

    out_of_bounds = jnp.any(pos < track["pos_low"]) | jnp.any(pos > track["pos_high"])
    return jnp.any(frame | stand) | jnp.any(pole) | out_of_bounds


def speed_limit(pos: jax.Array, track: dict, limits: SafetyLimits) -> jax.Array:
    """Allowed speed at pos: v_max, lowered in front of objects whose pose is not known yet.

    Each object i has a cap v_i that must hold when the drone reaches the reveal radius r around
    it (known objects have v_i >= v_max, i.e. no effect). Farther away, the limit is the speed from
    which the drone can still brake to v_i before reaching r:

        v_lim_i(d) = sqrt(v_i^2 + 2 a_brake max(d - r, 0)),   d = xy distance to object i

    The envelope matters because the 0.6 s horizon is too short to see the need to brake from
    high speed on its own: from 4 m/s to 1.8 m/s at 6 m/s^2 takes 0.37 s and 1.1 m.

    A gate has two caps: gate_v_cap_across holds where pos is in a 45 deg cone in front of (or
    behind) the opening: laterally within its half width at the gate plane, wider farther away.
    A drone flying through the opening only has to correct for the gate's offset across the
    opening. Anywhere else, e.g. swinging around the frame to reach the entry side, every direction
    of the offset matters, so gate_v_cap holds.
    """
    d_gate = jnp.linalg.norm(pos[:2] - track["gates_pos"][:, :2], axis=-1)
    d_pole = jnp.linalg.norm(pos[:2] - track["obstacles_pos"][:, :2], axis=-1)
    d = jnp.concatenate([d_gate, d_pole])
    local = gates_local(pos, track)
    in_front = jnp.abs(local[:, 1]) < GATE_INNER + jnp.abs(local[:, 0])
    gate_cap = jnp.where(in_front, limits.gate_v_cap_across, limits.gate_v_cap)
    v_cap = jnp.concatenate([gate_cap, limits.obstacle_v_cap])
    excess = jnp.maximum(d - limits.reveal_radius, 0.0)
    envelope = jnp.sqrt(v_cap**2 + 2.0 * limits.a_brake * excess)
    return jnp.minimum(limits.v_max, envelope.min())


def safety_cost(
    pos: jax.Array, vel: jax.Array, track: dict, limits: SafetyLimits, cfg: RacingConfig
) -> jax.Array:
    """Quadratic penalties for coming too close to poles, gate frames,
    the ground, or too fast. (soft penalties)"""
    obstacles = track["obstacles_pos"]
    speed = jnp.linalg.norm(vel)
    # The tracking error grows with speed, so fast rollouts have to keep more distance to the poles
    clearance = limits.obstacle_clearance + limits.clearance_per_speed * speed
    clearance = jnp.minimum(clearance, track["pole_clearance_cap"])  # Tight gate approaches
    d_pole = jnp.linalg.norm(pos[:2] - obstacles[:, :2], axis=-1)
    below_top = pos[2] < obstacles[:, 2] + clearance
    pole = jnp.sum(jnp.maximum(clearance - d_pole, 0.0) ** 2 * below_top)

    # The stand below each gate is a pole too (a 10 cm column from the floor to the frame). Its
    # distance is measured like a pole's (center of a pole of OBSTACLE_RADIUS on its surface).
    local = gates_local(pos, track)
    out_x = jnp.maximum(jnp.abs(local[:, 0]) - STAND_HALF_WIDTH, 0.0)
    out_y = jnp.maximum(jnp.abs(local[:, 1]) - STAND_HALF_WIDTH, 0.0)
    d_stand = jnp.sqrt(out_x**2 + out_y**2) + OBSTACLE_RADIUS
    stand_clearance = limits.stand_clearance + limits.clearance_per_speed * speed
    below_frame = local[:, 2] < -GATE_OUTER
    pole = pole + jnp.sum(jnp.maximum(stand_clearance - d_stand, 0.0) ** 2 * below_frame)

    # Distance to the square frame of each gate: in the gate plane, then combined with the offset
    square_dist = jnp.maximum(jnp.abs(local[:, 1]), jnp.abs(local[:, 2]))
    in_plane = jnp.maximum(jnp.maximum(GATE_INNER - square_dist, square_dist - GATE_OUTER), 0.0)
    d_frame = jnp.sqrt(local[:, 0] ** 2 + in_plane**2)
    frame = jnp.sum(jnp.maximum(cfg.gate_safe_dist - d_frame, 0.0) ** 2)

    ground = jnp.maximum(cfg.z_min - pos[2], 0.0) ** 2
    too_fast = jnp.maximum(speed - speed_limit(pos, track, limits), 0.0) ** 2
    return (
        cfg.w_obstacle * pole + cfg.w_gate * frame + cfg.w_ground * ground + cfg.w_speed * too_fast
    )


# region MPPI interface


def initial_state(drone: jax.Array, u_last: jax.Array, gates_passed: int) -> RolloutState:
    """Rollout start state from the measured drone state and the last applied input."""
    return RolloutState(
        drone=drone,
        u_last=jnp.asarray(u_last, dtype=jnp.float32),
        du=jnp.zeros(4, dtype=jnp.float32),
        gate=jnp.int32(gates_passed),
        crashed=jnp.array(False),
        new_crash=jnp.array(False),
        t=jnp.int32(0),
    )


def dynamics(
    x: RolloutState, u: jax.Array, params: RacingParams, cfg: RacingConfig
) -> RolloutState:
    """Advance the drone by one step and record the race events of that step."""
    drone = model_step(x.drone, u, params.model, params.acc_bias, cfg.dt)
    pos_prev, pos = x.drone[:3], drone[:3]
    passed = gate_passed(pos_prev, pos, x.gate, params.track) & ~x.crashed
    hit = collision(pos, params.track, cfg)
    return RolloutState(
        drone=drone,
        u_last=u,
        du=u - x.u_last,
        gate=x.gate + passed,
        crashed=x.crashed | hit,
        new_crash=hit & ~x.crashed,
        t=x.t + 1,
    )


def running_cost(
    x: RolloutState, u: jax.Array, params: RacingParams, cfg: RacingConfig
) -> jax.Array:
    """Cost of the step that applied u and led to x."""
    pos, vel = x.drone[0:3], x.drone[6:9]
    w = cfg.w_progress
    if cfg.progress_ramp != 0.0:
        w = w * (1.0 + cfg.progress_ramp * (2.0 * x.t / cfg.horizon - 1.0))
    cost = w * distance_to_go(pos, x.gate, params.track, cfg)
    cost += safety_cost(pos, vel, params.track, params.limits, cfg)
    cost += cfg.w_tilt * (u[0] ** 2 + u[1] ** 2) # TODO: compare to the other cost, keep both?
    cost *= cfg.plan_step
    # An input change over plan_step periods counts like plan_step equal changes of one period
    cost += jnp.sum(jnp.asarray(cfg.w_smooth) * x.du**2) / cfg.plan_step
    return cost + cfg.crash_cost * x.new_crash


def terminal_cost(x: RolloutState, params: RacingParams, cfg: RacingConfig) -> jax.Array:
    """Progress cost of terminal_steps more steps at constant velocity (a cheap value function).

    With d the remaining distance at the final position and rate = grad(d) . v its rate of change,
    the continued running cost is sum_{j=1..m} w_progress (d + rate j dt), linearized at the final
    position. Unlike a learned value function (TD-MPC, value-guided MPPI) it needs no training.
    """
    pos, vel = x.drone[0:3], x.drone[6:9]
    d, grad = jax.value_and_grad(distance_to_go)(pos, x.gate, params.track, cfg)
    rate = jnp.nan_to_num(jnp.dot(grad, vel))  # < 0 when approaching the target
    m = cfg.terminal_steps  # In control periods
    dt = cfg.dt / cfg.plan_step
    return cfg.w_progress * (m * d + rate * dt * m * (m + 1) / 2)
