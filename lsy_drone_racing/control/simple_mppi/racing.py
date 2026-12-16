"""Settings, drone model and rollout cost of the MPPI racer (JAX, evaluated along every rollout).

Rollout state (``Rollout``): the model state [pos, rpy, vel, rpy_rates, thrust], the last input, the
index of the next gate to pass and whether the rollout has crashed. The cost of a step:

    progress      w(t) * remaining race distance through the funnel of the next gate (see funnel)
    safety        soft clearance to poles, gate stands and gate frames; altitude; speed limit
    inputs        tilt and input changes
    crash         once, at the first collision

The track arrays (``Params.track``) come from ``track.py``, recomputed in every control step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from crazyflow.dynamics import Dynamics, load_params

if TYPE_CHECKING:
    import numpy as np

# Collision geometry (lsy_drone_racing/envs/assets), gates in their own frame (passed along x)
GATE_INNER = 0.2  # Half width of the opening [m]
GATE_OUTER = 0.36  # Half width of the frame [m]
GATE_HALF_THICKNESS = 0.01
STAND_HALF_WIDTH = 0.05  # Stand below each gate [m]
POLE_RADIUS = 0.015  # Obstacles are thin vertical poles [m]


class Config(NamedTuple):
    """All settings, tuned for level 3."""

    # Model: "sim_fit" (refit on fast simulated flights) or "crazyflow" (as identified by crazyflow)
    model: str = "sim_fit"
    # MPPI
    n_samples: int = 1024
    horizon: int = 45  # 0.9 s at 50 Hz
    temperature: float = 2.8
    noise_std: tuple[float, float, float] = (0.2, 0.2, 0.08)  # roll, pitch [rad], thrust [N]
    noise_corr: float = 0.97  # Smooth samples: main protection against the attitude lag
    max_tilt: float = 1.0  # Roll/pitch command limit [rad]
    # Progress: remaining distance via a funnel from an entry point in front of each gate
    w_progress: float = 1.4  # Ramped along the horizon: 0 at the first step, 2x at the last
    # (1.4: fastest on level 3; 1.15 is safer on pole_in_funnel)
    entry_dist: float = 0.6  # [m]
    funnel_radius_entry: float = 0.15  # [m]
    funnel_radius_gate: float = 0.08  # [m]
    funnel_side_cost: float = 5.0  # Soft funnel wall [m per m outside]
    # Safety
    drone_radius: float = 0.09  # For collisions and clearances [m]
    crash_cost: float = 1000.0
    pole_clearance: float = 0.25  # Poles and stands, plus their position uncertainty (track.py) [m]
    w_pole: float = 100.0
    gate_clearance: float = 0.15  # To the gate frames [m]
    w_gate: float = 1500.0
    z_min: float = 0.15  # [m]
    w_ground: float = 100.0
    w_speed: float = 10.0  # On speed above the limit (track.py)
    # Inputs
    w_tilt: float = 0.1
    w_smooth: tuple[float, float, float] = (5.0, 5.0, 20.0)  # On input changes per step
    # Perception (track.py): speed limits in front of objects whose pose is not known yet
    v_max: float = 4.0  # Where the track is known [m/s]
    a_lat: float = 6.0  # Correction (and braking) acceleration after a reveal [m/s^2]
    t_react: float = 0.1  # [s]
    gate_slack: float = 0.08  # Offset across an opening that needs no correction [m]
    # Disturbance observer
    bias_gain: float = 0.1
    # Set by the controller
    dt: float = 0.02


class Rollout(NamedTuple):
    """State carried through a rollout."""

    drone: jax.Array  # [pos(3), rpy(3), vel(3), rpy_rates(3), thrust(1)]
    u: jax.Array  # Last input [roll, pitch, thrust]
    gate: jax.Array  # Index of the next gate in the race (= gates passed)
    crashed: jax.Array


class Params(NamedTuple):
    """Inputs of the rollouts that change from one control step to the next."""

    model: dict  # load_model
    track: dict  # track.build
    acc_bias: jax.Array  # Disturbance estimate [m/s^2]
    yaw: jax.Array  # Yaw command, held constant [rad]


# region Model


# Coefficients refit on 16 fast flights in the sim (level 3 and pole_in_funnel; 0.8 s prediction
# error with the observer 37.5 -> 24.1 cm on 16 other flights): roll/pitch settle at 0.97x
# the command and are better damped, thrust is 7 % weaker with a faster lag. For the sim only:
# crazyflow's coefficients may describe the real drone better.
SIM_FIT = dict(
    rpy_coef=(-149.70, -149.70),
    rpy_rates_coef=(-22.74, -22.74),
    cmd_rpy_coef=(145.21, 145.21),
    cmd_f_coef=0.8914,
    thrust_dyn_coef=15.34,
    drag=(-0.01721, -0.01721, -0.03226),
)


def load_model(drone: str, which: str) -> dict:
    """Crazyflow's ``so_rpy_rotor_drag`` model (attitude 2nd order, thrust lag, drag).

    which: "sim_fit" (coefficients refit on simulated flights) or "crazyflow" (as identified).
    """
    p = load_params(Dynamics("so_rpy_rotor_drag"), drone)
    keys = ("mass", "gravity_vec", "acc_coef", "cmd_f_coef", "rpy_coef", "rpy_rates_coef")
    keys += ("cmd_rpy_coef", "thrust_dyn_coef", "drag_matrix")
    m = {k: jnp.asarray(p[k], dtype=jnp.float32) for k in keys}
    if which == "sim_fit":
        for k in ("rpy_coef", "rpy_rates_coef", "cmd_rpy_coef"):
            m[k] = m[k].at[:2].set(jnp.asarray(SIM_FIT[k]))
        m["cmd_f_coef"] = jnp.float32(SIM_FIT["cmd_f_coef"])
        m["thrust_dyn_coef"] = jnp.float32(SIM_FIT["thrust_dyn_coef"])
        m["drag_matrix"] = jnp.diag(jnp.asarray(SIM_FIT["drag"], dtype=jnp.float32))
    # The fit settles at 0.88x the yaw command, the sim at the command: matters for a held yaw
    m["cmd_rpy_coef"] = m["cmd_rpy_coef"].at[2].set(-m["rpy_coef"][2])
    m["thrust_min"] = jnp.float32(4 * p["thrust_min"])  # Collective [N]
    m["thrust_max"] = jnp.float32(4 * p["thrust_max"])
    return m


def hover_thrust(m: dict) -> float:
    """Collective thrust command for hover."""
    return float((m["mass"] * -m["gravity_vec"][2] - m["acc_coef"]) / m["cmd_f_coef"])


def model_step(x: jax.Array, u: jax.Array, m: dict, acc_bias: jax.Array, dt: float) -> jax.Array:
    """One semi-implicit Euler step; u = [roll, pitch, yaw, thrust] (the env's attitude action)."""
    pos, rpy, vel, rpy_rates, thrust = x[0:3], x[3:6], x[6:9], x[9:12], x[12]
    rpy_rates = rpy_rates + dt * (
        m["rpy_coef"] * rpy + m["rpy_rates_coef"] * rpy_rates + m["cmd_rpy_coef"] * u[:3]
    )
    rpy = rpy + dt * rpy_rates
    # Thrust lag, exact for a constant command; the force uses the mean thrust of the step
    k = m["thrust_dyn_coef"]
    decay = jnp.exp(-k * dt)
    thrust_next = u[3] + (thrust - u[3]) * decay
    thrust_mean = u[3] + (thrust - u[3]) * (1.0 - decay) / (k * dt)
    rot = rotation(rpy)
    force = (m["acc_coef"] + m["cmd_f_coef"] * thrust_mean) * rot[:, 2]
    force = force + rot @ (m["drag_matrix"] @ (rot.T @ vel))  # Linear drag in the body frame
    vel = vel + dt * (force / m["mass"] + m["gravity_vec"] + acc_bias)
    pos = pos + dt * vel
    return jnp.concatenate([pos, rpy, vel, rpy_rates, thrust_next[None]])


def rotation(rpy: jax.Array) -> jax.Array:
    """Body-to-world rotation, = scipy's R.from_euler("xyz", rpy).as_matrix()."""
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


# region Cost


def funnel(pos: jax.Array, k: jax.Array, track: dict, cfg: Config) -> jax.Array:
    """Remaining race distance with pass k as the next target.

    Distance to the gate via the entry point in front of it, plus the race distance after the gate.
    Between the entry plane and the gate, the drone may also go straight to the gate (aim point),
    paying funnel_side_cost per metre outside a funnel that narrows towards the gate: no shortcut
    from the side, but continuous.
    """
    n = track["aim"].shape[0]
    kc = jnp.minimum(k, n - 1)
    aim, axis = track["aim"][kc], track["axis"][kc]
    along = jnp.dot(pos - aim, axis)  # < 0 in front of the gate
    lateral = jnp.linalg.norm(pos - aim - along * axis)
    frac = jnp.clip(-along / cfg.entry_dist, 0.0, 1.0)
    radius = cfg.funnel_radius_gate + (cfg.funnel_radius_entry - cfg.funnel_radius_gate) * frac
    direct = jnp.linalg.norm(pos - aim) + cfg.funnel_side_cost * jnp.maximum(lateral - radius, 0.0)
    via_entry = jnp.linalg.norm(pos - aim + cfg.entry_dist * axis) + cfg.entry_dist
    in_zone = (along > -cfg.entry_dist) & (along <= 0.0)
    to_gate = jnp.where(in_zone, jnp.minimum(direct, via_entry), via_entry)
    return jnp.where(k >= n, 0.0, to_gate + track["remaining"][kc])


def gate_passed(p0: jax.Array, p1: jax.Array, k: jax.Array, track: dict) -> jax.Array:
    """Whether the segment p0 -> p1 crosses the opening of pass k in the passing direction."""
    n = track["aim"].shape[0]
    kc = jnp.minimum(k, n - 1)
    frame, center = track["pass_frame"][kc], track["pass_pos"][kc]  # Columns: normal, side, up
    l0, l1 = frame.T @ (p0 - center), frame.T @ (p1 - center)
    crossed = (l0[0] < 0.0) & (l1[0] >= 0.0)
    alpha = -l0[0] / jnp.where(crossed, l1[0] - l0[0], 1.0)
    yz = l0[1:] + alpha * (l1[1:] - l0[1:])
    return crossed & jnp.all(jnp.abs(yz) < GATE_INNER) & (k < n)


def gates_local(pos: jax.Array, track: dict) -> jax.Array:
    """Position in the frame of every gate, (n_gates, 3)."""
    return jnp.einsum("gji,gj->gi", track["gates_rot"], pos - track["gates_pos"])


def collision(pos: jax.Array, track: dict, cfg: Config) -> jax.Array:
    """Hit a gate frame, gate stand or pole, or left the safety limits."""
    r = cfg.drone_radius
    local = gates_local(pos, track)
    ax, ay, z = jnp.abs(local[:, 0]), jnp.abs(local[:, 1]), local[:, 2]
    square = jnp.maximum(ay, jnp.abs(z))
    frame = (ax < GATE_HALF_THICKNESS + r) & (square > GATE_INNER - r) & (square < GATE_OUTER + r)
    stand = (ax < STAND_HALF_WIDTH + r) & (ay < STAND_HALF_WIDTH + r) & (z < -GATE_OUTER)
    poles = track["poles_pos"]
    pole = (jnp.linalg.norm(pos[:2] - poles[:, :2], axis=-1) < POLE_RADIUS + r) & (
        pos[2] < poles[:, 2] + r
    )
    out = jnp.any(pos < track["pos_low"]) | jnp.any(pos > track["pos_high"])
    return jnp.any(frame | stand) | jnp.any(pole) | out


def speed_limit(pos: jax.Array, local: jax.Array, track: dict, cfg: Config) -> jax.Array:
    """v_max, lowered to a braking envelope towards objects whose pose is not known yet.

    Object i with cap v_i (track.py) allows sqrt(v_i^2 + 2 a_lat max(d_i - sensor_range, 0)) at
    xy distance d_i. Gates use their "across" cap in a 45 deg cone in front of / behind the opening.
    """
    d_gate = jnp.linalg.norm(pos[:2] - track["gates_pos"][:, :2], axis=-1)
    d_pole = jnp.linalg.norm(pos[:2] - track["poles_pos"][:, :2], axis=-1)
    in_cone = jnp.abs(local[:, 1]) < GATE_INNER + jnp.abs(local[:, 0])
    gate_cap = jnp.where(in_cone, track["gate_cap_across"], track["gate_cap"])
    v_cap = jnp.concatenate([gate_cap, track["pole_cap"]])
    excess = jnp.maximum(jnp.concatenate([d_gate, d_pole]) - track["sensor_range"], 0.0)
    return jnp.minimum(cfg.v_max, jnp.sqrt(v_cap**2 + 2.0 * cfg.a_lat * excess).min())


def safety_cost(pos: jax.Array, vel: jax.Array, track: dict, cfg: Config) -> jax.Array:
    """Soft (quadratic) clearances to poles, stands, gate frames and the ground; speed limit."""
    poles = track["poles_pos"]
    d_pole = jnp.linalg.norm(pos[:2] - poles[:, :2], axis=-1)
    below_top = pos[2] < poles[:, 2] + track["pole_clearance"]
    pole = jnp.sum(jnp.maximum(track["pole_clearance"] - d_pole, 0.0) ** 2 * below_top)
    # Stands: distance like a pole's (center of a pole on the stand's surface)
    local = gates_local(pos, track)
    out_xy = jnp.maximum(jnp.abs(local[:, :2]) - STAND_HALF_WIDTH, 0.0)
    d_stand = jnp.linalg.norm(out_xy, axis=-1) + POLE_RADIUS
    below_frame = local[:, 2] < -GATE_OUTER
    pole += jnp.sum(jnp.maximum(track["stand_clearance"] - d_stand, 0.0) ** 2 * below_frame)
    # Square gate frames: distance in the gate plane, combined with the offset along the normal
    square = jnp.maximum(jnp.abs(local[:, 1]), jnp.abs(local[:, 2]))
    in_plane = jnp.maximum(jnp.maximum(GATE_INNER - square, square - GATE_OUTER), 0.0)
    d_frame = jnp.sqrt(local[:, 0] ** 2 + in_plane**2)
    frame = jnp.sum(jnp.maximum(cfg.gate_clearance - d_frame, 0.0) ** 2)
    ground = jnp.maximum(cfg.z_min - pos[2], 0.0) ** 2
    too_fast = jnp.maximum(jnp.linalg.norm(vel) - speed_limit(pos, local, track, cfg), 0.0) ** 2
    return cfg.w_pole * pole + cfg.w_gate * frame + cfg.w_ground * ground + cfg.w_speed * too_fast


def rollout_step(
    x: Rollout, u: jax.Array, t: jax.Array, params: Params, cfg: Config
) -> tuple[Rollout, jax.Array]:
    """One rollout step with input u = [roll, pitch, thrust] at horizon index t: state, cost."""
    cmd = jnp.array([u[0], u[1], params.yaw, u[2]])
    drone = model_step(x.drone, cmd, params.model, params.acc_bias, cfg.dt)
    pos, track = drone[:3], params.track
    gate = x.gate + (gate_passed(x.drone[:3], pos, x.gate, track) & ~x.crashed)
    hit = collision(pos, track, cfg)
    w_progress = 2.0 * cfg.w_progress * (t + 1) / cfg.horizon
    cost = w_progress * funnel(pos, gate, track, cfg)
    cost += safety_cost(pos, drone[6:9], track, cfg)
    cost += cfg.w_tilt * (u[0] ** 2 + u[1] ** 2)
    cost += jnp.sum(jnp.asarray(cfg.w_smooth) * (u - x.u) ** 2)
    cost += cfg.crash_cost * (hit & ~x.crashed)
    return Rollout(drone, u, gate, x.crashed | hit), cost


def initial_state(drone: np.ndarray, u: np.ndarray, gates_passed: int) -> Rollout:
    """Rollout start state."""
    return Rollout(
        drone=jnp.asarray(drone, dtype=jnp.float32),
        u=jnp.asarray(u, dtype=jnp.float32),
        gate=jnp.int32(gates_passed),
        crashed=jnp.array(False),
    )
