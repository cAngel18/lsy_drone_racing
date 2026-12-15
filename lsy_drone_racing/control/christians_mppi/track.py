"""Race track as the MPPI rollouts see it: geometry, progress measure and collision checks.

``build_track`` turns an observation into a ``Track``. It is rebuilt in every control step because
the environment only reports the true pose of a gate or obstacle once the drone has been within
sensor range of it. Before that it reports the nominal pose. ``Track`` also carries that knowledge
(``pass_unseen``), which the racing cost uses to limit the speed in front of unconfirmed gates.

Gates appear in two roles: every gate is an obstacle, and the gates in race order are the targets
("passes", one entry per gate of the gate sequence, a gate that is passed twice is two passes).
Gates are passed along their local x-axis, the frame lies in the local y-z plane.

The functions run for every sample and step of the rollouts, so they are written to do little
work. ``locate`` transforms a position into all gate frames once per step, and progress, gate
passing, collisions and clearances are all derived from that ``Location``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Collision geometry from lsy_drone_racing/envs/assets/{gate,obstacle}.xml
GATE_INNER = 0.2  # Half width of the gate opening [m]
GATE_OUTER = 0.36  # Half width of the outer frame [m]
GATE_HALF_THICKNESS = 0.01  # [m]
STAND_HALF_WIDTH = 0.05  # The stand below each gate [m]
OBSTACLE_RADIUS = 0.015  # Obstacles are thin vertical poles [m]


class Track(NamedTuple):
    """Track layout of one control step. Shapes never change, so jitted code never recompiles."""

    gates_pos: jax.Array  # (n_gates, 3)
    gates_rot: jax.Array  # (n_gates, 3, 3), gate frame to world frame
    pass_gate: jax.Array  # (n_passes, n_gates), row k is 1 at the gate of pass k, else 0
    pass_dir: jax.Array  # (n_passes,), +1 / -1: passing direction along the gate's x-axis
    pass_unseen: jax.Array  # (n_passes,), 1 if the gate still reports its nominal pose, else 0
    remaining: jax.Array  # (n_passes,), path length from the exit of pass k to the finish [m]
    obstacles_pos: jax.Array  # (n_obstacles, 3), top of each pole
    pos_low: jax.Array  # (3,), safety limits of the flight space
    pos_high: jax.Array  # (3,)


class Location(NamedTuple):
    """A position, also expressed in the frame of every gate."""

    pos: jax.Array  # (3,), world frame
    in_gates: jax.Array  # (n_gates, 3), the position in the frame of every gate


class Target(NamedTuple):
    """The next gate to pass, as selection weights over the gates."""

    gate: jax.Array  # (n_gates,), 1 at the target gate, else 0
    direction: jax.Array  # +1 / -1: passing direction along the gate's x-axis
    unseen: jax.Array  # 1 if the gate still reports its nominal pose, else 0
    remaining: jax.Array  # Path length from the exit point of the gate to the finish [m]
    finished: jax.Array  # Whether all gates are passed. The other fields then describe the last


def build_track(
    obs: dict[str, NDArray[np.floating]],
    pos_low: NDArray[np.floating],
    pos_high: NDArray[np.floating],
    entry_dist: float,
    pass_depth: float,
) -> Track:
    """Track layout from the current observation. Computed with numpy, outside of jit.

    Args:
        obs: Observation of the environment.
        pos_low: Lower safety limits of the flight space.
        pos_high: Upper safety limits of the flight space.
        entry_dist: Distance of the entry point in front of each gate [m].
        pass_depth: Distance of the exit point behind each gate [m].
    """
    gates_pos = np.asarray(obs["gates_pos"], dtype=np.float32)
    gates_rot = R.from_quat(obs["gates_quat"]).as_matrix().astype(np.float32)
    seq = np.asarray(obs["gate_sequence"], dtype=np.int32)
    direction = np.asarray(obs["gate_sequence_direction"], dtype=np.float32)

    pass_pos = gates_pos[seq]
    pass_normal = gates_rot[seq][:, :, 0] * direction[:, None]  # Points in the passing direction
    pass_entry = pass_pos - entry_dist * pass_normal
    pass_exit = pass_pos + pass_depth * pass_normal
    # remaining[k]: path length from the exit point of pass k to the finish. The path leads from
    # each exit point through the entry point of the next gate, along its axis, to its exit point.
    segments = np.linalg.norm(pass_entry[1:] - pass_exit[:-1], axis=-1) + entry_dist + pass_depth
    remaining = np.append(np.cumsum(segments[::-1])[::-1], 0.0)

    track = Track(
        gates_pos=gates_pos,
        gates_rot=gates_rot,
        pass_gate=np.eye(len(gates_pos))[seq],
        pass_dir=direction,
        pass_unseen=~np.asarray(obs["gates_visited"], dtype=bool)[seq],
        remaining=remaining,
        obstacles_pos=np.asarray(obs["obstacles_pos"], dtype=np.float32),
        pos_low=pos_low,
        pos_high=pos_high,
    )
    return Track(*(jnp.asarray(v, dtype=jnp.float32) for v in track))


def locate(pos: jax.Array, track: Track) -> Location:
    """Express a position in the frame of every gate."""
    in_gates = jnp.einsum("gji,gj->gi", track.gates_rot, pos - track.gates_pos)  # R^T (p - c)
    return Location(pos=pos, in_gates=in_gates)


def target_gate(k: jax.Array, track: Track) -> Target:
    """The target when ``k`` gates are passed, i.e. pass k of the gate sequence.

    The gate is selected with weights instead of array indexing. Indexing with a different index
    for every sample is slow on the CPU.
    """
    n_passes = track.pass_gate.shape[0]
    select = (jnp.arange(n_passes) == jnp.minimum(k, n_passes - 1)).astype(jnp.float32)
    return Target(
        gate=select @ track.pass_gate,
        direction=select @ track.pass_dir,
        unseen=select @ track.pass_unseen,
        remaining=select @ track.remaining,
        finished=k >= n_passes,
    )


def gate_frame(loc: Location, target: Target) -> tuple[jax.Array, jax.Array]:
    """Position in the frame of the target gate.

    Returns:
        The signed distance to the gate plane along the passing direction (negative in front of the
        gate), and the y-z position in the gate plane.
    """
    local = target.gate @ loc.in_gates
    return local[0] * target.direction, local[1:]


def distance_to_go(
    along: jax.Array,
    yz: jax.Array,
    entered: jax.Array,
    target: Target,
    entry_dist: float,
    pass_depth: float,
    funnel_radius_entry: float,
    funnel_radius_gate: float,
) -> jax.Array:
    """Remaining race distance. Minimizing it is the race objective.

    The path through a gate leads from an entry point in front of it, along the gate axis, to an
    exit point behind it. Inside a funnel in front of the gate, and once the drone has entered the
    gate, we measure the distance to the exit point. Otherwise we measure the distance to the entry
    point plus the length of the axis. This keeps the drone from approaching gates from the side,
    and the cost is (almost) continuous when a gate is passed and the target switches to the next.

    Args:
        along: Signed distance to the plane of the target gate, see ``gate_frame``.
        yz: Position in the plane of the target gate.
        entered: Whether the drone has flown through the opening of the target gate.
        target: The next gate to pass.
        entry_dist: Distance of the entry point in front of the gate [m].
        pass_depth: Distance of the exit point behind the gate [m].
        funnel_radius_entry: Radius of the funnel at the entry point [m].
        funnel_radius_gate: Radius of the funnel at the gate [m].
    """
    lateral_sq = jnp.sum(yz**2)
    frac = jnp.clip(-along / entry_dist, 0.0, 1.0)  # 0 at the gate, 1 at the entry point
    radius = funnel_radius_gate + (funnel_radius_entry - funnel_radius_gate) * frac
    in_funnel = (along > -entry_dist) & (along <= 0.0) & (lateral_sq < radius**2)
    to_exit = jnp.sqrt((along - pass_depth) ** 2 + lateral_sq)
    to_entry = jnp.sqrt((along + entry_dist) ** 2 + lateral_sq)  # The entry point is on the axis
    to_gate = jnp.where(in_funnel | entered, to_exit, to_entry + entry_dist + pass_depth)
    return jnp.where(target.finished, 0.0, to_gate + target.remaining)


def gate_crossed(start: Location, end: Location, target: Target) -> jax.Array:
    """Whether the straight path start -> end crosses the plane of the target gate correctly.

    Correctly means in race direction and through the opening. This is what the environment
    counts as passing the gate.
    """
    x0, yz0 = gate_frame(start, target)
    x1, yz1 = gate_frame(end, target)
    crossed = (x0 < 0.0) & (x1 >= 0.0)
    alpha = -x0 / jnp.where(crossed, x1 - x0, 1.0)  # Interpolate the intersection with the plane
    yz = yz0 + alpha * (yz1 - yz0)
    return crossed & jnp.all(jnp.abs(yz) < GATE_INNER) & ~target.finished


def crosses_gate(pos_start: jax.Array, pos_end: jax.Array, k: jax.Array, track: Track) -> jax.Array:
    """``gate_crossed`` for two positions and the number of gates passed so far."""
    return gate_crossed(locate(pos_start, track), locate(pos_end, track), target_gate(k, track))


def frame_distance(in_gates: jax.Array) -> jax.Array:
    """Distance to the frame of every gate [m].

    Args:
        in_gates: Position in the frame of every gate, shape (..., n_gates, 3).

    Returns:
        The distances, shape (..., n_gates).
    """
    x, y, z = in_gates[..., 0], in_gates[..., 1], in_gates[..., 2]
    square_dist = jnp.maximum(jnp.abs(y), jnp.abs(z))  # Gates are square, so use the inf-norm
    # Distance to the frame within the gate plane, then combined with the distance to its surface
    in_plane = jnp.maximum(jnp.maximum(GATE_INNER - square_dist, square_dist - GATE_OUTER), 0.0)
    off_plane = jnp.maximum(jnp.abs(x) - GATE_HALF_THICKNESS, 0.0)
    return jnp.sqrt(off_plane**2 + in_plane**2)


def pole_distance(pos: jax.Array, track: Track) -> jax.Array:
    """Horizontal distance to the axis of every obstacle pole [m], shape (n_obstacles,)."""
    return jnp.linalg.norm(pos[:2] - track.obstacles_pos[:, :2], axis=-1)


def obstacle_collision(
    loc: Location, pole_dist: jax.Array, track: Track, drone_radius: float
) -> jax.Array:
    """Whether a sphere of ``drone_radius`` at ``loc`` hits anything but a gate frame.

    That is the stand below a gate, an obstacle pole, or the limits of the flight space. A gate
    frame is hit where ``frame_distance`` is smaller than the drone radius.
    """
    r = drone_radius
    x, y, z = loc.in_gates[:, 0], loc.in_gates[:, 1], loc.in_gates[:, 2]
    half_width = STAND_HALF_WIDTH + r
    stand = (jnp.abs(x) < half_width) & (jnp.abs(y) < half_width) & (z < -GATE_OUTER)
    pole = (pole_dist < OBSTACLE_RADIUS + r) & (loc.pos[2] < track.obstacles_pos[:, 2] + r)
    out_of_bounds = jnp.any(loc.pos < track.pos_low) | jnp.any(loc.pos > track.pos_high)
    return jnp.any(stand) | jnp.any(pole) | out_of_bounds
