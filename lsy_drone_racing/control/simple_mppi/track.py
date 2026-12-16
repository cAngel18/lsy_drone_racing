"""What the drone knows about the track, as arrays for the rollout cost (numpy, every control step).

The env reports the nominal pose of a gate or pole until the drone is within ``sensor_range`` (xy)
of it, then the true pose. Until then the pose may be off by up to the level's randomization. From
that, per object:

* Speed cap at the reveal: a correction by delta after the reveal takes t_react + sqrt(2 delta /
  a_lat), and it has to be done within sensor_range, so v_cap = sensor_range / (that time). For
  gates, only the offset across the opening counts when the drone flies through it ("across" cap),
  minus the slack the opening leaves. Known objects: no cap.
* Unseen poles: no cap (unless they block a gate's approach line), a wider berth instead.

Approach lines (funnel axes): a pole close to a gate's approach line would leave the drone hovering
in front of it (the pole and funnel costs fight). Then the funnel is tilted about the vertical and
its aim point shifted in the opening, by the smallest change that clears every pole.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.simple_mppi.racing import POLE_RADIUS, STAND_HALF_WIDTH, Config

if TYPE_CHECKING:
    from numpy.typing import NDArray

NO_CAP = 1e3  # [m/s]
TILTS = np.linspace(-0.8, 0.8, 17)  # Funnel tilts about the vertical [rad]
SHIFTS = (-0.04, 0.0, 0.04)  # Aim point shifts along the opening [m]
SHIFT_COST = 5.0  # Change of an approach line = |tilt| + SHIFT_COST |shift|
MARGIN = 0.03  # Pole clearance on a line that cannot clear the pole: what it keeps - MARGIN [m]


def randomization_box(config: dict, name: str) -> NDArray:
    """Largest offset per axis (x, y, z) of the level config's randomization ``name``."""
    rnd = (config.env.get("randomizations") or {}).get(name)
    if rnd is None:
        return np.zeros(3)
    if rnd.fn == "uniform":
        bound = np.maximum(np.abs(rnd.kwargs.minval), np.abs(rnd.kwargs.maxval))
    elif rnd.fn == "normal":
        bound = 3.0 * np.asarray(rnd.kwargs.get("scale", 1.0))
    else:
        raise ValueError(f"Unknown randomization {rnd.fn!r} for {name}")
    return np.broadcast_to(bound, (3,)).astype(float)


class Track:
    """Builds the track arrays of ``racing.py`` from an observation."""

    def __init__(self, config: dict, cfg: Config):
        """Read the sensor range, safety limits and pose uncertainties from the level config."""
        self.cfg = cfg
        self.sensor_range = float(config.env.sensor_range)
        limits = config.env.track.safety_limits
        self.pos_low, self.pos_high = limits.pos_limit_low, limits.pos_limit_high
        self.gate_box = randomization_box(config, "gate_pos")
        self.pole_delta = float(np.linalg.norm(randomization_box(config, "obstacle_pos")[:2]))

    def build(self, obs: dict[str, NDArray]) -> dict[str, jnp.ndarray]:
        """Track arrays for the rollouts. Same shapes every step, so the MPPI never recompiles."""
        cfg = self.cfg
        gates_pos = np.asarray(obs["gates_pos"], dtype=np.float32)
        gates_rot = R.from_quat(obs["gates_quat"]).as_matrix()
        poles = np.asarray(obs["obstacles_pos"], dtype=np.float32)
        seq, sign = np.asarray(obs["gate_sequence"]), np.asarray(obs["gate_sequence_direction"])

        # Passes (gates in race order), frame columns: passing direction, side, up
        pass_pos, pass_frame = gates_pos[seq], gates_rot[seq]  # (Copies)
        pass_frame[:, :, 0] *= sign[:, None]
        came_from = np.concatenate([obs["pos"][None], pass_pos[:-1]])
        axis, aim = self.approach_lines(pass_pos, pass_frame, came_from, poles)
        entry = aim - cfg.entry_dist * axis
        remaining = np.linalg.norm(entry[1:] - pass_pos[:-1], axis=-1) + cfg.entry_dist
        remaining = np.append(np.cumsum(remaining[::-1])[::-1], 0.0)

        # Poles: distance to the nearest approach line; blocking poles cannot get a wide berth
        line_dist = np.min([segment_dist(poles, e, a) for e, a in zip(entry, aim)], axis=0)
        blocking = line_dist < cfg.pole_clearance
        pole_delta = np.where(obs["obstacles_visited"], 0.0, self.pole_delta)
        stand_delta = np.where(obs["gates_visited"], 0.0, np.linalg.norm(self.gate_box[:2]))
        pole_clear, stand_clear = self.clearances(poles, gates_pos, pole_delta, stand_delta)
        floor = cfg.drone_radius + POLE_RADIUS + MARGIN  # Relaxed: what the line keeps - MARGIN
        relaxed = np.maximum(line_dist - MARGIN, floor)
        pole_clear = np.where(blocking, np.minimum(pole_clear, relaxed), pole_clear)

        # Speed caps at the reveal
        gate_delta = np.where(obs["gates_visited"], 0.0, np.linalg.norm(self.gate_box))
        side, box = gates_rot[:, :, 1], self.gate_box  # Horizontal axis of each opening
        horizontal = np.abs(side[:, 0]) * box[0] + np.abs(side[:, 1]) * box[1]
        vertical = max(box[2] - cfg.gate_slack, 0.0)
        across = np.hypot(np.maximum(horizontal - cfg.gate_slack, 0.0), vertical)
        across = np.where(obs["gates_visited"], 0.0, across)

        track = {
            "gates_pos": gates_pos,
            "gates_rot": gates_rot,
            "pass_pos": pass_pos,
            "pass_frame": pass_frame,
            "aim": aim,
            "axis": axis,
            "remaining": remaining,
            "poles_pos": poles,
            "pole_clearance": pole_clear,
            "stand_clearance": stand_clear,
            "gate_cap": self.reveal_speed(gate_delta),
            "gate_cap_across": self.reveal_speed(across),
            "pole_cap": np.where(blocking, self.reveal_speed(pole_delta), NO_CAP),
            "sensor_range": self.sensor_range,
            "pos_low": self.pos_low,
            "pos_high": self.pos_high,
        }
        return {k: jnp.asarray(v, dtype=jnp.float32) for k, v in track.items()}

    def reveal_speed(self, delta: NDArray) -> NDArray:
        """Highest speed at the reveal from which a correction by delta [m] is still possible."""
        cfg = self.cfg
        v = self.sensor_range / (cfg.t_react + np.sqrt(2.0 * delta / cfg.a_lat))
        return np.where(delta > 0.0, v, NO_CAP)

    def clearances(
        self, poles: NDArray, gates_pos: NDArray, pole_delta: NDArray, stand_delta: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Soft clearance of every pole and gate stand: pole_clearance + its position uncertainty.

        The extra clearance may take at most half of every passable gap next to the object:
        otherwise an unseen pole next to another one can close the only passage, and the drone
        hovers in front of it without ever coming close enough to see it.
        """
        c = self.cfg.pole_clearance
        xy = np.concatenate([poles[:, :2], gates_pos[:, :2]])
        stand = c + STAND_HALF_WIDTH - POLE_RADIUS  # A stand is wider than a pole
        base = np.concatenate([np.full(len(poles), c), np.full(len(gates_pos), stand)])
        extra = np.concatenate([pole_delta, stand_delta])
        room = np.linalg.norm(xy[:, None] - xy[None], axis=-1) - base[:, None] - base[None]
        room = np.where((room > 0.0) & ~np.eye(len(xy), dtype=bool), room, np.inf)
        clearance = c + np.minimum(extra, 0.5 * room.min(axis=1))
        return clearance[: len(poles)], clearance[len(poles) :]

    def approach_lines(
        self, pass_pos: NDArray, pass_frame: NDArray, came_from: NDArray, poles: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Funnel axis and aim point of every pass (see module docstring).

        Straight through the gate center if no pole is within pole_clearance of the line from the
        entry point to the gate. Otherwise the smallest change (tilt, shift) that clears every
        pole (ties: the entry point closest to where the drone comes from), or, if none does, the
        line with the most clearance.
        """
        cfg = self.cfg
        axes, aims = pass_frame[:, :, 0].copy(), pass_pos.copy()
        for k, (center, frame) in enumerate(zip(pass_pos, pass_frame)):
            normal, side = frame[:, 0], frame[:, 1]
            straight = segment_dist(poles, center - cfg.entry_dist * normal, center)
            if straight.min(initial=np.inf) >= cfg.pole_clearance:
                continue
            best = None
            for tilt in TILTS:
                c, s = np.cos(tilt), np.sin(tilt)
                axis = np.array(
                    [c * normal[0] - s * normal[1], s * normal[0] + c * normal[1], normal[2]]
                )
                for shift in SHIFTS:
                    aim = center + shift * side
                    entry = aim - cfg.entry_dist * axis
                    clear = segment_dist(poles, entry, aim).min()
                    change = abs(tilt) + SHIFT_COST * abs(shift)
                    detour = np.linalg.norm((entry - came_from[k])[:2])
                    ok = clear >= cfg.pole_clearance
                    key = (0, change, detour) if ok else (1, -clear, change)
                    if best is None or key < best[0]:
                        best = (key, axis, aim)
            axes[k], aims[k] = best[1], best[2]
        return axes, aims


def segment_dist(points: NDArray, a: NDArray, b: NDArray) -> NDArray:
    """Xy distance of every point (n, 3) to the segment a -> b."""
    p, a, b = points[:, :2], a[:2], b[:2]
    ab = b - a
    t = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=-1)
