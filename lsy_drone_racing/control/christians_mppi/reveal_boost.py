"""Re-plan harder when the track changes under the drone.

The environment reveals the true pose of a gate or obstacle only when the drone is within sensor
range, 0.7 m on level 3. At 4 m/s that is 175 ms before the gate. In that moment the plan from the
previous control step may lead into the gate frame, and how far the drone can still shift sideways
shrinks with every control step (drone model at 4 m/s: 7 cm right away, 5 cm one step later, 3.5 cm
two steps later).

One MPPI pass often cannot find the way out. Its new plan is an average of the samples, and right
after a reveal it happens that no sample at all clears the gate. All samples then pay the same
crash cost, it cancels in the weights, and only the soft safety margin moves the plan a little.

``RevealBoost`` watches the reported poses. When one changes, it asks the MPPI engine for several
passes per control step and for a share of wide-noise samples, for a few control steps. In an
isolated test of 300 random reveals at 4 m/s (engine and racing cost of this package, model as
plant), this reduced the crashes at the revealed gate from 35 to 8.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class RevealBoost:
    """Detects pose changes of gates and obstacles and schedules the extra MPPI effort."""

    def __init__(
        self,
        steps: int = 3,
        passes: int = 3,
        explore: bool = True,
        pos_tol: float = 0.01,
        rot_tol: float = 0.02,
    ):
        """Configure the boost.

        Args:
            steps: Number of control steps the boost lasts after a pose change.
            passes: MPPI passes per control step during the boost.
            explore: Whether the engine uses wide-noise samples during the boost.
            pos_tol: Position change that counts as a new pose [m].
            rot_tol: Rotation that counts as a new pose [rad].
        """
        self._steps, self._passes, self._explore = steps, passes, explore
        self._pos_tol, self._rot_tol = pos_tol, rot_tol
        self.reset()

    def reset(self):
        """Forget the track of the previous flight."""
        self._poses = None
        self._steps_left = 0

    def update(self, obs: dict[str, NDArray[np.floating]]) -> tuple[int, bool]:
        """Process a new observation.

        Returns:
            The number of MPPI passes for this control step and whether to use wide-noise samples.
        """
        poses = (
            np.array(obs["gates_pos"], dtype=np.float64),
            np.array(obs["gates_quat"], dtype=np.float64),
            np.array(obs["obstacles_pos"], dtype=np.float64),
        )
        if self._poses is not None and self._changed(self._poses, poses):
            self._steps_left = self._steps
        self._poses = poses
        if self._steps_left == 0:
            return 1, False
        self._steps_left -= 1
        return self._passes, self._explore

    def _changed(self, old: tuple[NDArray, ...], new: tuple[NDArray, ...]) -> bool:
        """Whether any gate or obstacle is reported at a different pose than before."""
        gate_moved = np.linalg.norm(new[0] - old[0], axis=-1) > self._pos_tol
        # Angle between two unit quaternions: 2 acos(|q1 . q2|)
        dot = np.clip(np.abs(np.sum(new[1] * old[1], axis=-1)), 0.0, 1.0)
        gate_turned = 2.0 * np.arccos(dot) > self._rot_tol
        obstacle_moved = np.linalg.norm(new[2] - old[2], axis=-1) > self._pos_tol
        return bool(gate_moved.any() or gate_turned.any() or obstacle_moved.any())
