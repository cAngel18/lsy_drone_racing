"""State estimation around the MPPI: what the observation lacks.

The observation contains the pose and velocity of the drone at the time of the measurement. The
MPPI needs two more things, and ``StateEstimator`` provides them by running the drone model
alongside the real drone:

* The thrust state. The rotors need time to spin up, so the thrust lags behind its command. It is
  not measured and follows the model.
* The acceleration bias. A disturbance observer compares the velocity the model predicted for the
  last control step with the measured one and low-pass filters the difference. It compensates for
  model mismatch such as the randomized mass.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.christians_mppi.drone_model import DroneModel, model_step

if TYPE_CHECKING:
    from numpy.typing import NDArray

GROUND_HEIGHT = 0.05  # Below this height, ground contacts dominate the motion [m]


class StateEstimator:
    """Thrust state and acceleration bias for one drone."""

    def __init__(
        self, model: DroneModel, dt: float, bias_gain: float = 0.1, bias_limit: float = 3.0
    ):
        """Prepare the model for the control step.

        Args:
            model: Drone model.
            dt: Control step [s].
            bias_gain: Low-pass gain of the acceleration bias estimate.
            bias_limit: Bound of the acceleration bias estimate [m/s^2].
        """
        self._model = model
        self._dt = dt
        self._bias_gain, self._bias_limit = bias_gain, bias_limit
        self._discrete = model.discretize(dt)
        self._step = jax.jit(model_step)
        self.reset()

    def reset(self):
        """Forget everything about the previous flight."""
        self.acc_bias = np.zeros(3, dtype=np.float32)  # Estimated unmodelled acceleration [m/s^2]
        self._thrust = self._model.thrust_min  # Rotors idle
        self._state_prev = None  # Drone state at the previous measurement
        self._command = None  # Command of the previous control step

    def update(self, obs: dict[str, NDArray[np.floating]]) -> jax.Array:
        """Process a new measurement and return the drone state [pos, rpy, vel, rpy_rates, thrust].

        Replays the last control step with the model to advance the thrust state, and compares
        the predicted with the measured velocity to update the acceleration bias.
        """
        if self._state_prev is not None and self._command is not None:
            bias = jnp.asarray(self.acc_bias)
            predicted = self._step(self._state_prev, self._command, self._discrete, bias)
            predicted = np.asarray(predicted)
            self._thrust = float(predicted[12])
            if obs["pos"][2] >= GROUND_HEIGHT:
                acc_error = (obs["vel"] - predicted[6:9]) / self._dt
                bias = self.acc_bias + self._bias_gain * acc_error
                bias = np.clip(bias, -self._bias_limit, self._bias_limit)
                self.acc_bias = bias.astype(np.float32)
        self._state_prev = DroneModel.state_from_obs(obs, self._thrust)
        return self._state_prev

    def sent(self, command: NDArray[np.floating]):
        """Record the command of this control step."""
        self._command = jnp.asarray(command, dtype=jnp.float32)
