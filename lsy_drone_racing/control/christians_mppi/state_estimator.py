"""State estimation around the MPPI: what the observation lacks, and where the drone will be.

The observation contains the pose and velocity of the drone at the time of the measurement. The
MPPI needs three more things, and ``StateEstimator`` provides them by running the drone model
alongside the real drone:

* The thrust state. The rotors need time to spin up, so the thrust lags behind its command. It is
  not measured and follows the model.
* The acceleration bias. A disturbance observer compares the velocity the model predicted for the
  last control step with the measured one and low-pass filters the difference. It compensates for
  model mismatch such as the randomized mass.
* The state at the time the next command takes effect. A command is computed from a measurement,
  but it only acts on the drone ``delay`` seconds later (compute time, radio link). In that time
  the drone flies on with the commands that are already on their way. ``ahead`` predicts where it
  will be, and the MPPI plans from there. Without this, every plan starts from a state that is
  already outdated by the delay: at 4 m/s, 20 ms are 8 cm.

Timeline for ``delay = n * dt + rest``: the command computed at control step k takes effect at
``t_k + delay``. During the control interval ``[t_k, t_k+1)`` the drone therefore first follows
command k-n-1 for ``rest`` seconds and then command k-n.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.christians_mppi.drone_model import DroneModel, model_step

if TYPE_CHECKING:
    from numpy.typing import NDArray

GROUND_HEIGHT = 0.05  # Below this height, ground contacts dominate the motion [m]


class StateEstimator:
    """Thrust state, acceleration bias and delay compensation for one drone."""

    def __init__(
        self,
        model: DroneModel,
        dt: float,
        delay: float = 0.0,
        bias_gain: float = 0.1,
        bias_limit: float = 3.0,
    ):
        """Prepare the model for the control step and the command delay.

        Args:
            model: Drone model.
            dt: Control step [s].
            delay: Time between a measurement and its command taking effect [s].
            bias_gain: Low-pass gain of the acceleration bias estimate.
            bias_limit: Bound of the acceleration bias estimate [m/s^2].
        """
        self._model = model
        self._dt = dt
        self._bias_gain, self._bias_limit = bias_gain, bias_limit
        self.delay = max(float(delay), 0.0)
        # Split the delay into whole control steps and a rest. The rest splits every control
        # interval into a head (older command still in effect) and a tail (newer command)
        self._n_delay = int(np.floor(self.delay / dt + 1e-9))
        rest = self.delay - self._n_delay * dt
        rest = rest if rest > 1e-6 else 0.0
        self._full = model.discretize(dt)
        self._head = model.discretize(rest) if rest > 0.0 else None
        self._tail = model.discretize(dt - rest)
        self._step = jax.jit(model_step)
        self.reset()

    def reset(self):
        """Forget everything about the previous flight."""
        self.acc_bias = np.zeros(3, dtype=np.float32)  # Estimated unmodelled acceleration [m/s^2]
        self._thrust = self._model.thrust_min  # Rotors idle
        self._state_prev = None  # Drone state at the previous measurement
        # Last commands, newest last. Enough to replay one control interval under the delay
        self._commands = deque(maxlen=self._n_delay + 2)

    def update(self, obs: dict[str, NDArray[np.floating]]) -> jax.Array:
        """Process a new measurement and return the drone state [pos, rpy, vel, rpy_rates, thrust].

        Replays the last control interval with the model to advance the thrust state, and compares
        the predicted with the measured velocity to update the acceleration bias.
        """
        if self._state_prev is not None and self._commands:
            n, bias = self._n_delay, jnp.asarray(self.acc_bias)
            x = self._state_prev
            if self._head is not None:
                x = self._step(x, self._commands[-n - 2], self._head, bias)
            predicted = np.asarray(self._step(x, self._commands[-n - 1], self._tail, bias))
            self._thrust = float(predicted[12])
            if obs["pos"][2] >= GROUND_HEIGHT:
                acc_error = (obs["vel"] - predicted[6:9]) / self._dt
                bias = self.acc_bias + self._bias_gain * acc_error
                bias = np.clip(bias, -self._bias_limit, self._bias_limit)
                self.acc_bias = bias.astype(np.float32)
        self._state_prev = DroneModel.state_from_obs(obs, self._thrust)
        return self._state_prev

    def ahead(self, state: jax.Array) -> jax.Array:
        """Predict ``state`` to the time at which the command of this control step takes effect."""
        if self.delay == 0.0 or not self._commands:
            return state
        n, bias = self._n_delay, jnp.asarray(self.acc_bias)
        if self._head is not None:
            state = self._step(state, self._commands[-n - 1], self._head, bias)
        for i in range(n, 0, -1):  # Commands that were sent but have not taken effect yet
            state = self._step(state, self._commands[-i], self._full, bias)
        return state

    def sent(self, command: NDArray[np.floating]):
        """Record the command of this control step."""
        command = jnp.asarray(command, dtype=jnp.float32)
        if not self._commands:  # First command: assume it was also in effect before
            self._commands.extend([command] * self._commands.maxlen)
        self._commands.append(command)
