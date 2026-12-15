"""Drone model of the MPPI rollouts.

The model is one of Crazyflow's identified attitude-command models (``so_rpy``, ``so_rpy_rotor`` or
``so_rpy_rotor_drag``). Crazyflow defines them in continuous time:

* Roll, pitch and yaw follow their commands as a fitted second-order system, one per axis:
  ``angle'' = rpy_coef * angle + rpy_rates_coef * angle' + cmd_rpy_coef * command``.
* The collective thrust follows its command as a first-order lag (rotor spin-up).
* The thrust acts along the body z-axis, a drag force that is linear in the body velocity slows the
  drone down, and gravity pulls it down.

The rollouts need this model in discrete time. ``model_step`` is built so that the step may be much
longer than the attitude dynamics would allow with a plain Euler step:

* The attitude system is linear and the command is constant during a step, so it has an exact
  solution ``[angle, rate]_next = A_d [angle, rate] + B_d command``. ``A_d`` and ``B_d`` depend only
  on the step length and are computed once (``DroneModel.discretize``). The thrust lag is solved
  exactly in the same way.
* The thrust direction changes during the step. We take it at the middle of the step (midpoint
  rule), where the exact attitude solution is available for free. Taking it at the end, as a
  semi-implicit Euler step does, applies every tilt change half a step too early.

Measured against the same model integrated with 1 ms steps (random inputs like those of the MPPI
sampler, level flight at 4 m/s), the position error after 0.8 s is 0.1 cm at a 20 ms step and
0.3 cm at a 40 ms step. A semi-implicit Euler step gives 3.7 cm and 7.8 cm.

State ``x``: [pos(3), rpy(3), vel(3), rpy_rates(3), thrust(1)], where thrust is the collective
thrust command that the rotors currently realize. Input ``u``: [roll, pitch, yaw, thrust], the
attitude action format of the environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.utils.rotation import ang_vel2rpy_rates
from scipy.linalg import expm
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from numpy.typing import NDArray


class ModelStep(NamedTuple):
    """The drone model, prepared for one step length.

    A pytree of arrays: it is a traced argument of the jitted code, so the same compiled function
    serves every step length (prediction step, control step, command delay).
    """

    dt: jax.Array  # Step length [s]
    mass: jax.Array  # [kg]
    gravity: jax.Array  # Gravity vector [m/s^2], shape (3,)
    acc_coef: jax.Array  # Thrust offset [N]
    cmd_f_coef: jax.Array  # Thrust per commanded thrust
    drag: jax.Array  # Drag matrix in the body frame [N/(m/s)], shape (3, 3)
    # Exact attitude solution. Each is (3, axis): the weights of the old angle, the old rate and
    # the command, e.g. angle_next = to_angle[0] * angle + to_angle[1] * rate + to_angle[2] * cmd
    to_angle: jax.Array  # Angle after dt
    to_rate: jax.Array  # Rate after dt
    to_angle_mid: jax.Array  # Angle after dt / 2
    thrust_keep: jax.Array  # Share of the old thrust that is left after dt
    thrust_mean: jax.Array  # Weight of the old thrust in the mean thrust of the step


class DroneModel:
    """Identified parameters of one drone and their discretization for a given step length."""

    def __init__(self, drone: str, dynamics: str = "so_rpy_rotor_drag"):
        """Load the parameters of ``drone`` (e.g. "cf21B_500") for one of Crazyflow's models.

        Effects that a model does not have are switched off (``so_rpy``: instant thrust and no
        drag, ``so_rpy_rotor``: no drag), so ``model_step`` covers all three models.
        """
        p = load_params(Dynamics(dynamics), drone)
        self.mass = float(p["mass"])
        self.gravity = np.asarray(p["gravity_vec"], dtype=np.float64)
        self.acc_coef = float(p["acc_coef"])
        self.cmd_f_coef = float(p["cmd_f_coef"])
        self.drag = np.asarray(p.get("drag_matrix", np.zeros((3, 3))), dtype=np.float64)
        self.thrust_rate = float(p.get("thrust_dyn_coef", np.inf))  # 1 / time constant [1/s]
        self.rpy_coef = np.asarray(p["rpy_coef"], dtype=np.float64)
        self.rpy_rates_coef = np.asarray(p["rpy_rates_coef"], dtype=np.float64)
        self.cmd_rpy_coef = np.asarray(p["cmd_rpy_coef"], dtype=np.float64)
        # Limits of the collective thrust command [N]. The parameters hold them per motor
        self.thrust_min = 4.0 * float(p["thrust_min"])
        self.thrust_max = 4.0 * float(p["thrust_max"])

    @property
    def hover_thrust(self) -> float:
        """Thrust command at which the thrust force equals the weight of the drone."""
        weight = self.mass * -self.gravity[2]
        return (weight - self.acc_coef) / self.cmd_f_coef

    def input_bounds(self, max_tilt: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Lower and upper bounds of the attitude command [roll, pitch, yaw, thrust].

        The thrust bounds are bounds on the command, in the unit the environment expects. No
        conversion is needed. ``hover_thrust`` needs one because it starts from a force.
        """
        u_min = (-max_tilt, -max_tilt, -np.pi, self.thrust_min)
        u_max = (max_tilt, max_tilt, np.pi, self.thrust_max)
        return u_min, u_max

    def discretize(self, dt: float) -> ModelStep:
        """Prepare the model for steps of length ``dt``."""
        if np.isinf(self.thrust_rate):  # No thrust lag: the thrust equals its command
            thrust_keep, thrust_mean = 0.0, 0.0
        else:
            thrust_keep = np.exp(-self.thrust_rate * dt)
            thrust_mean = (1.0 - thrust_keep) / (self.thrust_rate * dt)
        attitude, attitude_mid = self._attitude_map(dt), self._attitude_map(dt / 2.0)
        step = ModelStep(
            dt=dt,
            mass=self.mass,
            gravity=self.gravity,
            acc_coef=self.acc_coef,
            cmd_f_coef=self.cmd_f_coef,
            drag=self.drag,
            to_angle=attitude[:, 0].T,
            to_rate=attitude[:, 1].T,
            to_angle_mid=attitude_mid[:, 0].T,
            thrust_keep=thrust_keep,
            thrust_mean=thrust_mean,
        )
        return ModelStep(*(jnp.asarray(v, dtype=jnp.float32) for v in step))

    def _attitude_map(self, dt: float) -> NDArray[np.floating]:
        """Exact solution of the attitude system over ``dt`` for a constant command.

        Appending the command as a third state with zero derivative turns the system into
        ``z' = M z`` with ``z = [angle, rate, command]``, so ``z(dt) = expm(M dt) z(0)``. The first
        two rows of ``expm(M dt)`` map [angle, rate, command] to the new [angle, rate].

        Returns:
            The maps of the three axes, shape (axis, 2, 3).
        """
        maps = np.zeros((3, 2, 3))
        for axis in range(3):
            system = np.zeros((3, 3))
            system[0, 1] = 1.0
            system[1] = self.rpy_coef[axis], self.rpy_rates_coef[axis], self.cmd_rpy_coef[axis]
            maps[axis] = expm(system * dt)[:2]
        return maps

    @staticmethod
    def state_from_obs(obs: dict[str, NDArray[np.floating]], thrust: float) -> jax.Array:
        """Convert an observation into the model state [pos, rpy, vel, rpy_rates, thrust].

        The thrust that the rotors currently realize is not observed, the caller passes its
        estimate (see ``state_estimator.py``).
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


def model_step(x: jax.Array, u: jax.Array, model: ModelStep, acc_bias: jax.Array) -> jax.Array:
    """Advance the drone by one step of length ``model.dt`` with the constant command ``u``.

    Args:
        x: State [pos(3), rpy(3), vel(3), rpy_rates(3), thrust(1)].
        u: Command [roll, pitch, yaw, thrust].
        model: The model, discretized for the step length.
        acc_bias: Estimated unmodelled acceleration [m/s^2].
    """
    pos, rpy, vel, rpy_rates, thrust = x[0:3], x[3:6], x[6:9], x[9:12], x[12]
    dt = model.dt

    # Attitude: exact solution, at the end of the step (new state) and at its middle (thrust
    # direction)
    cmd = u[:3]
    to_angle, to_rate, to_mid = model.to_angle, model.to_rate, model.to_angle_mid
    rpy_next = to_angle[0] * rpy + to_angle[1] * rpy_rates + to_angle[2] * cmd
    rpy_rates_next = to_rate[0] * rpy + to_rate[1] * rpy_rates + to_rate[2] * cmd
    rpy_mid = to_mid[0] * rpy + to_mid[1] * rpy_rates + to_mid[2] * cmd

    # Thrust: first-order lag towards the command. The force uses the mean thrust of the step
    thrust_next = u[3] + (thrust - u[3]) * model.thrust_keep
    thrust_mean = u[3] + (thrust - u[3]) * model.thrust_mean

    # Translation: constant acceleration over the step. Drag acts in the body frame
    rot = rotation_matrix(rpy_mid)
    force = (model.acc_coef + model.cmd_f_coef * thrust_mean) * rot[:, 2]
    force = force + rot @ (model.drag @ (rot.T @ vel))
    acc = force / model.mass + model.gravity + acc_bias
    pos_next = pos + dt * vel + 0.5 * dt**2 * acc
    vel_next = vel + dt * acc
    return jnp.concatenate([pos_next, rpy_next, vel_next, rpy_rates_next, thrust_next[None]])
