"""Generic Model Predictive Path Integral (MPPI) engine in JAX.

This module knows nothing about drones. It implements the MPPI algorithm (lecture L3, slides
29-32; Williams et al., "Information Theoretic MPC", 2017). The problem is injected as plain
functions:

    dynamics(x, u, params)         -> x_next      One prediction step of the model.
    running_cost(x_next, u, params) -> scalar     Cost of the step that applied u and led to x_next.
    terminal_cost(x_N, params)      -> scalar     Optional cost of the final state.

``x`` may be any pytree (an array, a tuple, a dict, ...). That allows carrying extra rollout
information through the horizon, e.g. the index of the next gate or a "crashed" flag. ``params`` is
any pytree that the functions need and that may change between calls. It is a traced argument of
the jitted step, so changing its *values* never triggers a recompile.

One MPPI pass:

    1. Sample K noise sequences eps_k (horizon N x action dim) and perturb the nominal plan:
           U_k = clip(U + eps_k, u_min, u_max)
    2. Roll out all K sequences in parallel (vmap over samples, lax.scan over the horizon) and sum
       up their costs J_k.
    3. Weight the samples:  w_k = exp(-(J_k - min J) / lambda) / sum_j exp(-(J_j - min J) / lambda)
    4. Update the plan with the weighted average:  U <- sum_k w_k U_k

``MPPI.step`` runs one or more passes on the same start state, applies U[0] and shifts the plan as
the warm start for the next control step. Three options go beyond the textbook algorithm:

* Several passes (``n_passes``). One pass moves the plan by a weighted average of the samples, so
  it cannot move farther than the samples reach. When the problem changes abruptly, more passes
  let the plan catch up within one control step instead of over several.
* Wide samples (``explore``). A share of the samples (``wide_fraction``) gets ``wide_scale`` times
  the noise. They rarely win while the plan is good, but they find a way out when all regular
  samples fail.
* Plan steps longer than the control step (``shift``). If one plan input covers m control steps,
  one control step consumes 1/m of an input. The warm start is then the old plan, linearly
  interpolated at the new input times (``shift = 1/m``).

Usage:
    engine = MPPI(MPPIConfig(...), dynamics, running_cost)
    state = engine.init(u_nominal, seed=0)              # u_nominal: (nu,) or (N, nu)
    state, u0, info = engine.step(state, x0, params)    # once per control step
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

PyTree = Any
DynamicsFn = Callable[[PyTree, jax.Array, PyTree], PyTree]
RunningCostFn = Callable[[PyTree, jax.Array, PyTree], jax.Array]
TerminalCostFn = Callable[[PyTree, PyTree], jax.Array]


class MPPIConfig(NamedTuple):
    """Hyperparameters of the MPPI algorithm. Problem-specific settings belong into ``params``."""

    n_samples: int = 1024  # K: number of sampled input sequences per pass
    horizon: int = 30  # N: number of inputs of the plan, one per prediction step
    temperature: float = 1.0  # lambda: small -> greedy (best sample wins), large -> plain average
    noise_std: tuple[float, ...] = (1.0,)  # Std of the input noise, one entry per action dimension
    noise_corr: float = 0.0  # AR(1) correlation of the noise between plan inputs (0 = white)
    u_min: tuple[float, ...] = (-1.0,)  # Lower input bounds, one entry per action dimension
    u_max: tuple[float, ...] = (1.0,)  # Upper input bounds, one entry per action dimension
    shift: float = 1.0  # Plan inputs consumed per control step (control step / prediction step)
    wide_fraction: float = 0.2  # Share of the samples that explore with wide_scale times the noise
    wide_scale: float = 3.0
    keep_nominal: bool = True  # Sample 0 is the unperturbed plan (avoids losing a good plan)


class MPPIState(NamedTuple):
    """Everything MPPI carries from one control step to the next."""

    plan: jax.Array  # Nominal input sequence U, shape (N, action_dim)
    key: jax.Array  # JAX PRNG key


class MPPIInfo(NamedTuple):
    """Diagnostics of the last MPPI pass. Convert with float()/np.asarray() only when needed."""

    plan: jax.Array  # Updated input sequence before the shift, shape (N, action_dim)
    trajectory: PyTree  # States x_1..x_N of the updated plan (each leaf has a leading N axis)
    costs: jax.Array  # Total cost of every sample, shape (K,)
    weights: jax.Array  # Normalized sample weights, shape (K,)
    effective_samples: jax.Array  # 1 / sum(w^2): ~1 = one sample dominates, ~K = uniform weights


class MPPI:
    """Generic MPPI optimizer. All heavy lifting happens inside one jit-compiled function."""

    def __init__(
        self,
        cfg: MPPIConfig,
        dynamics: DynamicsFn,
        running_cost: RunningCostFn,
        terminal_cost: TerminalCostFn | None = None,
    ):
        """Store the problem definition and compile-wrap the MPPI step.

        Args:
            cfg: Algorithm hyperparameters. Fixed for the lifetime of the engine.
            dynamics: Discrete-time model ``x_next = dynamics(x, u, params)``.
            running_cost: Stage cost ``running_cost(x_next, u, params)``.
            terminal_cost: Optional final-state cost ``terminal_cost(x_N, params)``.
        """
        self.cfg = cfg
        self.dynamics = dynamics
        self.running_cost = running_cost
        self.terminal_cost = terminal_cost

        self.noise_std = jnp.asarray(cfg.noise_std, dtype=jnp.float32)
        self.u_min = jnp.asarray(cfg.u_min, dtype=jnp.float32)
        self.u_max = jnp.asarray(cfg.u_max, dtype=jnp.float32)
        self.action_dim = self.noise_std.shape[0]
        if not (self.u_min.shape == self.u_max.shape == (self.action_dim,)):
            raise ValueError("noise_std, u_min and u_max need one entry per action dimension.")
        if not 0.0 < cfg.shift <= 1.0:
            raise ValueError("shift is the share of a plan input per control step, in (0, 1].")

        self._step = jax.jit(self._step_impl)
        self.rollout = jax.jit(self._rollout)

    # region Public API

    def init(self, u_nominal: jax.Array, seed: int = 0) -> MPPIState:
        """Create the initial state from a nominal input (e.g. hover) or a full input sequence."""
        u_nominal = jnp.asarray(u_nominal, dtype=jnp.float32)
        if u_nominal.ndim == 1:
            u_nominal = jnp.tile(u_nominal, (self.cfg.horizon, 1))
        if u_nominal.shape != (self.cfg.horizon, self.action_dim):
            raise ValueError(f"Expected plan shape {(self.cfg.horizon, self.action_dim)}.")
        return MPPIState(plan=u_nominal, key=jax.random.PRNGKey(seed))

    def step(
        self, state: MPPIState, x0: PyTree, params: PyTree, n_passes: int = 1, explore: bool = False
    ) -> tuple[MPPIState, jax.Array, MPPIInfo]:
        """Optimize the plan from ``x0`` and return the new state, the input to apply, and info.

        Args:
            state: Plan and random key from the previous control step.
            x0: Start state of the rollouts.
            params: Parameters of the dynamics and cost functions.
            n_passes: Number of MPPI passes on this start state (>= 1).
            explore: Whether a share of the samples uses wide noise in these passes.
        """
        return self._step(state, x0, params, jnp.int32(n_passes), jnp.bool_(explore))

    # region Algorithm

    def _step_impl(
        self, state: MPPIState, x0: PyTree, params: PyTree, n_passes: jax.Array, explore: jax.Array
    ) -> tuple[MPPIState, jax.Array, MPPIInfo]:
        """The jitted control step: ``n_passes`` MPPI passes, then the warm start for the next."""

        def one_pass(plan: jax.Array, key: jax.Array) -> tuple[jax.Array, ...]:
            key, noise_key = jax.random.split(key)
            # 1. Perturb the nominal plan
            samples = plan[None] + self._sample_noise(noise_key, explore)
            samples = jnp.clip(samples, self.u_min, self.u_max)  # (K, N, action_dim)
            # 2. Roll out all samples in parallel
            costs, _ = jax.vmap(self._rollout, in_axes=(0, None, None))(samples, x0, params)
            # 3. Exponential weighting. Subtracting the minimum keeps exp() from underflowing
            weights = jax.nn.softmax(-(costs - costs.min()) / self.cfg.temperature)
            # 4. Weighted average of the samples
            return jnp.einsum("k,knu->nu", weights, samples), key, costs, weights

        result = one_pass(state.plan, state.key)
        plan, key, costs, weights = jax.lax.fori_loop(
            1, n_passes, lambda _, carry: one_pass(carry[0], carry[1]), result
        )

        _, trajectory = self._rollout(plan, x0, params)
        info = MPPIInfo(
            plan=plan,
            trajectory=trajectory,
            costs=costs,
            weights=weights,
            effective_samples=1.0 / jnp.sum(weights**2),
        )
        return MPPIState(plan=self._shift(plan), key=key), plan[0], info

    def _rollout(self, U: jax.Array, x0: PyTree, params: PyTree) -> tuple[jax.Array, PyTree]:
        """Simulate one input sequence U (N, action_dim). Returns its total cost and the states."""

        def step(x: PyTree, u: jax.Array) -> tuple[PyTree, tuple[jax.Array, PyTree]]:
            x_next = self.dynamics(x, u, params)
            return x_next, (self.running_cost(x_next, u, params), x_next)

        x_final, (stage_costs, trajectory) = jax.lax.scan(step, x0, U)
        total = jnp.sum(stage_costs)
        if self.terminal_cost is not None:
            total = total + self.terminal_cost(x_final, params)
        return total, trajectory

    def _sample_noise(self, key: jax.Array, explore: jax.Array) -> jax.Array:
        """Gaussian input noise of shape (K, N, action_dim), correlated along the horizon.

        With noise_corr = beta, each sequence follows the AR(1) process
            eps_0 = w_0,   eps_t = beta * eps_{t-1} + sqrt(1 - beta^2) * w_t,   w_t ~ N(0, sigma^2)
        which keeps the marginal std at sigma but produces smooth input sequences. If ``explore``
        is set, the last ``wide_fraction`` of the samples is scaled by ``wide_scale``.
        """
        K, N, beta = self.cfg.n_samples, self.cfg.horizon, self.cfg.noise_corr
        white = jax.random.normal(key, (N, K, self.action_dim)) * self.noise_std

        def ar1(eps_prev: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
            eps = beta * eps_prev + jnp.sqrt(1.0 - beta**2) * w
            return eps, eps

        _, rest = jax.lax.scan(ar1, white[0], white[1:])
        noise = jnp.concatenate([white[:1], rest], axis=0).transpose(1, 0, 2)  # (K, N, action_dim)

        n_wide = int(round(self.cfg.wide_fraction * K))
        is_wide = jnp.arange(K) >= K - n_wide
        noise = noise * jnp.where(explore & is_wide, self.cfg.wide_scale, 1.0)[:, None, None]
        if self.cfg.keep_nominal:
            noise = noise.at[0].set(0.0)
        return noise

    def _shift(self, plan: jax.Array) -> jax.Array:
        """Warm start for the next control step: the plan, moved ``shift`` inputs into the future.

        With shift = 1 this is the usual shift by one input. With shift < 1 the next control step
        starts inside the first plan input, and the new input i covers the last part of the old
        input i and the first part of the old input i + 1. The last input is repeated.
        """
        following = jnp.concatenate([plan[1:], plan[-1:]], axis=0)
        return (1.0 - self.cfg.shift) * plan + self.cfg.shift * following
