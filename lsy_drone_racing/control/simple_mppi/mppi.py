"""Minimal MPPI (Williams et al., "Information Theoretic MPC", 2017) in JAX. Knows no drones.

The problem is one function, ``step(x, u, t, params) -> (x_next, cost)``: one rollout step from
state ``x`` (any pytree) with input ``u`` at horizon index ``t``. ``params`` is any pytree that may
change between calls (a traced argument: new values never trigger a recompile).

Each call of ``MPPI.step``:
    1. Perturb the plan U (N x nu) with K noise sequences, smooth in time (AR(1)), and clip them
       to the bounds. Sample 0 is the plan itself.
    2. Roll out all samples in parallel (vmap over samples, lax.scan over the horizon).
    3. Weight them with softmax(-cost / temperature) and average: the new plan.
    4. Apply its first input, shift it by one step as the warm start of the next call.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp

StepFn = Callable[[Any, jax.Array, jax.Array, Any], tuple[Any, jax.Array]]


class MPPI:
    """MPPI optimizer; ``step`` is jit-compiled."""

    def __init__(
        self,
        step: StepFn,
        n_samples: int,
        horizon: int,
        temperature: float,
        noise_std: tuple[float, ...],
        noise_corr: float,
        u_min: tuple[float, ...],
        u_max: tuple[float, ...],
    ):
        """Store the problem and the hyperparameters (one entry per input in the tuples)."""
        self._step_fn = step
        self.n_samples, self.horizon = n_samples, horizon
        self.temperature, self.noise_corr = temperature, noise_corr
        self.noise_std = jnp.asarray(noise_std, dtype=jnp.float32)
        self.u_min = jnp.asarray(u_min, dtype=jnp.float32)
        self.u_max = jnp.asarray(u_max, dtype=jnp.float32)
        self.step = jax.jit(self._step)

    def init(self, u: jax.Array, seed: int) -> tuple[jax.Array, jax.Array]:
        """Initial state (plan, random key): the input u held over the whole horizon."""
        plan = jnp.tile(jnp.asarray(u, dtype=jnp.float32), (self.horizon, 1))
        return plan, jax.random.PRNGKey(seed)

    def _step(
        self, state: tuple[jax.Array, jax.Array], x0: Any, params: Any
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array, Any, jax.Array]:
        """One MPPI iteration from state (plan, key).

        Returns the next state (shifted plan, key), the input to apply, the predicted states of the
        new plan, and the effective sample size 1 / sum(w^2) (diagnostics).
        """
        plan, key = state
        key, noise_key = jax.random.split(key)
        samples = jnp.clip(plan + self._noise(noise_key), self.u_min, self.u_max)
        costs, _ = jax.vmap(self._rollout, in_axes=(0, None, None))(samples, x0, params)
        weights = jax.nn.softmax(-(costs - costs.min()) / self.temperature)
        plan = jnp.einsum("k,knu->nu", weights, samples)
        _, states = self._rollout(plan, x0, params)
        shifted = jnp.concatenate([plan[1:], plan[-1:]])
        return (shifted, key), plan[0], states, 1.0 / jnp.sum(weights**2)

    def _rollout(self, U: jax.Array, x0: Any, params: Any) -> tuple[jax.Array, Any]:
        """Total cost and states of the input sequence U."""

        def f(x: Any, u_t: tuple) -> tuple[Any, tuple]:
            x, cost = self._step_fn(x, *u_t, params)
            return x, (cost, x)

        _, (costs, states) = jax.lax.scan(f, x0, (U, jnp.arange(self.horizon)))
        return costs.sum(), states

    def _noise(self, key: jax.Array) -> jax.Array:
        """(K, N, nu) Gaussian noise, AR(1) in time, marginal std noise_std; sample 0 is zero."""
        beta = self.noise_corr
        white = jax.random.normal(key, (self.horizon, self.n_samples, len(self.noise_std)))

        def ar1(eps: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
            eps = beta * eps + jnp.sqrt(1.0 - beta**2) * w
            return eps, eps

        _, rest = jax.lax.scan(ar1, white[0], white[1:])
        noise = jnp.concatenate([white[:1], rest]).transpose(1, 0, 2) * self.noise_std
        return noise.at[0].set(0.0)
