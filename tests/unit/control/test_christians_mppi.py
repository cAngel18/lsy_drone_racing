import crazyflow  # noqa: F401, must be imported before scipy
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.christians_mppi import racing_problem as rp
from lsy_drone_racing.control.christians_mppi import track as tk
from lsy_drone_racing.control.christians_mppi.drone_model import DroneModel, model_step
from lsy_drone_racing.control.christians_mppi.mppi_engine import MPPI, MPPIConfig
from lsy_drone_racing.control.christians_mppi.reveal_boost import RevealBoost
from lsy_drone_racing.control.christians_mppi.state_estimator import StateEstimator

DRONE = "cf21B_500"
POS_LOW, POS_HIGH = np.array([-2.5, -1.5, 0.0]), np.array([2.5, 1.5, 2.0])


def make_obs(gate_pos: tuple = (1.0, 0.0, 1.0), visited: bool = False) -> dict[str, np.ndarray]:
    """One gate that is passed along +x, one pole far away from it."""
    return {
        "pos": np.zeros(3),
        "quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "vel": np.zeros(3),
        "ang_vel": np.zeros(3),
        "n_gates_passed": np.array(0),
        "gate_sequence": np.array([0]),
        "gate_sequence_direction": np.array([1.0]),
        "gates_pos": np.array([gate_pos]),
        "gates_quat": R.identity().as_quat()[None],
        "gates_visited": np.array([visited]),
        "obstacles_pos": np.array([[-2.0, 1.0, 1.5]]),
        "obstacles_visited": np.array([False]),
    }


def flying_state(model: DroneModel, speed: float = 4.0) -> jax.Array:
    x = np.r_[[0.0, 0.0, 1.0], [0.0, 0.2, 0.0], [speed, 0.0, 0.0], np.zeros(3), model.hover_thrust]
    return jnp.asarray(x, dtype=jnp.float32)


@pytest.mark.unit
@pytest.mark.parametrize("dt", [0.02, 0.04])
def test_model_step_matches_fine_integration(dt: float):
    """A 20 or 40 ms step has to be as good as integrating the same model with 1 ms steps."""
    model, rng = DroneModel(DRONE), np.random.default_rng(0)
    u_min, u_max = (np.array(b) for b in model.input_bounds(1.0))
    inputs = np.r_[0.0, 0.2, 0.0, model.hover_thrust] + rng.normal(
        0, [0.2, 0.2, 0.0, 0.08], (20, 4)
    )
    inputs = jnp.asarray(np.clip(inputs, u_min, u_max), dtype=jnp.float32)
    step, bias = jax.jit(model_step), jnp.zeros(3)

    def fly(step_length: float) -> np.ndarray:
        x, m = flying_state(model), model.discretize(step_length)
        for u in inputs:  # Every input is held for 40 ms
            for _ in range(round(0.04 / step_length)):
                x = step(x, u, m, bias)
        return np.asarray(x)

    reference = fly(0.001)
    assert np.linalg.norm(fly(dt)[:3] - reference[:3]) < 0.01


@pytest.mark.unit
def test_hover_is_an_equilibrium():
    model = DroneModel(DRONE)
    x = jnp.asarray(np.r_[[0.0, 0.0, 1.0], np.zeros(9), model.hover_thrust], dtype=jnp.float32)
    u = jnp.asarray([0.0, 0.0, 0.0, model.hover_thrust], dtype=jnp.float32)
    x_next = model_step(x, u, model.discretize(0.04), jnp.zeros(3))
    np.testing.assert_allclose(np.asarray(x_next), np.asarray(x), atol=1e-4)


@pytest.mark.unit
def test_gate_passing_and_collision():
    track = tk.build_track(make_obs(), POS_LOW, POS_HIGH, entry_dist=0.6, pass_depth=0.1)
    target = tk.target_gate(jnp.int32(0), track)

    def loc(x: float, y: float) -> tk.Location:
        return tk.locate(jnp.array([x, y, 1.0]), track)

    assert tk.gate_crossed(loc(0.9, 0.0), loc(1.1, 0.0), target)  # Through the center
    assert not tk.gate_crossed(loc(1.1, 0.0), loc(0.9, 0.0), target)  # Wrong direction
    assert not tk.gate_crossed(loc(0.9, 0.3), loc(1.1, 0.3), target)  # Through the frame
    assert not tk.gate_crossed(loc(0.9, 0.0), loc(1.1, 0.0), tk.target_gate(jnp.int32(1), track))

    def hit(x: float, y: float) -> bool:
        where = loc(x, y)
        pole_dist = tk.pole_distance(where.pos, track)
        frame = bool(jnp.any(tk.frame_distance(where.in_gates) < 0.09))
        return frame or bool(tk.obstacle_collision(where, pole_dist, track, drone_radius=0.09))

    assert not hit(1.0, 0.0)  # Center of the opening
    assert not hit(1.0, 0.10)  # 0.2 m opening minus the drone radius leaves 0.11 m
    assert hit(1.0, 0.12)
    assert hit(1.0, 0.3)  # On the frame
    assert hit(1.08, 0.3) and not hit(1.12, 0.3)  # The frame is 1 cm thick, plus the drone radius
    assert not hit(1.0, 0.5)  # Beside the gate
    assert hit(-2.0, 1.05)  # At the pole
    assert hit(0.0, 1.6)  # Outside of the flight space


@pytest.mark.unit
def test_distance_to_go_decreases_towards_the_gate():
    track = tk.build_track(make_obs(), POS_LOW, POS_HIGH, entry_dist=0.6, pass_depth=0.1)
    target = tk.target_gate(jnp.int32(0), track)

    def to_go(x: float, y: float = 0.0, entered: bool = False) -> float:
        along, yz = tk.gate_frame(tk.locate(jnp.array([x, y, 1.0]), track), target)
        return float(tk.distance_to_go(along, yz, entered, target, 0.6, 0.1, 0.15, 0.08))

    # 0.4 m to the entry point, 0.6 m along the axis to the gate, 0.1 m to the exit point
    np.testing.assert_allclose(to_go(0.0), 1.1, atol=1e-6)
    assert to_go(0.0) > to_go(0.5) > to_go(0.9) > to_go(1.0) > to_go(1.05, entered=True)
    assert to_go(1.05) > to_go(0.0)  # Behind the gate without having flown through it
    assert to_go(0.9, 0.3) > to_go(0.9)  # Beside the funnel: back to the entry point first
    done = tk.target_gate(jnp.int32(1), track)
    assert float(tk.distance_to_go(0.5, jnp.zeros(2), False, done, 0.6, 0.1, 0.15, 0.08)) == 0.0


@pytest.mark.unit
def test_speed_limit_only_in_front_of_unseen_gates():
    cfg = rp.RacingConfig(v_max=4.0, v_unseen=3.0, unseen_radius=0.8, a_brake=6.0)
    for visited in (False, True):
        track = tk.build_track(
            make_obs(visited=visited), POS_LOW, POS_HIGH, entry_dist=0.6, pass_depth=0.1
        )
        target = tk.target_gate(jnp.int32(0), track)
        near, far = rp.speed_limit(jnp.float32(0.5), target, cfg), rp.speed_limit(3.0, target, cfg)
        assert float(far) == 4.0
        assert float(near) == (4.0 if visited else 3.0)
    # Braking envelope: v^2 = v_unseen^2 + 2 a d
    np.testing.assert_allclose(
        float(rp.speed_limit(1.0, target._replace(unseen=1.0), cfg)), 3.376, atol=1e-3
    )


@pytest.mark.unit
def test_rollout_sees_gate_pass_and_crash():
    model = DroneModel(DRONE)
    cfg = rp.RacingConfig(dt=0.04, substeps=2)
    track = tk.build_track(make_obs(), POS_LOW, POS_HIGH, cfg.entry_dist, cfg.pass_depth)
    params = rp.RacingParams(model=model.discretize(cfg.dt), track=track, acc_bias=jnp.zeros(3))
    u = jnp.asarray([0.0, 0.2, 0.0, model.hover_thrust], dtype=jnp.float32)

    def fly(y: float) -> rp.RolloutState:
        drone = flying_state(model).at[1].set(y)
        x = rp.initial_state(drone, u, jnp.int32(0), track)
        for _ in range(10):
            x = rp.dynamics(x, u, params, cfg)
            assert np.isfinite(float(rp.running_cost(x, u, params, cfg)))
        return x

    through, into_frame = fly(0.0), fly(0.3)
    assert int(through.gate) == 1 and not bool(through.crashed)
    assert int(into_frame.gate) == 0 and bool(into_frame.crashed)


def integrator_engine(**cfg: float) -> MPPI:
    """1D problem: x_next = x + u, cost (x - 1)^2. The best plan moves x to 1 and stays there."""
    config = MPPIConfig(n_samples=256, horizon=4, temperature=0.05, noise_std=(0.2,), **cfg)
    return MPPI(config, lambda x, u, p: x + u[0], lambda x, u, p: (x - p) ** 2)


@pytest.mark.unit
def test_engine_shift_interpolates_the_plan():
    plan = jnp.arange(4.0)[:, None]
    np.testing.assert_allclose(integrator_engine()._shift(plan)[:, 0], [1.0, 2.0, 3.0, 3.0])
    np.testing.assert_allclose(
        integrator_engine(shift=0.5)._shift(plan)[:, 0], [0.5, 1.5, 2.5, 3.0]
    )


@pytest.mark.unit
def test_engine_more_passes_get_closer_to_the_optimum():
    engine = integrator_engine()
    state = engine.init(jnp.zeros(1), seed=0)
    costs = []
    for n_passes in (1, 5):
        _, _, info = engine.step(state, jnp.float32(0.0), jnp.float32(1.0), n_passes)
        costs.append(float(engine.rollout(info.plan, jnp.float32(0.0), jnp.float32(1.0))[0]))
    assert costs[1] < costs[0]
    _, u0, info = engine.step(state, jnp.float32(0.0), jnp.float32(1.0), 2, True)
    assert u0.shape == (1,) and info.plan.shape == (4, 1) and info.costs.shape == (256,)


@pytest.mark.unit
def test_estimator_predicts_over_the_command_delay():
    model, dt = DroneModel(DRONE), 0.02
    obs = make_obs()
    obs.update(pos=np.array([0.0, 0.0, 1.0]), vel=np.array([3.0, 0.0, 0.0]))
    command = np.array([0.1, 0.2, 0.0, model.hover_thrust], dtype=np.float32)

    no_delay = StateEstimator(model, dt, delay=0.0)
    state = no_delay.update(obs)
    no_delay.sent(command)
    np.testing.assert_array_equal(np.asarray(no_delay.ahead(state)), np.asarray(state))

    for delay, steps in ((0.02, [0.02]), (0.03, [0.01, 0.02]), (0.04, [0.02, 0.02])):
        estimator = StateEstimator(model, dt, delay=delay)
        state = estimator.update(obs)
        np.testing.assert_array_equal(np.asarray(estimator.ahead(state)), np.asarray(state))
        estimator.sent(command)  # From now on, this command is on its way
        expected = state
        for step in steps:
            expected = model_step(
                expected, jnp.asarray(command), model.discretize(step), jnp.zeros(3)
            )
        np.testing.assert_allclose(
            np.asarray(estimator.ahead(state)), np.asarray(expected), atol=1e-5
        )


@pytest.mark.unit
def test_reveal_boost_lasts_a_few_steps_after_a_pose_change():
    boost = RevealBoost(steps=2, passes=3, explore=True)
    obs = make_obs()
    assert boost.update(obs) == (1, False)
    assert boost.update(obs) == (1, False)
    moved = make_obs(gate_pos=(1.0, 0.1, 1.0), visited=True)
    assert boost.update(moved) == (3, True)
    assert boost.update(moved) == (3, True)
    assert boost.update(moved) == (1, False)
    boost.reset()
    assert boost.update(obs) == (1, False)
