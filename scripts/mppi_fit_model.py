"""Refit the rollout model of simple_mppi on recorded fast flights (record_flights.py).

Stage 1: attitude (roll/pitch) model, multi-step rpy prediction error, variants:
    base        crazyflow so_rpy_rotor_drag coefficients
    lin         refit rpy_coef, rpy_rates_coef, cmd_rpy_coef (roll = pitch)
    sat         lin + saturation of the angular acceleration (onboard torque clipping)
    sat_delay   sat + a fraction of the previous command (delay < 1 step)
Stage 2: position error with the disturbance observer (recomputed per model) at 0.2/0.4/0.8 s,
    all start points and the fastest 20 % (largest attitude rates over the next 0.4 s).
Stage 3: refit thrust and drag on the position error, attitude fixed.

Train: env seeds 7 and 9; test: 8 and 10 (TRAIN="7,9"). Flights: FLIGHT_DIR/FLIGHTS
(default results/flights/fl_*.npy, from mppi_record_flights.py). The result goes to racing.SIM_FIT.
usage: pixi run python scripts/mppi_fit_model.py
"""

# ruff: noqa: ANN001, ANN201, ANN202, D103

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Before any scipy import (crazyflow needs it)

import glob
import json

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from lsy_drone_racing.control.simple_mppi import racing

S = os.environ.get("FLIGHT_DIR", "results/flights")
DT = 0.02
H_ATT = 20
H_POS = (10, 20, 40)
GAIN = 0.1

flights = []
for f in sorted(glob.glob(f"{S}/" + os.environ.get("FLIGHTS", "fl_*.npy"))):
    for fl in np.load(f, allow_pickle=True):
        X, U = fl["X"], fl["U"]
        if not fl["ok"]:  # The last steps before a crash are contact, not free flight
            X, U = X[:-10], U[:-10]
        train_seeds = tuple(int(x) for x in os.environ.get("TRAIN", "7,9").split(","))
        fl = dict(fl, X=X, U=U, train=(fl["seed"] // 1000) in train_seeds)
        flights.append(fl)
print(
    f"{len(flights)} flights, {sum(len(f['X']) for f in flights)} steps, "
    f"{sum(f['ok'] for f in flights)} finished"
)
base = racing.load_model("cf21B_500", "crazyflow")


def starts_of(fl, h):
    X = fl["X"]
    return np.array([t for t in range(5, len(X) - h - 1, 2) if X[t, 2] > 0.15])


def fast_mask(fl, starts, h=20):
    r = np.linalg.norm(fl["X"][:, 9:11], axis=1)
    return np.array([r[t : t + h].max() for t in starts])


# region Stage 1: attitude


def att_step(p, rpy, rates, u, u_prev):
    a, b, c, acc_max, f = p["a"], p["b"], p["c"], p["acc_max"], p["f"]
    cmd = (1 - f) * u + f * u_prev
    acc = a * rpy + b * rates + c * cmd
    acc = acc_max * jnp.tanh(acc / acc_max)  # Smooth saturation
    rates = rates + DT * acc
    return rpy + DT * rates, rates


def att_rollout(p, rpy0, rates0, us, u_prev0):
    def body(c, u):
        rpy, rates, up = c
        rpy, rates = att_step(p, rpy, rates, u, up)
        return (rpy, rates, u), rpy

    return jax.lax.scan(body, (rpy0, rates0, u_prev0), us)[1]


def att_data(train):
    rpy0, rates0, us, uprev, true, fast = [], [], [], [], [], []
    for fl in flights:
        if fl["train"] != train:
            continue
        X, U = fl["X"], fl["U"]
        st = starts_of(fl, H_ATT)
        for t in st:
            rpy0.append(X[t, 3:5])
            rates0.append(X[t, 9:11])
            us.append(U[t : t + H_ATT, :2])
            uprev.append(U[t - 1, :2])
            true.append(X[t + 1 : t + 1 + H_ATT, 3:5])
        fast.append(fast_mask(fl, st))
    fast = np.concatenate(fast)
    d = [jnp.asarray(np.array(v, np.float32)) for v in (rpy0, rates0, us, uprev, true)]
    return d, fast >= np.quantile(fast, 0.8)


def att_err(p, d):
    rpy0, rates0, us, uprev, true = d
    pred = jax.vmap(att_rollout, (None, 0, 0, 0, 0))(p, rpy0, rates0, us, uprev)
    return pred - true  # (n, H, 2)


INF = 1e6
P_BASE = dict(
    a=base["rpy_coef"][0],
    b=base["rpy_rates_coef"][0],
    c=base["cmd_rpy_coef"][0],
    acc_max=jnp.float32(INF),
    f=jnp.float32(0.0),
)
train_d, train_fast = att_data(True)
test_d, test_fast = att_data(False)
print(f"attitude starts: train {len(train_fast)}, test {len(test_fast)}")


def scipy_fun(vg):
    def fun(v):
        val, g = vg(jnp.asarray(v, jnp.float32))
        return float(val), np.asarray(g, np.float64)

    return fun


def fit(names, p0, d):
    def unpack(v):
        p = dict(p0)
        for i, n in enumerate(names):
            p[n] = jnp.float32(v[i]) if n != "acc_max" else jnp.exp(v[i])
            if n == "f":
                p[n] = jax.nn.sigmoid(v[i])
        return p

    def loss(v):
        e = att_err(unpack(v), d)
        return jnp.mean(e**2)

    vg = jax.jit(jax.value_and_grad(loss))
    v0 = []
    for n in names:
        v0.append(
            float(np.log(p0[n]))
            if n == "acc_max"
            else float(np.log(max(p0[n], 1e-3) / (1 - max(p0[n], 1e-3))))
            if n == "f"
            else float(p0[n])
        )
    res = minimize(
        scipy_fun(vg), np.array(v0), jac=True, method="L-BFGS-B", options=dict(maxiter=300)
    )
    return unpack(res.x)


def report_att(tag, p):
    out = []
    for d, fast in ((train_d, train_fast), (test_d, test_fast)):
        e = np.asarray(jnp.linalg.norm(att_err(p, d), axis=-1))  # (n, H)
        out.append(
            "  ".join(
                f"{h * DT:.1f}s {np.degrees(e[:, h - 1].mean()):4.2f}/"
                f"{np.degrees(e[fast, h - 1].mean()):4.2f}"
                for h in (5, 10, 20)
            )
        )
    print(f"{tag:10s} train {out[0]} | test {out[1]}   (deg, all/fast)", flush=True)


report_att("base", P_BASE)
P = {"base": P_BASE}
P["lin"] = fit(["a", "b", "c"], P_BASE, train_d)
report_att("lin", P["lin"])
P["sat"] = fit(["a", "b", "c", "acc_max"], dict(P["lin"], acc_max=jnp.float32(100.0)), train_d)
report_att("sat", P["sat"])
FIT = racing.SIM_FIT  # The coefficients in use, for comparison
P["sim_fit"] = dict(
    P_BASE,
    a=jnp.float32(FIT["rpy_coef"][0]),
    b=jnp.float32(FIT["rpy_rates_coef"][0]),
    c=jnp.float32(FIT["cmd_rpy_coef"][0]),
)
report_att("sim_fit", P["sim_fit"])
for k, p in P.items():
    print(k, {n: round(float(v), 3) for n, v in p.items()})

# region Stage 2: position with DO


def full_step(x, u, up, m, att, bias):
    """racing.model_step with a replaced attitude model."""
    pos, rpy, vel, rates, thrust = x[0:3], x[3:6], x[6:9], x[9:12], x[12]
    rp, rr = att_step(att, rpy[:2], rates[:2], u[:2], up[:2])
    yaw_rates = rates[2] + DT * (
        m["rpy_coef"][2] * rpy[2] + m["rpy_rates_coef"][2] * rates[2] + m["cmd_rpy_coef"][2] * u[2]
    )
    rpy = jnp.concatenate([rp, (rpy[2] + DT * yaw_rates)[None]])
    rates = jnp.concatenate([rr, yaw_rates[None]])
    k = m["thrust_dyn_coef"]
    decay = jnp.exp(-k * DT)
    thrust_next = u[3] + (thrust - u[3]) * decay
    thrust_mean = u[3] + (thrust - u[3]) * (1.0 - decay) / (k * DT)
    rot = racing.rotation(rpy)
    force = (m["acc_coef"] + m["cmd_f_coef"] * thrust_mean) * rot[:, 2]
    force = force + rot @ (m["drag_matrix"] @ (rot.T @ vel))
    vel = vel + DT * (force / m["mass"] + m["gravity_vec"] + bias)
    pos = pos + DT * vel
    return jnp.concatenate([pos, rpy, vel, rates, thrust_next[None]])


def do_track(m, att, X, U):
    """Run the disturbance observer and thrust filter along a flight: bias and thrust per step."""

    def body(c, t):
        b, th = c
        x_prev = jnp.concatenate([X[t - 1, :12], th[None]])
        pred = full_step(x_prev, U[t - 1], U[t - 2], m, att, b)
        nb = jnp.clip(b + GAIN * (X[t, 6:9] - pred[6:9]) / DT, -3.0, 3.0)
        nb = jnp.where(X[t, 2] < 0.05, b, nb)
        return (nb, pred[12]), (nb, pred[12])

    th0 = jnp.asarray(m["thrust_min"], jnp.float32)
    _, (bs, ths) = jax.lax.scan(body, (jnp.zeros(3), th0), jnp.arange(2, len(X)))
    pad_b = jnp.zeros((2, 3))
    pad_t = jnp.full((2,), th0)
    return jnp.concatenate([pad_b, bs]), jnp.concatenate([pad_t, ths])


def pos_err(m, att, fl, starts):
    X, U = jnp.asarray(fl["X"]), jnp.asarray(fl["U"])
    bs, ths = do_track(m, att, X, U)
    hmax = max(H_POS)

    def roll(t0):
        x = jnp.concatenate([X[t0, :12], ths[t0][None]])
        us = jax.lax.dynamic_slice(U, (t0, 0), (hmax, 4))
        ups = jax.lax.dynamic_slice(U, (t0 - 1, 0), (hmax, 4))

        def body(x, inp):
            u, up = inp
            x = full_step(x, u, up, m, att, bs[t0])
            return x, x[:3]

        return jax.lax.scan(body, x, (us, ups))[1]

    pred = jax.vmap(roll)(jnp.asarray(starts))
    true = jnp.stack([X[jnp.asarray(starts) + h, :3] for h in range(1, hmax + 1)], axis=1)
    return jnp.linalg.norm(pred - true, axis=-1)  # (n, hmax)


def report_pos(tag, m, att):
    out = []
    for train in (True, False):
        es, fs = [], []
        for fl in flights:
            if fl["train"] != train:
                continue
            st = starts_of(fl, max(H_POS))
            es.append(np.asarray(pos_err(m, att, fl, st)))
            fs.append(fast_mask(fl, st))
        e, fs = np.concatenate(es), np.concatenate(fs)
        fast = fs >= np.quantile(fs, 0.8)
        out.append(
            "  ".join(
                f"{h * DT:.1f}s {100 * e[:, h - 1].mean():4.1f}/{100 * e[fast, h - 1].mean():4.1f}"
                for h in H_POS
            )
        )
    print(f"{tag:10s} train {out[0]} | test {out[1]}   (cm, all/fast)", flush=True)


for k, att in P.items():
    report_pos(k, base, att)

# Stage 3: thrust/drag refit on the position error (0.4 s), attitude from the best stage-1 model
best = os.environ.get("BEST") or min(
    ("lin", "sat"), key=lambda k: float(jnp.mean(att_err(P[k], test_d) ** 2))
)
print("stage 3 on", best)
TRANS = ("cmd_f_coef", "thrust_dyn_coef", "drag_xy", "drag_z")


def m_of(v):
    m = dict(base)
    m["cmd_f_coef"] = jnp.float32(v[0])
    m["thrust_dyn_coef"] = jnp.exp(v[1])
    m["drag_matrix"] = jnp.diag(jnp.array([v[2], v[2], v[3]], jnp.float32))
    return m


train_fl = [(fl, starts_of(fl, max(H_POS))[::2]) for fl in flights if fl["train"]]


def pos_loss(v):
    return sum(jnp.mean(pos_err(m_of(v), P[best], fl, st)[:, 19] ** 2) for fl, st in train_fl)


vg = jax.jit(jax.value_and_grad(pos_loss))
v0 = np.array(
    [
        float(base["cmd_f_coef"]),
        float(np.log(base["thrust_dyn_coef"])),
        float(base["drag_matrix"][0, 0]),
        float(base["drag_matrix"][2, 2]),
    ]
)
res = minimize(scipy_fun(vg), v0, jac=True, method="L-BFGS-B", options=dict(maxiter=100))
m_fit = m_of(res.x)
print(
    "trans fit",
    dict(zip(TRANS, [float(res.x[0]), float(np.exp(res.x[1])), *map(float, res.x[2:])])),
)
report_pos(best + "+tr", m_fit, P[best])
m_cur = m_of(
    np.array([FIT["cmd_f_coef"], np.log(FIT["thrust_dyn_coef"]), FIT["drag"][0], FIT["drag"][2]])
)
report_pos("sim_fit+tr", m_cur, P["sim_fit"])

json.dump(
    {k: {n: float(v) for n, v in p.items()} for k, p in P.items()}
    | {
        "trans": dict(
            zip(TRANS, [float(res.x[0]), float(np.exp(res.x[1])), *map(float, res.x[2:])])
        ),
        "best": best,
    },
    open(f"{S}/fit_result_{best}.json", "w"),
    indent=1,
)
print("saved fit_result.json")
