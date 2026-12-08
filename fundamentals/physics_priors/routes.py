"""Example 1: one prior, three doors.

A damped pendulum gives a few noisy samples from small swings. A nominal model is the
physics prior: a pendulum with a wrong stiffness and no damping. Four learners use the
same network, the same data and the same optimizer. They differ in one thing only, the
place where the nominal model enters:

  black_box   nowhere
  guided      as one more input of the network           (physics-guided, survey Sec. 5.1)
  encoded     as a fixed part of the output: prior + net (physics-encoded, residual learning, Sec. 3.5.2)
  informed    as one more term of the training loss      (physics-informed, Sec. 4.1)

Source of the three classes: Piccinini et al., arXiv 2609.22319, Sec. 2 and Fig. 1.
The pendulum, the numbers and the code are ours.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from . import nets

K_TRUE = 9.81  # 1/s^2: gravity over length, for a length of 1 m
DAMPING = 0.3  # 1/s: the real pendulum has friction, the prior has none
NOISE = 0.05  # rad/s^2: standard deviation of the noise on each measured acceleration
TRAIN_BOX = (1.0, 2.0)  # the data hold small swings only: |theta| <= 1 rad, |omega| <= 2 rad/s
TEST_BOX = (2.8, 6.0)  # the test asks for large swings too
PRIOR_ERROR = 0.2  # the stiffness of the prior is 20 % too low
KINDS = ("black_box", "guided", "encoded", "informed")
HIDDEN = (32, 32)
SCALE = (np.pi, 6.0, 10.0)  # fixed scales of angle, rate and acceleration at the network


def true_acceleration(theta, omega, xp=np):
    """The real pendulum: theta'' = -k sin(theta) - c omega. The angle 0 points down."""
    return -K_TRUE * xp.sin(theta) - DAMPING * omega


def make_prior(error=PRIOR_ERROR, damping=0.0):
    """The two numbers of the nominal model: (stiffness, damping).

    The default is the prior of the lesson: the stiffness is 20 % too low and the friction is missing.
    """
    return np.array([(1.0 - error) * K_TRUE, damping])


def prior_acceleration(theta, omega, prior, xp=np):
    """The nominal model: a pendulum with the stiffness prior[0] and the damping prior[1]."""
    return -prior[0] * xp.sin(theta) - prior[1] * omega


def sample_box(rng, n, box):
    """n states (theta, omega), uniform in the box."""
    return np.column_stack([rng.uniform(-box[0], box[0], n), rng.uniform(-box[1], box[1], n)])


def make_data(seed, n, noise=NOISE):
    """n noisy samples (state, acceleration) from the small swings."""
    rng = np.random.default_rng(seed)
    x = sample_box(rng, n, TRAIN_BOX)
    return x, true_acceleration(x[:, 0], x[:, 1]) + noise * rng.standard_normal(n)


def test_sets(seed=10_000, n=4000):
    """Two exact test sets: inside the box of the data, and outside it."""
    rng = np.random.default_rng(seed)
    inside = sample_box(rng, n, TRAIN_BOX)
    wide = sample_box(rng, 4 * n, TEST_BOX)
    outside = wide[(np.abs(wide[:, 0]) > TRAIN_BOX[0]) | (np.abs(wide[:, 1]) > TRAIN_BOX[1])][:n]
    return {"inside": (inside, true_acceleration(inside[:, 0], inside[:, 1])),
            "outside": (outside, true_acceleration(outside[:, 0], outside[:, 1]))}


def collocation(seed=20_000, n=512):
    """States without a label, from the whole test range. The loss of `informed` uses them."""
    return sample_box(np.random.default_rng(seed), n, TEST_BOX)


def init(kind, seed):
    inputs = 3 if kind == "guided" else 2
    return nets.mlp_init(jax.random.PRNGKey(seed), (inputs, *HIDDEN, 1))


def predict(kind, params, x, prior):
    """Acceleration of each state in x (n, 2). `prior` holds the two numbers of the nominal model.

    black_box and informed do not read `prior`: after the training they are plain networks.
    """
    theta, omega = x[:, 0], x[:, 1]
    a0 = prior_acceleration(theta, omega, prior, jnp)
    columns = [theta / SCALE[0], omega / SCALE[1]]
    if kind == "guided":
        columns.append(a0 / SCALE[2])
    out = SCALE[2] * nets.mlp(params, jnp.stack(columns, axis=1))[:, 0]
    return out + a0 if kind == "encoded" else out


def make_loss(kind):
    def loss(params, x, a, x_free, prior, weight):
        data = jnp.mean((predict(kind, params, x, prior) - a) ** 2)
        if kind != "informed":
            return data
        wanted = prior_acceleration(x_free[:, 0], x_free[:, 1], prior, jnp)
        return data + weight * jnp.mean((predict(kind, params, x_free, prior) - wanted) ** 2)

    return loss


@lru_cache(maxsize=None)
def trainer(kind, steps):
    return nets.make_trainer(make_loss(kind), steps)


def train(kind, seed, n=60, prior=None, weight=1.0, steps=3000, noise=NOISE):
    """Trains one learner. Returns (params, prior, loss of the last step)."""
    x, a = make_data(seed, n, noise)
    prior = jnp.asarray(make_prior() if prior is None else prior, dtype=float)
    params, values = trainer(kind, steps)(init(kind, seed), jnp.asarray(x), jnp.asarray(a),
                                          jnp.asarray(collocation()), prior, weight)
    return params, prior, float(values[-1])


@lru_cache(maxsize=None)
def _predict_fn(kind):
    return jax.jit(lambda params, x, prior: predict(kind, params, x, prior))


def field(kind, params, prior):
    """A NumPy function f(x) -> accelerations of the trained learner."""
    prior = jnp.asarray(prior, dtype=float)
    return lambda x: np.asarray(_predict_fn(kind)(params, jnp.asarray(np.atleast_2d(x), dtype=float), prior))


def rmse(f, x, a):
    return float(np.sqrt(np.mean((f(x) - a) ** 2)))


def rollout(f, start, seconds=5.0, dt=0.01):
    """Runge-Kutta 4 for the state (theta, omega) with the acceleration function f. Returns (steps + 1, 2)."""
    def rate(s):
        return np.array([s[1], float(f(s[None, :])[0])])

    states = [np.asarray(start, dtype=float)]
    for _ in range(int(round(seconds / dt))):
        s = states[-1]
        k1 = rate(s)
        k2 = rate(s + 0.5 * dt * k1)
        k3 = rate(s + 0.5 * dt * k2)
        k4 = rate(s + dt * k3)
        states.append(s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4))
    return np.array(states)


def true_field(x):
    x = np.atleast_2d(x)
    return true_acceleration(x[:, 0], x[:, 1])


def prior_field(prior):
    return lambda x: prior_acceleration(np.atleast_2d(x)[:, 0], np.atleast_2d(x)[:, 1], np.asarray(prior))


def score(f, sets=None, start=(2.5, 0.0)):
    """The three numbers of one acceleration function f."""
    sets = sets or test_sets()
    truth = rollout(true_field, start)
    return {"rmse_inside": rmse(f, *sets["inside"]), "rmse_outside": rmse(f, *sets["outside"]),
            "rollout_rmse_rad": float(np.sqrt(np.mean((rollout(f, start)[:, 0] - truth[:, 0]) ** 2)))}


def evaluate(kind, params, prior, sets=None):
    return score(field(kind, params, prior), sets)


def prior_swap_change(kind, params, prior, sets=None):
    """How much the prediction changes when the prior changes after the training, in rad/s^2.

    The function halves the stiffness of the prior and compares the two predictions.
    0 means that the learner does not call the prior at inference.
    """
    x = (sets or test_sets())["outside"][0]
    half = np.asarray(prior) * np.array([0.5, 1.0])
    return float(np.max(np.abs(field(kind, params, half)(x) - field(kind, params, prior)(x))))
