"""Small multilayer perceptrons and one training loop, in JAX with 64-bit numbers.

The two examples of the lesson use the same network and the same optimizer for each
learner. Then a difference between two learners comes from the place of the physics prior.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402


def mlp_init(key, sizes, last_scale=1.0):
    """Weights of a perceptron with layer widths `sizes`. Biases start at 0."""
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for k, n_in, n_out in zip(keys, sizes[:-1], sizes[1:]):
        params.append((jax.random.normal(k, (n_in, n_out)) / jnp.sqrt(n_in), jnp.zeros(n_out)))
    w, b = params[-1]
    params[-1] = (w * last_scale, b)
    return params


def mlp(params, x):
    """tanh in each hidden layer, no function after the last layer."""
    for w, b in params[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def count(params):
    return int(sum(w.size + b.size for w, b in params))


def make_trainer(loss, steps, lr=5e-3):
    """Returns run(params, *args) -> (params, loss of each step). Adam on the full batch.

    The learning rate falls on a cosine curve to 1 % of `lr`. JAX compiles `run` one
    time for each shape of the arguments.
    """
    optimizer = optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.01))

    @jax.jit
    def run(params, *args):
        def body(carry, _):
            p, state = carry
            value, grads = jax.value_and_grad(loss)(p, *args)
            updates, state = optimizer.update(grads, state)
            return (optax.apply_updates(p, updates), state), value

        (params, _), values = jax.lax.scan(body, (params, optimizer.init(params)), None, length=steps)
        return params, values

    return run
