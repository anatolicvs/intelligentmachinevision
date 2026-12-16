import math

import numpy as np

from perception.rememsplat import blend as B


def test_weights_sum_to_the_opacity_of_the_ray():
    a = np.random.default_rng(0).random((5, 7))
    np.testing.assert_allclose(B.blend_weights(a).sum(-1), 1 - np.prod(1 - a, -1))


def test_weight_is_the_gradient_of_the_picture():
    """The refiner reads the weight of each splat from one backward pass: d pixel / d colour = weight."""
    rng = np.random.default_rng(1)
    a, c, h = rng.random(6), rng.random(6), 1e-6
    grad = [(B.composite(a, c + h * np.eye(6)[i]) - B.composite(a, c)) / h for i in range(6)]
    np.testing.assert_allclose(grad, B.blend_weights(a), atol=1e-9)


def test_nearest_layer_known_values_and_simulation():
    np.testing.assert_allclose(B.nearest_layer_error(1), 0, atol=1e-9)
    np.testing.assert_allclose(B.nearest_layer_error(2), -1 / math.sqrt(math.pi), atol=1e-6)
    np.testing.assert_allclose(B.nearest_layer_error(3), -1.5 / math.sqrt(math.pi), atol=1e-6)
    z = np.random.default_rng(0).normal(size=(200_000, 10)).min(1).mean()
    np.testing.assert_allclose(B.nearest_layer_error(10), z, atol=0.01)


def test_repair_set():
    w = np.array([[0.004, 0.5, 0.0, 0.0], [0.004, 0.0, 0.02, 0.0]])
    assert B.repair_set(w, np.array([False, False, False, True])).tolist() == [False, True, True, True]
