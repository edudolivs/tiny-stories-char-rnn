"""Testes de optim.py: clipping, SGD, Adagrad e Adam."""

import unittest

import numpy as np

from charrnn.optim import SGD, Adagrad, Adam, clip_gradients


def scalar_params(value=0.0):
    return {"w": np.array([value])}


class TestClipGradients(unittest.TestCase):
    def test_limits_each_component(self):
        grads = {"W": np.array([[12.0, -0.5], [3.0, -7.0]]), "b": np.array([5.5])}
        clip_gradients(grads, 5.0)
        np.testing.assert_array_equal(grads["W"], [[5.0, -0.5], [3.0, -5.0]])
        np.testing.assert_array_equal(grads["b"], [5.0])

    def test_works_in_place(self):
        grad = np.array([10.0, -10.0])
        grads = {"W": grad}
        clip_gradients(grads, 1.0)
        self.assertIs(grads["W"], grad)
        np.testing.assert_array_equal(grad, [1.0, -1.0])

    def test_small_values_are_unchanged(self):
        grads = {"W": np.array([0.1, -4.9, 5.0])}
        clip_gradients(grads, 5.0)
        np.testing.assert_array_equal(grads["W"], [0.1, -4.9, 5.0])

    def test_clip_must_be_positive(self):
        with self.assertRaises(ValueError):
            clip_gradients({"W": np.zeros(2)}, 0.0)


class TestSGD(unittest.TestCase):
    def test_one_step(self):
        params = {"W": np.array([1.0, 2.0])}
        SGD(learning_rate=0.1).update(params, {"W": np.array([0.5, -1.0])})
        np.testing.assert_allclose(params["W"], [0.95, 2.1])


class TestAdagrad(unittest.TestCase):
    def test_two_steps_by_hand(self):
        # passo 1: soma = 4,  w = 0 - 0,1 * 2 / 2       = -0,1
        # passo 2: soma = 8,  w = -0,1 - 0,1 * 2 / √8   = -0,170710...
        params = scalar_params()
        optimizer = Adagrad(learning_rate=0.1)
        optimizer.update(params, {"w": np.array([2.0])})
        np.testing.assert_allclose(params["w"], [-0.1], rtol=1e-7)
        optimizer.update(params, {"w": np.array([2.0])})
        np.testing.assert_allclose(params["w"], [-0.17071067736865475], rtol=1e-7)

    def test_steps_shrink_with_constant_gradient(self):
        params = scalar_params()
        optimizer = Adagrad(learning_rate=0.1)
        positions = [0.0]
        for _ in range(5):
            optimizer.update(params, {"w": np.array([1.0])})
            positions.append(params["w"][0])
        steps = -np.diff(positions)
        self.assertTrue(np.all(np.diff(steps) < 0))

    def test_each_parameter_has_its_own_memory(self):
        params = {"a": np.array([0.0]), "b": np.array([0.0])}
        optimizer = Adagrad(learning_rate=0.1)
        optimizer.update(params, {"a": np.array([3.0]), "b": np.array([0.0])})
        optimizer.update(params, {"a": np.array([0.0]), "b": np.array([3.0])})
        # os dois deram um único passo com gradiente 3: os dois andaram 0,1
        np.testing.assert_allclose(params["a"], params["b"])


class TestAdam(unittest.TestCase):
    def test_two_steps_by_hand(self):
        params = scalar_params()
        optimizer = Adam(learning_rate=0.002)
        optimizer.update(params, {"w": np.array([2.0])})
        np.testing.assert_allclose(params["w"], [-0.002], rtol=1e-7)
        optimizer.update(params, {"w": np.array([-1.0])})
        np.testing.assert_allclose(params["w"], [-0.0025326740659513706], rtol=1e-7)

    def test_first_step_ignores_gradient_scale(self):
        # com a correção de viés, o primeiro passo tem tamanho lr qualquer que seja |g|
        for grad in (1e-3, 1.0, 1e3):
            params = scalar_params()
            Adam(learning_rate=0.002).update(params, {"w": np.array([grad])})
            np.testing.assert_allclose(params["w"], [-0.002], rtol=1e-4)


class TestAllOptimizers(unittest.TestCase):
    def make_optimizers(self):
        return {
            "SGD": SGD(learning_rate=0.1),
            "Adagrad": Adagrad(learning_rate=0.5),
            "Adam": Adam(learning_rate=0.05),
        }

    def test_params_are_updated_in_place(self):
        for name, optimizer in self.make_optimizers().items():
            with self.subTest(optimizer=name):
                weights = np.ones((2, 3))
                params = {"W": weights}
                optimizer.update(params, {"W": np.ones((2, 3))})
                self.assertIs(params["W"], weights)
                self.assertTrue(np.all(weights < 1.0))

    def test_grads_are_not_changed(self):
        for name, optimizer in self.make_optimizers().items():
            with self.subTest(optimizer=name):
                grad = np.array([0.3, -0.7])
                optimizer.update({"W": np.zeros(2)}, {"W": grad})
                np.testing.assert_array_equal(grad, [0.3, -0.7])

    def test_mismatched_keys_raise(self):
        for name, optimizer in self.make_optimizers().items():
            with self.subTest(optimizer=name), self.assertRaises(KeyError):
                optimizer.update({"W": np.zeros(2)}, {"V": np.zeros(2)})

    def test_minimize_a_quadratic(self):
        # f(W, b) = soma((W - alvo_W)²) + soma((b - alvo_b)²), gradiente 2 (theta - alvo)
        rng = np.random.default_rng(seed=0)
        targets = {"W": rng.normal(size=(3, 4)), "b": rng.normal(size=4)}
        for name, optimizer in self.make_optimizers().items():
            with self.subTest(optimizer=name):
                params = {"W": np.zeros((3, 4)), "b": np.zeros(4)}
                for _ in range(2000):
                    grads = {key: 2 * (params[key] - targets[key]) for key in params}
                    optimizer.update(params, grads)
                for key in params:
                    np.testing.assert_allclose(params[key], targets[key], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
