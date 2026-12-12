"""Gradcheck numérico (C13): o backward das duas RNNs contra diferenças finitas.

Critério da fase 3: erro relativo < 1e-5 em todos os parâmetros, nas duas classes.
As redes são pequenas (V, H e T de um dígito) para dar para perturbar cada peso, um por vez.
"""

import unittest

import numpy as np

from charrnn.rnn import BatchedRNN, SingleRNN

MAX_RELATIVE_ERROR = 1e-5


# [C13] Diferença centrada: (L(w + ε) - L(w - ε)) / 2ε erra só O(ε²), contra O(ε) da diferença para um lado
def numerical_gradient(loss_fn, param, eps=1e-5):
    """Gradiente de loss_fn() em relação a cada componente de `param`, perturbando um por vez.

    `param` é alterado no lugar durante a conta e volta ao valor original no fim.
    """
    grad = np.zeros_like(param)
    for index in np.ndindex(param.shape):
        original = param[index]
        param[index] = original + eps
        loss_plus = loss_fn()
        param[index] = original - eps
        loss_minus = loss_fn()
        param[index] = original
        grad[index] = (loss_plus - loss_minus) / (2 * eps)
    return grad


# [C13] Erro relativo: ‖a - n‖ / (‖a‖ + ‖n‖) não depende da escala do gradiente, ao contrário do erro absoluto
def relative_error(analytic, numeric):
    """Erro relativo entre dois gradientes do mesmo parâmetro (0 quando os dois são zero)."""
    denominator = np.linalg.norm(analytic) + np.linalg.norm(numeric)
    if denominator == 0.0:
        return 0.0
    return np.linalg.norm(analytic - numeric) / denominator


def gradcheck(model, inputs, targets, h_prev):
    """Erro relativo de cada parâmetro: backward do modelo × diferenças finitas da perda."""
    _, _, cache = model.forward(inputs, targets, h_prev)
    analytic = model.backward(cache)

    def loss_fn():
        return model.forward(inputs, targets, h_prev)[0]

    return {
        name: relative_error(analytic[name], numerical_gradient(loss_fn, model.params[name]))
        for name in model.params
    }


class GradcheckTestCase(unittest.TestCase):
    def assert_gradients_match(self, errors):
        self.assertEqual(set(errors), {"W_xh", "W_hh", "W_hy", "b_h", "b_y"})
        for name, error in errors.items():
            with self.subTest(param=name):
                self.assertLess(error, MAX_RELATIVE_ERROR)


class TestHelpers(unittest.TestCase):
    def test_numerical_gradient_of_a_known_function(self):
        # L(w) = soma(w³) → dL/dw = 3w²
        weights = np.array([[0.5, -1.0], [2.0, 0.1]])
        numeric = numerical_gradient(lambda: float(np.sum(weights**3)), weights)
        np.testing.assert_allclose(numeric, 3 * weights**2, rtol=1e-8)

    def test_numerical_gradient_restores_the_param(self):
        weights = np.array([0.3, -0.7, 1.1])
        before = weights.copy()
        numerical_gradient(lambda: float(np.sum(np.sin(weights))), weights)
        np.testing.assert_array_equal(weights, before)

    def test_relative_error(self):
        self.assertEqual(relative_error(np.zeros(3), np.zeros(3)), 0.0)
        self.assertAlmostEqual(relative_error(np.array([1.0, 0.0]), np.array([1.0, 0.0])), 0.0)
        # ‖[0, 1]‖ / (‖[1, 0]‖ + ‖[1, 1]‖) = 1 / (1 + √2)
        self.assertAlmostEqual(relative_error(np.array([1.0, 0.0]), np.array([1.0, 1.0])), 1 / (1 + np.sqrt(2)))


class TestSingleRNN(GradcheckTestCase):
    def test_all_params(self):
        model = SingleRNN(vocab_size=5, hidden_size=4, seed=1)
        rng = np.random.default_rng(10)
        # caracteres repetidos na entrada: a mesma linha de W_xh soma vários passos
        inputs = np.array([0, 2, 2, 4, 0, 1, 2])
        targets = rng.integers(0, 5, size=len(inputs))
        h_prev = rng.uniform(-0.5, 0.5, size=4)
        self.assert_gradients_match(gradcheck(model, inputs, targets, h_prev))

    def test_several_seeds(self):
        for seed in (2, 3, 4):
            with self.subTest(seed=seed):
                model = SingleRNN(vocab_size=6, hidden_size=5, seed=seed)
                rng = np.random.default_rng(seed)
                inputs, targets = rng.integers(0, 6, size=(2, 8))
                self.assert_gradients_match(gradcheck(model, inputs, targets, np.zeros(5)))


class TestBatchedRNN(GradcheckTestCase):
    def test_all_params(self):
        model = BatchedRNN(vocab_size=5, hidden_size=4, seed=1)
        rng = np.random.default_rng(20)
        # o caractere 2 aparece em várias linhas e passos: é o caso que exige np.add.at
        inputs = np.array([[0, 2, 2, 4, 1], [2, 2, 3, 0, 2], [1, 4, 2, 2, 0]])
        targets = rng.integers(0, 5, size=inputs.shape)
        h_prev = rng.uniform(-0.5, 0.5, size=(3, 4))
        self.assert_gradients_match(gradcheck(model, inputs, targets, h_prev))

    def test_several_seeds_and_batch_sizes(self):
        for seed, batch_size in ((2, 1), (3, 2), (4, 6)):
            with self.subTest(seed=seed, batch_size=batch_size):
                model = BatchedRNN(vocab_size=6, hidden_size=5, seed=seed)
                rng = np.random.default_rng(seed)
                inputs = rng.integers(0, 6, size=(batch_size, 7))
                targets = rng.integers(0, 6, size=(batch_size, 7))
                h_prev = rng.uniform(-0.5, 0.5, size=(batch_size, 5))
                self.assert_gradients_match(gradcheck(model, inputs, targets, h_prev))


class TransposedRecurrentGradient(BatchedRNN):
    """BatchedRNN com um erro clássico (C08): o gradiente de W_hh transposto, mesma forma."""

    def backward(self, cache):
        grads = super().backward(cache)
        grads["W_hh"] = grads["W_hh"].T
        return grads


class RepeatedIndexBug(BatchedRNN):
    """BatchedRNN com `+=` no lugar de np.add.at: índices repetidos de W_xh somam uma vez só."""

    def backward(self, cache):
        grads = super().backward(cache)
        inputs = cache["inputs"]
        hidden_states = cache["hidden_states"]
        # refaz δa_t de cada passo para montar o gradiente de W_xh do jeito errado
        dlogits_h = (cache["probs"] - np.eye(self.vocab_size)[cache["targets"]]) / cache["targets"].size
        dh_from_output = dlogits_h @ self.params["W_hy"].T
        dh_from_next = np.zeros((inputs.shape[0], self.hidden_size))
        wrong = np.zeros_like(self.params["W_xh"])
        for t in reversed(range(inputs.shape[1])):
            dpre = (dh_from_output[:, t] + dh_from_next) * (1.0 - hidden_states[:, t + 1] ** 2)
            wrong[inputs[:, t]] += dpre  # o erro: linhas repetidas no lote contam uma vez
            dh_from_next = dpre @ self.params["W_hh"].T
        grads["W_xh"] = wrong
        return grads


class TestGradcheckCatchesBugs(unittest.TestCase):
    """O gradcheck só vale se reprova um backward errado que roda sem erro de forma."""

    def setUp(self):
        rng = np.random.default_rng(30)
        self.inputs = np.array([[2, 2, 1, 0], [2, 3, 2, 2]])  # o 2 se repete no mesmo passo
        self.targets = rng.integers(0, 5, size=self.inputs.shape)
        self.h_prev = rng.uniform(-0.5, 0.5, size=(2, 4))

    def test_transposed_w_hh_gradient_fails(self):
        errors = gradcheck(TransposedRecurrentGradient(5, 4, seed=1), self.inputs, self.targets, self.h_prev)
        self.assertGreater(errors["W_hh"], 1e-2)
        self.assertLess(errors["W_hy"], MAX_RELATIVE_ERROR)  # o resto continua certo

    def test_plus_equals_with_repeated_indices_fails(self):
        errors = gradcheck(RepeatedIndexBug(5, 4, seed=1), self.inputs, self.targets, self.h_prev)
        self.assertGreater(errors["W_xh"], 1e-2)
        self.assertLess(errors["W_hh"], MAX_RELATIVE_ERROR)


if __name__ == "__main__":
    unittest.main()
