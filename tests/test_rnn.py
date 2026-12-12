"""Testes de rnn.py: init_params, SingleRNN (forward, step, backward).

O gradcheck numérico (C13) fica em outro arquivo.
"""

import math
import unittest

import numpy as np

from charrnn.rnn import SingleRNN, count_params, init_params

PARAM_NAMES = {"W_xh", "W_hh", "W_hy", "b_h", "b_y"}


def random_sequence(vocab_size, length, seed):
    """Entradas e alvos aleatórios (inteiros em [0, V)) para testar formas e contas."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, vocab_size, size=length), rng.integers(0, vocab_size, size=length)


class TestInitParams(unittest.TestCase):
    def test_keys_and_shapes(self):
        params = init_params(vocab_size=37, hidden_size=16, rng=np.random.default_rng(1))
        self.assertEqual(set(params), PARAM_NAMES)
        self.assertEqual(params["W_xh"].shape, (37, 16))
        self.assertEqual(params["W_hh"].shape, (16, 16))
        self.assertEqual(params["W_hy"].shape, (16, 37))
        self.assertEqual(params["b_h"].shape, (16,))
        self.assertEqual(params["b_y"].shape, (37,))
        for value in params.values():
            self.assertEqual(value.dtype, np.float64)

    def test_biases_start_at_zero(self):
        params = init_params(37, 16, np.random.default_rng(1))
        np.testing.assert_array_equal(params["b_h"], np.zeros(16))
        np.testing.assert_array_equal(params["b_y"], np.zeros(37))

    def test_glorot_range_and_variance(self):
        # U(-a, a) com a = sqrt(6 / (fan_in + fan_out)); variância = a² / 3 = 2 / (fan_in + fan_out)
        params = init_params(37, 256, np.random.default_rng(1))
        for name, (fan_in, fan_out) in {"W_xh": (37, 256), "W_hh": (256, 256), "W_hy": (256, 37)}.items():
            with self.subTest(param=name):
                limit = math.sqrt(6 / (fan_in + fan_out))
                self.assertLessEqual(np.abs(params[name]).max(), limit)
                self.assertAlmostEqual(params[name].var(), 2 / (fan_in + fan_out), delta=0.05 * 2 / (fan_in + fan_out))

    def test_same_seed_same_weights(self):
        first = SingleRNN(37, 16, seed=7).params
        second = SingleRNN(37, 16, seed=7).params
        other = SingleRNN(37, 16, seed=8).params
        for name in PARAM_NAMES:
            np.testing.assert_array_equal(first[name], second[name])
        self.assertFalse(np.array_equal(first["W_hh"], other["W_hh"]))

    def test_count_params(self):
        # V·H + H·H + H·V + H + V
        params = init_params(37, 128, np.random.default_rng(1))
        self.assertEqual(count_params(params), 37 * 128 + 128 * 128 + 128 * 37 + 128 + 37)


class TestForward(unittest.TestCase):
    def test_initial_loss_is_close_to_ln_v(self):
        # Com logits pequenos de desvio σ, a perda esperada é ≈ ln V + σ²/2 (ver C12).
        # Medido com seeds 1 a 20, 200 caracteres aleatórios e H = 128 ou 256: σ ≈ 0,31 a
        # 0,34, excesso médio de 0,04 a 0,06 nat e, no pior seed, 0,12. A tolerância de
        # 0,15 nat (4% de ln 37) cobre isso e ainda pega uma inicialização errada: com
        # pesos N(0, 1), a perda inicial passa de 20.
        for vocab_size in (37, 63):
            for hidden_size in (128, 256):
                with self.subTest(V=vocab_size, H=hidden_size):
                    model = SingleRNN(vocab_size, hidden_size, seed=1)
                    inputs, targets = random_sequence(vocab_size, 200, seed=2)
                    loss, _, _ = model.forward(inputs, targets, np.zeros(hidden_size))
                    self.assertAlmostEqual(loss, math.log(vocab_size), delta=0.15)

    def test_shapes(self):
        model = SingleRNN(vocab_size=5, hidden_size=4)
        inputs, targets = random_sequence(5, 6, seed=1)
        loss, h_last, cache = model.forward(inputs, targets, np.zeros(4))
        self.assertIsInstance(loss, float)
        self.assertEqual(h_last.shape, (4,))
        self.assertEqual(cache["hidden_states"].shape, (7, 4))  # T + 1 estados, contando h_prev
        self.assertEqual(cache["probs"].shape, (6, 5))
        self.assertTrue(np.all(np.abs(h_last) < 1))  # saída da tanh

    def test_step_by_step_reproduces_forward(self):
        model = SingleRNN(vocab_size=7, hidden_size=5, seed=3)
        inputs, targets = random_sequence(7, 10, seed=4)
        h_prev = np.random.default_rng(5).uniform(-1, 1, size=5)
        loss, h_last, _ = model.forward(inputs, targets, h_prev)

        h = h_prev
        step_losses = []
        for char_idx, target in zip(inputs, targets):
            logits, h = model.step(char_idx, h)
            # -log softmax(logits)[alvo], calculado à parte para não reusar losses.py
            log_probs = logits - logits.max() - np.log(np.sum(np.exp(logits - logits.max())))
            step_losses.append(-log_probs[target])

        self.assertAlmostEqual(loss, np.mean(step_losses), places=12)
        np.testing.assert_allclose(h_last, h, rtol=0, atol=1e-15)

    def test_h_last_depends_on_h_prev(self):
        model = SingleRNN(vocab_size=7, hidden_size=5)
        inputs, targets = random_sequence(7, 10, seed=6)
        loss_zero, h_from_zero, _ = model.forward(inputs, targets, np.zeros(5))
        loss_ones, h_from_ones, _ = model.forward(inputs, targets, np.full(5, 0.9))
        self.assertFalse(np.allclose(h_from_zero, h_from_ones))
        self.assertNotAlmostEqual(loss_zero, loss_ones)

    def test_forward_does_not_change_h_prev(self):
        model = SingleRNN(vocab_size=7, hidden_size=5)
        inputs, targets = random_sequence(7, 10, seed=7)
        h_prev = np.full(5, 0.5)
        model.forward(inputs, targets, h_prev)
        np.testing.assert_array_equal(h_prev, np.full(5, 0.5))


class TestBackward(unittest.TestCase):
    def test_same_keys_and_shapes_as_params(self):
        model = SingleRNN(vocab_size=7, hidden_size=5)
        inputs, targets = random_sequence(7, 10, seed=8)
        _, _, cache = model.forward(inputs, targets, np.zeros(5))
        grads = model.backward(cache)
        self.assertEqual(set(grads), PARAM_NAMES)
        for name, value in model.params.items():
            self.assertEqual(grads[name].shape, value.shape, name)

    def test_unused_input_rows_get_zero_gradient(self):
        # só as linhas de W_xh dos caracteres que apareceram na entrada recebem gradiente
        model = SingleRNN(vocab_size=7, hidden_size=5)
        inputs = np.array([0, 2, 2, 0])
        targets = np.array([2, 2, 0, 1])
        _, _, cache = model.forward(inputs, targets, np.zeros(5))
        grads = model.backward(cache)
        for row in (1, 3, 4, 5, 6):
            np.testing.assert_array_equal(grads["W_xh"][row], np.zeros(5))
        self.assertTrue(np.any(grads["W_xh"][0] != 0))
        self.assertTrue(np.any(grads["W_xh"][2] != 0))

    def test_output_bias_gradient_matches_mean_loss(self):
        # dL/db_y = média de (probs - one_hot) sobre os T passos; soma 0 entre as V classes
        model = SingleRNN(vocab_size=7, hidden_size=5)
        inputs, targets = random_sequence(7, 10, seed=9)
        _, _, cache = model.forward(inputs, targets, np.zeros(5))
        grads = model.backward(cache)
        expected = (cache["probs"] - np.eye(7)[targets]).mean(axis=0)
        np.testing.assert_allclose(grads["b_y"], expected)
        self.assertAlmostEqual(grads["b_y"].sum(), 0.0, places=15)

    def test_backward_does_not_change_params(self):
        model = SingleRNN(vocab_size=7, hidden_size=5)
        before = {name: value.copy() for name, value in model.params.items()}
        inputs, targets = random_sequence(7, 10, seed=10)
        _, _, cache = model.forward(inputs, targets, np.zeros(5))
        model.backward(cache)
        for name in PARAM_NAMES:
            np.testing.assert_array_equal(model.params[name], before[name])


if __name__ == "__main__":
    unittest.main()
