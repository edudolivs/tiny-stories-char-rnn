"""Testes da BatchedRNN: formas (C17), perda inicial, step e independência das linhas do lote.

O gradcheck das duas classes fica em test_gradcheck.py.
"""

import math
import unittest

import numpy as np

from charrnn.rnn import BatchedRNN, SingleRNN

PARAM_NAMES = {"W_xh", "W_hh", "W_hy", "b_h", "b_y"}


def random_batch(vocab_size, batch_size, seq_length, seed):
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, vocab_size, size=(batch_size, seq_length))
    targets = rng.integers(0, vocab_size, size=(batch_size, seq_length))
    return inputs, targets


class TestForward(unittest.TestCase):
    def test_shapes(self):
        model = BatchedRNN(vocab_size=11, hidden_size=7, seed=1)
        inputs, targets = random_batch(11, batch_size=4, seq_length=6, seed=1)
        loss, h_last, cache = model.forward(inputs, targets, np.zeros((4, 7)))
        self.assertIsInstance(loss, float)
        self.assertEqual(h_last.shape, (4, 7))
        self.assertEqual(cache["hidden_states"].shape, (4, 7, 7))  # (B, T + 1, H)
        self.assertEqual(cache["probs"].shape, (4, 6, 11))  # (B, T, V)
        np.testing.assert_allclose(cache["probs"].sum(axis=-1), 1.0)

    def test_initial_loss_is_close_to_ln_v(self):
        # mesmo critério da fase 2 que a SingleRNN: até 0,15 nat acima de ln(V) (C07, C12)
        for vocab_size, hidden_size in ((37, 128), (63, 256)):
            with self.subTest(vocab_size=vocab_size):
                model = BatchedRNN(vocab_size, hidden_size, seed=1)
                inputs, targets = random_batch(vocab_size, batch_size=32, seq_length=50, seed=2)
                loss, _, _ = model.forward(inputs, targets, np.zeros((32, hidden_size)))
                self.assertAlmostEqual(loss, math.log(vocab_size), delta=0.15)

    def test_same_seed_same_weights_as_single_rnn(self):
        single = SingleRNN(13, 9, seed=5).params
        batched = BatchedRNN(13, 9, seed=5).params
        self.assertEqual(set(batched), PARAM_NAMES)
        for name in PARAM_NAMES:
            np.testing.assert_array_equal(single[name], batched[name])

    def test_each_row_is_an_independent_single_rnn(self):
        # a linha b do lote dá o mesmo h_last que a SingleRNN rodando só a sequência b,
        # e a perda do lote é a média das perdas das linhas (todas têm T caracteres)
        single, batched = SingleRNN(9, 6, seed=3), BatchedRNN(9, 6, seed=3)
        inputs, targets = random_batch(9, batch_size=5, seq_length=8, seed=3)
        h_prev = np.random.default_rng(3).uniform(-0.5, 0.5, size=(5, 6))
        loss, h_last, _ = batched.forward(inputs, targets, h_prev)
        row_losses = []
        for row in range(5):
            row_loss, row_h_last, _ = single.forward(inputs[row], targets[row], h_prev[row])
            row_losses.append(row_loss)
            np.testing.assert_allclose(h_last[row], row_h_last, atol=1e-12)
        self.assertAlmostEqual(loss, float(np.mean(row_losses)), places=12)

    def test_forward_does_not_change_h_prev(self):
        model = BatchedRNN(9, 6, seed=1)
        inputs, targets = random_batch(9, 3, 5, seed=4)
        h_prev = np.full((3, 6), 0.1)
        _, h_last, _ = model.forward(inputs, targets, h_prev)
        np.testing.assert_array_equal(h_prev, np.full((3, 6), 0.1))
        h_last += 1.0  # h_last é uma cópia: mexer nele não muda o cache nem h_prev
        np.testing.assert_array_equal(h_prev, np.full((3, 6), 0.1))

    def test_h_prev_must_have_one_row_per_sequence(self):
        model = BatchedRNN(9, 6, seed=1)
        inputs, targets = random_batch(9, 3, 5, seed=4)
        for shape in ((6,), (1, 6), (3, 5)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                model.forward(inputs, targets, np.zeros(shape))


class TestStep(unittest.TestCase):
    def test_step_by_step_reproduces_forward(self):
        model = BatchedRNN(9, 6, seed=2)
        inputs, targets = random_batch(9, batch_size=3, seq_length=5, seed=5)
        _, h_last, cache = model.forward(inputs, targets, np.zeros((3, 6)))
        h = np.zeros((3, 6))
        for t in range(5):
            logits, h = model.step(inputs[:, t], h)
            self.assertEqual(logits.shape, (3, 9))
            np.testing.assert_allclose(cache["hidden_states"][:, t + 1], h)
        np.testing.assert_allclose(h_last, h)

    def test_step_accepts_a_single_character(self):
        # a amostragem chama step com um índice só e h (H,), nas duas classes
        batched, single = BatchedRNN(9, 6, seed=2), SingleRNN(9, 6, seed=2)
        h = np.random.default_rng(6).uniform(-0.5, 0.5, size=6)
        logits, h_next = batched.step(4, h)
        expected_logits, expected_h = single.step(4, h)
        self.assertEqual(logits.shape, (9,))
        self.assertEqual(h_next.shape, (6,))
        np.testing.assert_allclose(logits, expected_logits)
        np.testing.assert_allclose(h_next, expected_h)


class TestBackward(unittest.TestCase):
    def test_same_keys_and_shapes_as_params(self):
        model = BatchedRNN(10, 6, seed=1)
        inputs, targets = random_batch(10, 4, 5, seed=7)
        _, _, cache = model.forward(inputs, targets, np.zeros((4, 6)))
        grads = model.backward(cache)
        self.assertEqual(list(grads), list(model.params))
        for name, value in model.params.items():
            self.assertEqual(grads[name].shape, value.shape)

    def test_unused_input_rows_get_zero_gradient(self):
        model = BatchedRNN(10, 6, seed=1)
        inputs = np.array([[1, 3, 3], [3, 1, 5]])
        _, _, cache = model.forward(inputs, np.zeros_like(inputs), np.zeros((2, 6)))
        grads = model.backward(cache)
        unused = [row for row in range(10) if row not in (1, 3, 5)]
        np.testing.assert_array_equal(grads["W_xh"][unused], 0.0)

    def test_gradients_are_the_mean_of_the_rows(self):
        # a perda é a média sobre o lote, então o gradiente é a média dos gradientes de cada linha
        single, batched = SingleRNN(8, 5, seed=4), BatchedRNN(8, 5, seed=4)
        inputs, targets = random_batch(8, batch_size=4, seq_length=6, seed=8)
        _, _, cache = batched.forward(inputs, targets, np.zeros((4, 5)))
        grads = batched.backward(cache)
        expected = {name: np.zeros_like(value) for name, value in single.params.items()}
        for row in range(4):
            _, _, row_cache = single.forward(inputs[row], targets[row], np.zeros(5))
            for name, value in single.backward(row_cache).items():
                expected[name] += value / 4
        for name in PARAM_NAMES:
            with self.subTest(param=name):
                np.testing.assert_allclose(grads[name], expected[name], atol=1e-14)

    def test_backward_does_not_change_params(self):
        model = BatchedRNN(8, 5, seed=1)
        before = {name: value.copy() for name, value in model.params.items()}
        inputs, targets = random_batch(8, 3, 4, seed=9)
        _, _, cache = model.forward(inputs, targets, np.zeros((3, 5)))
        model.backward(cache)
        for name in PARAM_NAMES:
            np.testing.assert_array_equal(model.params[name], before[name])


if __name__ == "__main__":
    unittest.main()
