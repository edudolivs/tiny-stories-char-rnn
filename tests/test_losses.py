"""Testes de losses.py: softmax estável, entropia cruzada, perplexidade e bits por caractere."""

import math
import unittest

import numpy as np

from charrnn.losses import (
    bits_per_char,
    cross_entropy,
    cross_entropy_grad_logits,
    perplexity,
    softmax,
)

# exemplo de CONCEITOS.md (C06/C07): logits [2, 1, 0.1]
EXAMPLE_LOGITS = np.array([2.0, 1.0, 0.1])
EXAMPLE_PROBS = np.array([0.65900114, 0.24243297, 0.09856589])


class TestSoftmax(unittest.TestCase):
    def test_hand_computed_values(self):
        np.testing.assert_allclose(softmax(EXAMPLE_LOGITS), EXAMPLE_PROBS, rtol=1e-7)

    def test_sums_to_one(self):
        rng = np.random.default_rng(1)
        probs = softmax(rng.normal(size=(4, 7, 37)))
        np.testing.assert_allclose(probs.sum(axis=-1), np.ones((4, 7)))
        self.assertTrue(np.all(probs > 0))

    def test_huge_logits_do_not_overflow(self):
        # sem subtrair o máximo, exp(1000) = inf e o resultado seria nan
        probs = softmax(EXAMPLE_LOGITS + 1000.0)
        self.assertTrue(np.all(np.isfinite(probs)))
        np.testing.assert_allclose(probs, EXAMPLE_PROBS, rtol=1e-7)

    def test_huge_negative_logits_do_not_underflow_to_nan(self):
        # sem subtrair o máximo, todas as exp viram 0 e a divisão dá 0/0
        probs = softmax(EXAMPLE_LOGITS - 1000.0)
        np.testing.assert_allclose(probs, EXAMPLE_PROBS, rtol=1e-7)

    def test_adding_a_constant_changes_nothing(self):
        rng = np.random.default_rng(2)
        logits = rng.normal(size=(5, 37))
        np.testing.assert_allclose(softmax(logits + 3.7), softmax(logits))

    def test_each_row_is_independent(self):
        # (B, T, V): cada caractere tem a sua distribuição
        logits = np.stack([EXAMPLE_LOGITS, np.zeros(3)])[np.newaxis]  # (1, 2, 3)
        probs = softmax(logits)
        self.assertEqual(probs.shape, (1, 2, 3))
        np.testing.assert_allclose(probs[0, 0], EXAMPLE_PROBS, rtol=1e-7)
        np.testing.assert_allclose(probs[0, 1], np.full(3, 1 / 3))


class TestCrossEntropy(unittest.TestCase):
    def test_hand_computed_value(self):
        # alvo = índice 0 → -ln 0,659 = 0,417
        self.assertAlmostEqual(cross_entropy(EXAMPLE_PROBS, 0), 0.41703002, places=7)
        # média de dois caracteres: alvos 0 e 2 → (0,417 + 2,317) / 2
        probs = np.stack([EXAMPLE_PROBS, EXAMPLE_PROBS])
        self.assertAlmostEqual(cross_entropy(probs, [0, 2]), (0.41703002 + 2.31703002) / 2, places=7)

    def test_uniform_distribution_gives_ln_v(self):
        for vocab_size in (27, 37, 63):
            with self.subTest(V=vocab_size):
                probs = softmax(np.zeros((10, vocab_size)))
                targets = np.arange(10) % vocab_size
                self.assertAlmostEqual(cross_entropy(probs, targets), math.log(vocab_size))

    def test_perfect_prediction_gives_zero(self):
        probs = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertEqual(cross_entropy(probs, [1, 0]), 0.0)

    def test_is_a_mean_not_a_sum(self):
        # repetir a mesma sequência não muda a perda média
        probs = softmax(np.random.default_rng(3).normal(size=(6, 5)))
        targets = np.array([0, 1, 2, 3, 4, 0])
        twice_probs = np.concatenate([probs, probs])
        twice_targets = np.concatenate([targets, targets])
        self.assertAlmostEqual(cross_entropy(twice_probs, twice_targets), cross_entropy(probs, targets))

    def test_batch_shapes(self):
        # (B, T, V) com alvos (B, T) dá a média sobre os B × T caracteres
        rng = np.random.default_rng(4)
        probs = softmax(rng.normal(size=(3, 4, 6)))
        targets = rng.integers(0, 6, size=(3, 4))
        flat = cross_entropy(probs.reshape(12, 6), targets.reshape(12))
        self.assertAlmostEqual(cross_entropy(probs, targets), flat)
        self.assertIsInstance(cross_entropy(probs, targets), float)


class TestCrossEntropyGradLogits(unittest.TestCase):
    def test_hand_computed_value(self):
        # um caractere, alvo 0: probs - one_hot = [0,659 - 1; 0,242; 0,099]
        grad = cross_entropy_grad_logits(EXAMPLE_PROBS, 0)
        np.testing.assert_allclose(grad, EXAMPLE_PROBS - np.array([1.0, 0.0, 0.0]))

    def test_divides_by_number_of_chars(self):
        probs = np.stack([EXAMPLE_PROBS, EXAMPLE_PROBS])
        grad = cross_entropy_grad_logits(probs, [0, 2])
        expected = (probs - np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])) / 2
        np.testing.assert_allclose(grad, expected)

    def test_shape_and_rows_sum_to_zero(self):
        rng = np.random.default_rng(5)
        probs = softmax(rng.normal(size=(3, 4, 6)))
        targets = rng.integers(0, 6, size=(3, 4))
        grad = cross_entropy_grad_logits(probs, targets)
        self.assertEqual(grad.shape, (3, 4, 6))
        # somar uma constante aos logits não muda a perda, então o gradiente soma 0
        np.testing.assert_allclose(grad.sum(axis=-1), np.zeros((3, 4)), atol=1e-15)


class TestMetrics(unittest.TestCase):
    def test_perplexity_of_uniform_is_v(self):
        self.assertAlmostEqual(perplexity(math.log(37)), 37.0)
        self.assertEqual(perplexity(0.0), 1.0)

    def test_bits_per_char(self):
        self.assertAlmostEqual(bits_per_char(math.log(2)), 1.0)
        # uniforme sobre 37 símbolos: log2(37) ≈ 5,21 bits
        self.assertAlmostEqual(bits_per_char(math.log(37)), math.log2(37))
        self.assertAlmostEqual(bits_per_char(math.log(37)), 5.2094534, places=6)


if __name__ == "__main__":
    unittest.main()
