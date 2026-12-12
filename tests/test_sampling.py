"""Testes de sampling.py: temperatura (C16), prime, seed e as duas classes de RNN."""

import unittest

import numpy as np

from charrnn import rnn
from charrnn.rnn import SingleRNN
from charrnn.sampling import apply_temperature, sample, start_indices
from charrnn.text import Vocabulary


def entropy_bits(probs):
    return float(-(probs * np.log2(probs)).sum())


class TestTemperature(unittest.TestCase):
    def test_temperature_one_is_the_softmax(self):
        logits = np.array([2.0, 1.0, 0.0])
        np.testing.assert_allclose(apply_temperature(logits, 1.0), np.exp(logits) / np.exp(logits).sum())

    def test_low_temperature_concentrates_and_high_spreads(self):
        logits = np.array([2.0, 1.0, 0.0])
        entropies = [entropy_bits(apply_temperature(logits, t)) for t in (0.25, 0.5, 1.0, 2.0, 10.0)]
        self.assertEqual(entropies, sorted(entropies))
        self.assertGreater(apply_temperature(logits, 0.25)[0], 0.98)  # quase o argmax
        np.testing.assert_allclose(apply_temperature(logits, 1000.0), 1 / 3, atol=1e-3)  # quase uniforme

    def test_order_of_the_characters_does_not_change(self):
        logits = np.array([0.3, -1.0, 2.5, 0.0])
        for temperature in (0.5, 1.0, 1.5):
            probs = apply_temperature(logits, temperature)
            np.testing.assert_array_equal(np.argsort(probs), np.argsort(logits))

    def test_large_logits_stay_finite(self):
        # dividir por τ pequeno multiplica os logits; a softmax estável (C06) aguenta
        probs = apply_temperature(np.array([50.0, 49.0, 0.0]), 0.01)
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertAlmostEqual(probs.sum(), 1.0)

    def test_temperature_must_be_positive(self):
        for temperature in (0.0, -1.0):
            with self.assertRaises(ValueError):
                apply_temperature(np.zeros(3), temperature)


class TestSample(unittest.TestCase):
    def setUp(self):
        self.vocab = Vocabulary.from_text("abc de\n")
        self.model = SingleRNN(self.vocab.size, 6, seed=1)

    def test_length_and_alphabet(self):
        text = sample(self.model, self.vocab, 200, seed=1)
        self.assertEqual(len(text), 200)
        self.assertLessEqual(set(text), set(self.vocab.chars))

    def test_same_seed_same_text(self):
        first = sample(self.model, self.vocab, 100, temperature=0.8, prime="ab", seed=7)
        self.assertEqual(sample(self.model, self.vocab, 100, temperature=0.8, prime="ab", seed=7), first)
        self.assertNotEqual(sample(self.model, self.vocab, 100, temperature=0.8, prime="ab", seed=8), first)

    def test_returns_only_the_generated_text(self):
        self.assertEqual(sample(self.model, self.vocab, 0, prime="abc"), "")
        self.assertEqual(len(sample(self.model, self.vocab, 5, prime="abc de", seed=1)), 5)

    def test_prime_changes_the_continuation(self):
        # o prime passa pelo modelo: com a mesma seed, outro prime dá outro texto
        without = sample(self.model, self.vocab, 100, seed=3)
        self.assertNotEqual(sample(self.model, self.vocab, 100, prime="dd", seed=3), without)

    def test_unknown_prime_character_is_an_error(self):
        with self.assertRaises(ValueError):
            sample(self.model, self.vocab, 10, prime="xyz")

    def test_negative_length_is_an_error(self):
        with self.assertRaises(ValueError):
            sample(self.model, self.vocab, -1)

    def test_default_start_is_a_newline(self):
        np.testing.assert_array_equal(start_indices(self.vocab, ""), self.vocab.encode("\n"))
        np.testing.assert_array_equal(start_indices(Vocabulary.from_text("ab"), ""), [0])

    def test_follows_the_model_probabilities(self):
        # modelo que sempre dá 70% para "a" e 30% para "b", não importa a entrada
        vocab = Vocabulary.from_text("ab")
        model = SingleRNN(2, 3, seed=1)
        model.params["W_hy"][:] = 0.0
        model.params["b_y"][:] = np.log([0.7, 0.3])
        text = sample(model, vocab, 20_000, seed=1)
        self.assertAlmostEqual(text.count("a") / len(text), 0.7, delta=0.01)
        # τ = 0,5 eleva as probabilidades ao quadrado: 0,49 / (0,49 + 0,09) ≈ 0,845
        cold = sample(model, vocab, 20_000, temperature=0.5, seed=1)
        self.assertAlmostEqual(cold.count("a") / len(cold), 0.49 / 0.58, delta=0.01)

    def test_does_not_change_the_model(self):
        before = {name: value.copy() for name, value in self.model.params.items()}
        sample(self.model, self.vocab, 50, prime="abc", seed=1)
        for name, value in self.model.params.items():
            np.testing.assert_array_equal(value, before[name])

    @unittest.skipUnless(hasattr(rnn, "BatchedRNN"), "a BatchedRNN ainda não está na main")
    def test_batched_rnn_samples_the_same_text(self):
        # mesma seed de pesos e de sorteio: as duas classes geram o mesmo texto
        batched = rnn.BatchedRNN(self.vocab.size, 6, seed=1)
        expected = sample(self.model, self.vocab, 100, prime="ab", seed=2)
        self.assertEqual(sample(batched, self.vocab, 100, prime="ab", seed=2), expected)


if __name__ == "__main__":
    unittest.main()
