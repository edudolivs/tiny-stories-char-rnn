"""Equivalência SingleRNN × BatchedRNN com lote de tamanho 1 (critério da fase 3).

Com os mesmos pesos (mesma seed), a BatchedRNN com B = 1 tem que dar a mesma perda,
o mesmo estado final e os mesmos gradientes que a SingleRNN. As contas são as mesmas;
só muda a ordem das somas, então as diferenças ficam no nível do arredondamento.
"""

import unittest

import numpy as np

from charrnn.optim import Adam, clip_gradients
from charrnn.rnn import BatchedRNN, SingleRNN

# tolerâncias de arredondamento em float64: as somas são feitas em outra ordem
LOSS_RTOL = 1e-12
ARRAY_RTOL = 1e-10
ARRAY_ATOL = 1e-15

CASES = (
    # (vocab_size, hidden_size, seq_length, seed)
    (5, 4, 7, 1),
    (37, 32, 50, 2),
    (63, 64, 25, 3),
)


def sequence_with_repeats(vocab_size, seq_length, seed):
    """Entradas e alvos aleatórios, com o caractere 0 repetido de propósito (caso do np.add.at)."""
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, vocab_size, size=seq_length)
    inputs[::3] = 0
    targets = rng.integers(0, vocab_size, size=seq_length)
    return inputs, targets


def both_models(vocab_size, hidden_size, seed):
    return SingleRNN(vocab_size, hidden_size, seed=seed), BatchedRNN(vocab_size, hidden_size, seed=seed)


class TestForwardAndBackward(unittest.TestCase):
    def test_same_loss_hidden_state_and_gradients(self):
        for vocab_size, hidden_size, seq_length, seed in CASES:
            with self.subTest(V=vocab_size, H=hidden_size, T=seq_length, seed=seed):
                single, batched = both_models(vocab_size, hidden_size, seed)
                inputs, targets = sequence_with_repeats(vocab_size, seq_length, seed)
                h_prev = np.random.default_rng(seed + 100).uniform(-0.5, 0.5, size=hidden_size)

                single_loss, single_h, single_cache = single.forward(inputs, targets, h_prev)
                batched_loss, batched_h, batched_cache = batched.forward(
                    inputs[np.newaxis], targets[np.newaxis], h_prev[np.newaxis]
                )
                self.assertAlmostEqual(batched_loss, single_loss, delta=LOSS_RTOL * single_loss)
                np.testing.assert_allclose(batched_h[0], single_h, rtol=ARRAY_RTOL, atol=ARRAY_ATOL)

                single_grads = single.backward(single_cache)
                batched_grads = batched.backward(batched_cache)
                self.assertEqual(set(batched_grads), set(single_grads))
                for name in single_grads:
                    np.testing.assert_allclose(
                        batched_grads[name], single_grads[name],
                        rtol=ARRAY_RTOL, atol=ARRAY_ATOL, err_msg=name,
                    )

    def test_same_step(self):
        single, batched = both_models(11, 8, seed=4)
        h = np.random.default_rng(4).uniform(-0.5, 0.5, size=8)
        single_logits, single_h = single.step(3, h)
        batched_logits, batched_h = batched.step(np.array([3]), h[np.newaxis])
        np.testing.assert_allclose(batched_logits[0], single_logits, rtol=ARRAY_RTOL, atol=ARRAY_ATOL)
        np.testing.assert_allclose(batched_h[0], single_h, rtol=ARRAY_RTOL, atol=ARRAY_ATOL)


class TestTraining(unittest.TestCase):
    def test_same_weights_after_training_steps(self):
        # o que o train.py faz em cada passo: forward, backward, clipping, Adam, estado levado adiante
        vocab_size, hidden_size, seq_length = 13, 16, 10
        single, batched = both_models(vocab_size, hidden_size, seed=7)
        single_optimizer, batched_optimizer = Adam(0.01), Adam(0.01)
        text = np.random.default_rng(7).integers(0, vocab_size, size=20 * seq_length + 1)
        single_h = np.zeros(hidden_size)
        batched_h = np.zeros((1, hidden_size))

        for start in range(0, 20 * seq_length, seq_length):
            inputs = text[start:start + seq_length]
            targets = text[start + 1:start + seq_length + 1]

            single_loss, single_h, cache = single.forward(inputs, targets, single_h)
            grads = single.backward(cache)
            clip_gradients(grads, 1.0)  # clip baixo, para o corte acontecer de fato
            single_optimizer.update(single.params, grads)

            batched_loss, batched_h, cache = batched.forward(inputs[np.newaxis], targets[np.newaxis], batched_h)
            grads = batched.backward(cache)
            clip_gradients(grads, 1.0)
            batched_optimizer.update(batched.params, grads)

            self.assertAlmostEqual(batched_loss, single_loss, delta=1e-9 * single_loss)

        for name in single.params:
            np.testing.assert_allclose(
                batched.params[name], single.params[name], rtol=1e-8, atol=1e-12, err_msg=name
            )


if __name__ == "__main__":
    unittest.main()
