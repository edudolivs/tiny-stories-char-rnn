"""Testes de batches.py: divisão treino/validação e lotes contíguos (fase 1)."""

import unittest

import numpy as np

from charrnn.batches import (
    iterate_batches,
    iterate_eval_chunks,
    num_batches,
    split_into_streams,
    train_val_split,
)
from charrnn.text import Vocabulary


class TestTrainValSplit(unittest.TestCase):
    def test_sizes(self):
        train, val = train_val_split(np.arange(100))
        self.assertEqual(len(train), 90)
        self.assertEqual(len(val), 10)

    def test_validation_is_the_exact_tail(self):
        data = np.arange(50)
        train, val = train_val_split(data, val_fraction=0.2)
        np.testing.assert_array_equal(val, data[-10:])
        np.testing.assert_array_equal(train, data[:-10])

    def test_nothing_lost_or_duplicated(self):
        data = np.arange(1234)
        train, val = train_val_split(data)
        np.testing.assert_array_equal(np.concatenate([train, val]), data)

    def test_size_is_rounded(self):
        # 0,29 × 100 = 28,999… em ponto flutuante; deve dar 29, não 28
        _, val = train_val_split(np.arange(100), val_fraction=0.29)
        self.assertEqual(len(val), 29)

    def test_validation_does_not_depend_on_train_cut(self):
        # contrato "Validação fixa": o --train-chars corta só o treino, depois da divisão
        data = np.arange(1000)
        _, reference_val = train_val_split(data)
        for train_chars in (100, 300, 900):
            with self.subTest(train_chars=train_chars):
                train, val = train_val_split(data)
                train = train[:train_chars]
                np.testing.assert_array_equal(val, reference_val)
                self.assertLess(train.max(), val.min())  # nenhum caractere em comum

    def test_invalid_fraction_raises(self):
        for fraction in (0, 1, -0.1, 1.5):
            with self.subTest(val_fraction=fraction):
                with self.assertRaisesRegex(ValueError, "val_fraction"):
                    train_val_split(np.arange(100), val_fraction=fraction)

    def test_too_short_raises(self):
        with self.assertRaisesRegex(ValueError, "curto demais"):
            train_val_split(np.arange(3))  # 10% de 3 arredonda para 0

    def test_rejects_non_integer_or_2d(self):
        with self.assertRaisesRegex(ValueError, "inteiros"):
            train_val_split(np.linspace(0, 1, 10))
        with self.assertRaisesRegex(ValueError, "1D"):
            train_val_split(np.zeros((2, 5), dtype=np.int64))


class TestIterateBatches(unittest.TestCase):
    def test_shapes_and_dtype(self):
        for inputs, targets in iterate_batches(np.arange(1000), batch_size=4, seq_length=7):
            self.assertEqual(inputs.shape, (4, 7))
            self.assertEqual(targets.shape, (4, 7))
            self.assertTrue(np.issubdtype(inputs.dtype, np.integer))

    def test_target_is_input_shifted_by_one(self):
        # com np.arange, o valor é a posição no texto: alvo = entrada + 1
        for inputs, targets in iterate_batches(np.arange(1000), batch_size=4, seq_length=7):
            np.testing.assert_array_equal(targets, inputs + 1)

    def test_rows_continue_between_batches(self):
        batches = list(iterate_batches(np.arange(1000), batch_size=4, seq_length=7))
        for (inputs, targets), (next_inputs, _) in zip(batches, batches[1:]):
            # o primeiro caractere da linha b no lote k+1 vem logo depois do último do lote k
            np.testing.assert_array_equal(next_inputs[:, 0], inputs[:, -1] + 1)
            np.testing.assert_array_equal(next_inputs[:, 0], targets[:, -1])

    def test_small_example_from_conceitos(self):
        # o exemplo de C04: 10 caracteres, B=2, T=2
        batches = list(iterate_batches(np.arange(10), batch_size=2, seq_length=2))
        self.assertEqual(len(batches), 2)
        np.testing.assert_array_equal(batches[0][0], [[0, 1], [4, 5]])
        np.testing.assert_array_equal(batches[0][1], [[1, 2], [5, 6]])
        np.testing.assert_array_equal(batches[1][0], [[2, 3], [6, 7]])
        np.testing.assert_array_equal(batches[1][1], [[3, 4], [7, 8]])

    def test_small_text_example_from_conceitos(self):
        text = "a big cat."
        vocab = Vocabulary.from_text(text)
        batches = list(iterate_batches(vocab.encode(text), batch_size=2, seq_length=2))
        decoded = [
            ([vocab.decode(row) for row in inputs], [vocab.decode(row) for row in targets])
            for inputs, targets in batches
        ]
        self.assertEqual(decoded[0], (["a ", "g "], [" b", " c"]))
        self.assertEqual(decoded[1], (["bi", "ca"], ["ig", "at"]))

    def test_number_of_batches(self):
        data = np.arange(1000)
        batches = list(iterate_batches(data, batch_size=4, seq_length=7))
        # (1000 - 1) // (4 * 7) = 35
        self.assertEqual(len(batches), 35)
        self.assertEqual(num_batches(len(data), 4, 7), 35)

    def test_remainder_is_discarded(self):
        # 35 lotes usam 4 × 245 = 980 entradas e o alvo 980; sobram 981..999
        batches = list(iterate_batches(np.arange(1000), batch_size=4, seq_length=7))
        all_inputs = np.concatenate([inputs.ravel() for inputs, _ in batches])
        all_targets = np.concatenate([targets.ravel() for _, targets in batches])
        np.testing.assert_array_equal(np.sort(all_inputs), np.arange(980))
        self.assertEqual(all_targets.max(), 980)

    def test_streams_are_contiguous_and_adjacent(self):
        input_streams, target_streams = split_into_streams(np.arange(1000), 4, 7)
        self.assertEqual(input_streams.shape, (4, 245))
        # cada linha é um trecho seguido, e a linha b+1 começa onde a linha b termina
        np.testing.assert_array_equal(input_streams, np.arange(980).reshape(4, 245))
        np.testing.assert_array_equal(target_streams, input_streams + 1)

    def test_batch_size_one(self):
        batches = list(iterate_batches(np.arange(101), batch_size=1, seq_length=10))
        self.assertEqual(len(batches), 10)
        inputs, targets = batches[3]
        self.assertEqual(inputs.shape, (1, 10))
        # a SingleRNN usa a linha 0, de forma (T,)
        np.testing.assert_array_equal(inputs[0], np.arange(30, 40))
        np.testing.assert_array_equal(targets[0], np.arange(31, 41))

    def test_exactly_one_batch(self):
        # um lote precisa de B*T + 1 caracteres
        self.assertEqual(len(list(iterate_batches(np.arange(13), 3, 4))), 1)

    def test_too_short_raises_on_call(self):
        # o erro aparece já na chamada, sem precisar consumir o gerador
        with self.assertRaisesRegex(ValueError, "precisa de 13"):
            iterate_batches(np.arange(12), batch_size=3, seq_length=4)

    def test_invalid_sizes_raise(self):
        with self.assertRaisesRegex(ValueError, ">= 1"):
            iterate_batches(np.arange(100), batch_size=0, seq_length=4)

    def test_num_batches_of_tiny_input(self):
        self.assertEqual(num_batches(0, 2, 3), 0)
        self.assertEqual(num_batches(6, 2, 3), 0)
        self.assertEqual(num_batches(7, 2, 3), 1)

    def test_rows_reconstruct_contiguous_text(self):
        text = (
            "alice was beginning to get very tired of sitting by her sister on the bank, "
            "and of having nothing to do: once or twice she had peeped into the book.\n"
        )
        vocab = Vocabulary.from_text(text)
        data = vocab.encode(text)
        batches = list(iterate_batches(data, batch_size=3, seq_length=8))
        for row in range(3):
            with self.subTest(row=row):
                row_text = "".join(vocab.decode(inputs[row]) for inputs, _ in batches)
                start = text.find(row_text)
                self.assertNotEqual(start, -1)  # é um trecho seguido do original
                self.assertEqual(start, row * len(row_text))  # e as linhas vêm em ordem
                row_targets = "".join(vocab.decode(targets[row]) for _, targets in batches)
                self.assertEqual(row_targets, text[start + 1:start + 1 + len(row_text)])



class TestIterateEvalChunks(unittest.TestCase):
    def test_streams_cover_the_segment_with_a_short_last_chunk(self):
        # 27 alvos, até 3 fluxos, pedaços de 4: fluxos de 9, pedaços de 4, 4 e 1
        data = np.arange(28)
        chunks = list(iterate_eval_chunks(data, max_streams=3, chunk_length=4))
        self.assertEqual([inputs.shape for inputs, _ in chunks], [(3, 4), (3, 4), (3, 1)])
        inputs = np.concatenate([chunk[0] for chunk in chunks], axis=1)
        targets = np.concatenate([chunk[1] for chunk in chunks], axis=1)
        np.testing.assert_array_equal(inputs, np.arange(27).reshape(3, 9))
        np.testing.assert_array_equal(targets, inputs + 1)

    def test_less_than_one_char_per_stream_is_left_out(self):
        chunks = list(iterate_eval_chunks(np.arange(30), max_streams=3, chunk_length=4))
        self.assertEqual(sum(targets.size for _, targets in chunks), 27)

    def test_short_segment_uses_fewer_streams(self):
        # 350 alvos com os padrões (32 fluxos, pedaços de 100): 3 fluxos de 116
        chunks = list(iterate_eval_chunks(np.arange(351)))
        self.assertEqual([inputs.shape for inputs, _ in chunks], [(3, 100), (3, 16)])

    def test_segment_shorter_than_a_chunk_is_one_stream(self):
        chunks = list(iterate_eval_chunks(np.arange(12)))
        self.assertEqual(len(chunks), 1)
        np.testing.assert_array_equal(chunks[0][1], np.arange(1, 12)[np.newaxis])

    def test_invalid_arguments_raise_on_call(self):
        with self.assertRaises(ValueError):
            iterate_eval_chunks(np.arange(1))
        with self.assertRaises(ValueError):
            iterate_eval_chunks(np.arange(10), max_streams=0)


if __name__ == "__main__":
    unittest.main()
