"""Testes do scripts/benchmark.py: o passo medido é o do treino, a conta de caracteres/s, a saída."""

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from charrnn.rnn import BatchedRNN, SingleRNN
from scripts.benchmark import COLUMNS, benchmark, main, make_training_step, measure, parse_args


class FakeClock:
    """Relógio que anda 0,5 s a cada leitura."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.5
        return self.now


def tiny_args(*extra):
    return parse_args(["--hidden-sizes", "4", "8", "--batch-sizes", "1", "3", "--vocab-sizes", "5",
                       "--seq-length", "6", "--seconds", "0.01", "--warmup-steps", "1", *extra])


class TestMeasure(unittest.TestCase):
    def test_counts_steps_until_the_time_is_up(self):
        calls = []
        steps, seconds = measure(lambda: calls.append(1), seconds=2.0, warmup_steps=2, clock=FakeClock())
        # aquecimento fora da conta; cada passo lê o relógio uma vez e ele anda 0,5 s
        self.assertEqual((steps, seconds), (4, 2.0))
        self.assertEqual(len(calls), 6)

    def test_at_least_one_step(self):
        steps, _ = measure(lambda: None, seconds=1e-9, warmup_steps=0)
        self.assertEqual(steps, 1)


class TestTrainingStep(unittest.TestCase):
    def test_same_model_choice_as_train_py(self):
        for batch_size, model_class in ((1, SingleRNN), (4, BatchedRNN)):
            step = make_training_step(hidden_size=8, batch_size=batch_size, vocab_size=5,
                                      seq_length=6, clip=5.0, seed=1)
            self.assertIsInstance(step.model, model_class)

    def test_each_step_updates_the_weights(self):
        for batch_size in (1, 4):
            step = make_training_step(hidden_size=8, batch_size=batch_size, vocab_size=5,
                                      seq_length=6, clip=5.0, seed=1)
            before = {name: value.copy() for name, value in step.model.params.items()}
            step()
            for name, value in step.model.params.items():
                self.assertFalse(np.array_equal(value, before[name]), name)


class TestBenchmark(unittest.TestCase):
    def test_one_row_per_configuration(self):
        rows = benchmark(tiny_args())
        self.assertEqual([(r["hidden_size"], r["batch_size"]) for r in rows], [(4, 1), (8, 1), (4, 3), (8, 3)])
        for row in rows:
            self.assertEqual(set(row), set(COLUMNS))
            self.assertGreater(row["chars_per_s"], 0)
            expected = row["steps"] * row["batch_size"] * row["seq_length"] / row["seconds"]
            self.assertAlmostEqual(row["chars_per_s"], expected)

    def test_chars_per_second_with_a_fake_clock(self):
        args = parse_args(["--hidden-sizes", "4", "--batch-sizes", "2", "--vocab-sizes", "5",
                           "--seq-length", "10", "--seconds", "1.0", "--warmup-steps", "0"])
        [row] = benchmark(args, clock=FakeClock())
        self.assertEqual((row["steps"], row["seconds"]), (2, 1.0))
        self.assertEqual(row["chars_per_s"], 2 * 2 * 10 / 1.0)

    def test_main_prints_the_table_and_writes_the_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "relatorio" / "E01-benchmark.csv"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--hidden-sizes", "4", "--batch-sizes", "1", "--vocab-sizes", "5", "7",
                      "--seq-length", "6", "--seconds", "0.01", "--out", str(out)])
            text = output.getvalue()
            self.assertIn("Máquina:", text)
            self.assertIn("| H | B | V | caracteres/s", text)
            self.assertEqual(sum(line.startswith("| 4 | 1 |") for line in text.splitlines()), 2)
            with out.open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["vocab_size"] for row in rows], ["5", "7"])
            self.assertEqual(list(rows[0]), list(COLUMNS))

    def test_invalid_arguments(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["--seconds", "0"], ["--hidden-sizes", "0"], ["--warmup-steps", "-1"]):
                with self.assertRaises(SystemExit):
                    parse_args(argv)


if __name__ == "__main__":
    unittest.main()
