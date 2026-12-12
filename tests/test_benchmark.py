"""Testes do scripts/benchmark.py: o passo medido é o do treino, a ordem, a conta de caracteres/s, a saída."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from charrnn.rnn import BatchedRNN, SingleRNN
from scripts.benchmark import (
    COLUMNS,
    benchmark,
    configurations,
    effective_chars_per_s,
    format_number,
    main,
    make_training_step,
    measure,
    measure_evaluation,
    parse_args,
)


class FakeClock:
    """Relógio que anda 0,5 s a cada leitura."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.5
        return self.now


def tiny_args(*extra):
    return parse_args(["--hidden-sizes", "4", "8", "--batch-sizes", "1", "3", "--vocab-sizes", "5",
                       "--seq-length", "6", "--seconds", "0.01", "--warmup-steps", "1",
                       "--eval-chars", "50", *extra])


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

    def test_evaluation_time(self):
        self.assertEqual(measure_evaluation(4, 5, eval_chars=50, seed=1, clock=FakeClock()), 0.5)
        self.assertEqual(measure_evaluation(4, 5, eval_chars=0, seed=1), 0.0)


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
    def test_vocab_is_the_innermost_loop(self):
        args = parse_args(["--hidden-sizes", "4", "8", "--batch-sizes", "1", "3", "--vocab-sizes", "5", "7"])
        self.assertEqual(configurations(args)[:4], [(4, 1, 5), (4, 1, 7), (8, 1, 5), (8, 1, 7)])

    def test_defaults_follow_train_py(self):
        args = parse_args([])
        self.assertEqual((args.seq_length, args.eval_every, args.eval_chars, args.clip), (50, 500, 200_000, 5.0))

    def test_one_row_per_configuration(self):
        rows = benchmark(tiny_args())
        self.assertEqual([(r["hidden_size"], r["batch_size"]) for r in rows], [(4, 1), (8, 1), (4, 3), (8, 3)])
        for row in rows:
            self.assertEqual(set(row), set(COLUMNS))
            self.assertGreater(row["chars_per_s"], row["effective_chars_per_s"])
            expected = row["steps"] * row["batch_size"] * row["seq_length"] / row["seconds"]
            self.assertAlmostEqual(row["chars_per_s"], expected)

    def test_two_passes_with_a_fake_clock(self):
        # cada passada mede 0,5 s (metade de --seconds): 1 passo de 0,5 s, duas vezes
        args = parse_args(["--hidden-sizes", "4", "--batch-sizes", "2", "--vocab-sizes", "5",
                           "--seq-length", "10", "--seconds", "1.0", "--warmup-steps", "0",
                           "--eval-every", "4", "--eval-chars", "30"])
        [row] = benchmark(args, clock=FakeClock())
        self.assertEqual((row["steps"], row["seconds"]), (2, 1.0))
        self.assertEqual(row["chars_per_s"], 2 * 2 * 10 / 1.0)
        self.assertEqual(row["pass_spread"], 0.0)
        # 4 passos de 0,5 s (80 caracteres) e uma avaliação de 0,5 s: 80 / 2,5
        self.assertEqual(row["eval_seconds"], 0.5)
        self.assertAlmostEqual(row["effective_chars_per_s"], 80 / 2.5)

    def test_effective_speed_counts_the_evaluations(self):
        self.assertEqual(effective_chars_per_s(100, 0.1, eval_every=10, eval_seconds=0.0), 1000)
        self.assertEqual(effective_chars_per_s(100, 0.1, eval_every=10, eval_seconds=1.0), 500)

    def test_numbers_in_the_report_format(self):
        self.assertEqual(format_number(28305.4), "28.305")
        self.assertEqual(format_number(1.84, 1), "1,8")
        self.assertEqual(format_number(1234567.891, 2), "1.234.567,89")

    def test_main_prints_the_table_and_writes_csv_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "relatorio" / "E01-benchmark.csv"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--hidden-sizes", "4", "--batch-sizes", "1", "--vocab-sizes", "5", "7",
                      "--seq-length", "6", "--seconds", "0.01", "--eval-chars", "50", "--out", str(out)])
            text = output.getvalue()
            self.assertIn("Máquina:", text)
            self.assertIn("| H | B | V | caracteres/s de treino", text)
            self.assertEqual(sum(line.startswith("| 4 | 1 |") for line in text.splitlines()), 2)
            with out.open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["vocab_size"] for row in rows], ["5", "7"])
            self.assertEqual(list(rows[0]), list(COLUMNS))
            metadata = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            for key in ("machine", "git_commit", "python_version", "numpy_version", "seconds", "eval_chars"):
                self.assertIn(key, metadata)

    def test_invalid_arguments(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["--seconds", "0"], ["--hidden-sizes", "0"], ["--warmup-steps", "-1"],
                         ["--eval-chars", "-1"]):
                with self.assertRaises(SystemExit):
                    parse_args(argv)


if __name__ == "__main__":
    unittest.main()
