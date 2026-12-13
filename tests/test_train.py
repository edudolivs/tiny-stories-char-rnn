"""Testes do scripts/train.py: argumentos, dados, avaliação, loop e pasta do run."""

import contextlib
import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from charrnn.batches import train_val_split
from charrnn.checkpoint import load_checkpoint
from charrnn.optim import SGD, Adam
from charrnn.rnn import BatchedRNN, SingleRNN
from scripts.report import load_group
from scripts.train import (
    ModelRunner,
    RunWriter,
    evaluate_loss,
    load_data,
    main,
    make_evaluator,
    make_model,
    parse_args,
    train_loop,
)

TINY_TEXT = "the quick brown fox jumps over the lazy dog.\n" * 8

# chaves do config.json e do summary.json, como no contrato "Pasta do run" do CLAUDE.md
CONFIG_KEYS = {
    "run_name", "data", "train_chars", "hidden_size", "seq_length", "batch_size", "optimizer",
    "learning_rate", "clip", "eval_every", "eval_chars", "sample_every", "max_minutes",
    "max_steps", "seed", "git_commit", "vocab_size", "num_params", "num_train_chars",
    "num_val_chars", "machine", "python_version", "numpy_version",
}
SUMMARY_KEYS = {
    "best_val_loss", "best_step", "best_elapsed_s", "steps", "elapsed_s", "chars_seen",
    "epochs", "mean_chars_per_s", "stop_reason",
}
LOG_HEADER = ["step", "elapsed_s", "chars_seen", "epoch", "train_loss", "val_loss", "chars_per_s"]


def quiet(function, *args, **kwargs):
    """Roda sem imprimir o progresso."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def read_log(run_dir):
    with (Path(run_dir) / "log.csv").open() as log_file:
        return list(csv.reader(log_file))


class FakeModel:
    """Modelo de mentira com lotes: conta chamadas e pode divergir ou ser interrompido.

    O estado oculto devolvido é h_prev + 1, para os testes verem o estado ser levado adiante.
    """

    hidden_size = 3

    def __init__(self, batch_size, nan_at=None, interrupt_at=None):
        self.batch_size = batch_size
        self.params = {"w": np.zeros(2)}
        self.train_calls = 0
        self.hidden_seen = []  # h_prev recebido em cada passo de treino (linha 0, coluna 0)
        self.nan_at = nan_at
        self.interrupt_at = interrupt_at

    def forward(self, inputs, targets, h_prev):
        # só o treino chama este forward; a avaliação usa o FakeEvaluator
        self.train_calls += 1
        if self.train_calls == self.interrupt_at:
            raise KeyboardInterrupt
        self.hidden_seen.append(float(h_prev[0, 0]))
        loss = math.nan if self.train_calls == self.nan_at else 1.0 / self.train_calls
        return loss, h_prev + 1, None

    def backward(self, cache):
        return {"w": np.ones(2)}


class FakeEvaluator:
    """Avaliador de mentira: perda de validação sempre 1,0."""

    hidden_size = 3

    def forward(self, inputs, targets, h_prev):
        return 1.0, h_prev + 1, None


class TrainLoopTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def make_args(self, *extra):
        return parse_args(["--run-name", "teste", "--optimizer", "sgd", "--learning-rate", "0.1",
                           "--batch-size", "2", "--seq-length", "5", "--eval-every", "2",
                           "--eval-chars", "10", *extra])

    def run_fake(self, model, args, data_length=101, **kwargs):
        """Loop de treino com o modelo de mentira; 101 caracteres, B=2, T=5 dão 10 lotes por passada."""
        data = np.arange(data_length) % 7
        writer = RunWriter(self.root / "run")
        kwargs.setdefault("evaluator", FakeEvaluator())
        summary = quiet(train_loop, ModelRunner(model, args.batch_size), SGD(0.1),
                        data, np.arange(30) % 7, args, writer, **kwargs)
        return summary, read_log(self.root / "run")


class TestArguments(unittest.TestCase):
    def test_defaults_follow_the_base_configuration(self):
        args = parse_args(["--run-name", "E04-h512-s1"])
        self.assertEqual(args.data, "data/processed/tinystories.txt")
        self.assertEqual((args.hidden_size, args.seq_length, args.batch_size), (512, 50, 32))
        self.assertEqual((args.optimizer, args.learning_rate, args.clip), ("adam", 0.0005, 5.0))
        self.assertEqual((args.eval_every, args.eval_chars, args.sample_every), (500, 200_000, 1000))
        self.assertEqual((args.max_minutes, args.max_steps, args.seed), (20.0, None, 1))

    def test_adagrad_default_learning_rate(self):
        args = parse_args(["--run-name", "x", "--optimizer", "adagrad"])
        self.assertEqual(args.learning_rate, 0.1)

    def test_sgd_needs_learning_rate(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--run-name", "x", "--optimizer", "sgd"])

    def test_sizes_must_be_positive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--run-name", "x", "--seq-length", "0"])


class TestData(unittest.TestCase):
    def test_validation_does_not_change_with_train_chars(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "texto.txt"
            path.write_text(TINY_TEXT, encoding="utf-8")
            vocab, train_full, val_full = load_data(path, None)
            _, train_cut, val_cut = load_data(path, 100)
        self.assertEqual(len(train_cut), 100)
        np.testing.assert_array_equal(train_cut, train_full[:100])
        np.testing.assert_array_equal(val_cut, val_full)
        self.assertEqual(vocab.decode(np.concatenate([train_full, val_full])), TINY_TEXT)


class TestModel(unittest.TestCase):
    def test_batch_size_one_is_single_rnn(self):
        self.assertIsInstance(make_model(10, 8, 1, seed=1), SingleRNN)

    def test_larger_batches_use_batched_rnn(self):
        self.assertIsInstance(make_model(10, 8, 32, seed=1), BatchedRNN)

    def test_single_rnn_runner_uses_row_zero(self):
        model = SingleRNN(5, 4, seed=1)
        runner = ModelRunner(model, batch_size=1)
        inputs = np.array([[0, 1, 2, 3]])
        targets = np.array([[1, 2, 3, 4]])
        hidden = runner.zero_hidden()
        self.assertEqual(hidden.shape, (4,))
        loss, last_hidden, _ = runner.train_forward(inputs, targets, hidden)
        expected_loss, expected_hidden, _ = model.forward(inputs[0], targets[0], hidden)
        self.assertEqual(loss, expected_loss)
        np.testing.assert_array_equal(last_hidden, expected_hidden)


class TestEvaluateLoss(unittest.TestCase):
    def assert_mean_of_streams(self, model, segment, loss, num_streams, stream_length):
        """Confere que loss é a média de num_streams forwards contíguos, cada um do estado zero."""
        stream_losses = [
            model.forward(segment[b * stream_length:(b + 1) * stream_length],
                          segment[b * stream_length + 1:(b + 1) * stream_length + 1],
                          np.zeros(model.hidden_size))[0]
            for b in range(num_streams)
        ]
        self.assertAlmostEqual(loss, np.mean(stream_losses), places=12)

    def test_one_stream_equals_one_long_forward(self):
        # 23 alvos em pedaços de 5 (o último com 3): levar o estado entre os pedaços dá
        # a mesma perda média que um forward só no trecho inteiro, sem perder nada
        model = SingleRNN(6, 5, seed=3)
        val = np.random.default_rng(0).integers(0, 6, size=40)
        loss = evaluate_loss(make_evaluator(model), val, eval_chars=23, streams=1, chunk=5)
        expected, _, _ = model.forward(val[:23], val[1:24], np.zeros(5))
        self.assertAlmostEqual(loss, expected, places=12)

    def test_streams_are_contiguous_slices_starting_from_zero_state(self):
        # 27 alvos, 3 fluxos de 9, pedaços de 4, 4 e 1
        model = SingleRNN(6, 5, seed=3)
        segment = np.random.default_rng(1).integers(0, 6, size=28)
        loss = evaluate_loss(make_evaluator(model), segment, eval_chars=27, streams=3, chunk=4)
        self.assert_mean_of_streams(model, segment, loss, num_streams=3, stream_length=9)

    def test_less_than_one_char_per_stream_is_left_out(self):
        # 29 alvos em 3 fluxos: fluxos de 9 (27 alvos); os 2 do fim ficam de fora
        model = SingleRNN(6, 5, seed=3)
        segment = np.random.default_rng(1).integers(0, 6, size=30)
        loss = evaluate_loss(make_evaluator(model), segment, eval_chars=29, streams=3, chunk=4)
        self.assert_mean_of_streams(model, segment, loss, num_streams=3, stream_length=9)

    def test_fewer_streams_when_the_segment_is_short(self):
        # 350 alvos com os valores padrão (32 fluxos, pedaços de 100): 350 // 100 = 3 fluxos de 116
        model = SingleRNN(6, 5, seed=3)
        segment = np.random.default_rng(5).integers(0, 6, size=351)
        loss = evaluate_loss(make_evaluator(model), segment, eval_chars=350)
        self.assert_mean_of_streams(model, segment, loss, num_streams=3, stream_length=116)

    def test_same_result_whatever_class_was_trained(self):
        val = np.random.default_rng(2).integers(0, 9, size=5000)
        single = evaluate_loss(make_evaluator(SingleRNN(9, 7, seed=4)), val, eval_chars=4000)
        batched = evaluate_loss(make_evaluator(BatchedRNN(9, 7, seed=4)), val, eval_chars=4000)
        self.assertAlmostEqual(single, batched, places=12)

    def test_evaluator_sees_the_current_weights(self):
        model = SingleRNN(6, 5, seed=3)
        evaluator = make_evaluator(model)
        self.assertIs(evaluator.params, model.params)
        val = np.random.default_rng(0).integers(0, 6, size=300)
        before = evaluate_loss(evaluator, val, eval_chars=250)
        inputs, targets = val[:50], val[1:51]
        _, _, cache = model.forward(inputs, targets, np.zeros(5))
        Adam(0.05).update(model.params, model.backward(cache))  # altera os pesos no lugar
        after = evaluate_loss(evaluator, val, eval_chars=250)
        self.assertNotAlmostEqual(after, before)
        self.assertAlmostEqual(after, evaluate_loss(make_evaluator(model), val, eval_chars=250), places=12)

    def test_short_validation_uses_all_of_it(self):
        model = SingleRNN(6, 5, seed=3)
        val = np.random.default_rng(0).integers(0, 6, size=12)
        loss = evaluate_loss(make_evaluator(model), val, eval_chars=1000)
        expected, _, _ = model.forward(val[:-1], val[1:], np.zeros(5))
        self.assertAlmostEqual(loss, expected, places=12)


class TestTrainLoop(TrainLoopTestCase):
    def test_hidden_state_is_carried_and_reset_each_pass(self):
        model = FakeModel(batch_size=2)
        summary, _ = self.run_fake(model, self.make_args("--max-steps", "13"))
        # 10 lotes por passada: o estado cresce 0..9 e volta a 0 na segunda passada
        self.assertEqual(model.hidden_seen, list(range(10)) + [0, 1, 2])
        self.assertEqual(summary["stop_reason"], "max_steps")
        self.assertEqual(summary["steps"], 13)
        self.assertEqual(summary["chars_seen"], 13 * 2 * 5)

    def test_log_has_a_row_per_evaluation_plus_the_last_step(self):
        _, log = self.run_fake(FakeModel(batch_size=2), self.make_args("--max-steps", "5"))
        self.assertEqual(log[0], LOG_HEADER)
        self.assertEqual([row[0] for row in log[1:]], ["2", "4", "5"])
        # train_loss = média dos passos desde a linha anterior: passos 3 e 4 dão (1/3 + 1/4) / 2
        self.assertAlmostEqual(float(log[2][4]), (1 / 3 + 1 / 4) / 2, places=5)

    def test_diverged_run_stops_and_logs_nan(self):
        summary, log = self.run_fake(FakeModel(batch_size=2, nan_at=4), self.make_args("--max-steps", "50"))
        self.assertEqual(summary["stop_reason"], "diverged")
        self.assertEqual(summary["steps"], 3)
        self.assertEqual(log[-1][4], "nan")

    def test_ctrl_c_closes_the_run(self):
        summary, log = self.run_fake(FakeModel(batch_size=2, interrupt_at=6), self.make_args("--max-steps", "50"))
        self.assertEqual(summary["stop_reason"], "interrupted")
        self.assertEqual(summary["steps"], 5)
        self.assertEqual(log[-1][0], "5")

    def test_time_limit_uses_wall_clock(self):
        ticks = iter(range(10_000))
        summary, _ = self.run_fake(FakeModel(batch_size=2), self.make_args("--max-minutes", "0.5"),
                                   clock=lambda: float(next(ticks)))
        self.assertEqual(summary["stop_reason"], "max_minutes")
        self.assertGreaterEqual(summary["elapsed_s"], 30)

    def test_best_checkpoint_and_samples_hooks(self):
        saved_at, sampled_at = [], []
        model = FakeModel(batch_size=2)
        self.run_fake(model, self.make_args("--max-steps", "6", "--sample-every", "3"),
                      save_best=lambda: saved_at.append(model.train_calls),
                      make_sample=lambda step: sampled_at.append(step) or f"amostra {step}")
        self.assertEqual(saved_at, [2])  # a validação do modelo de mentira não melhora depois
        self.assertEqual(sampled_at, [3, 6])
        samples = (self.root / "run" / "samples.txt").read_text(encoding="utf-8")
        self.assertIn("=== passo 3 ===\namostra 3", samples)


class TestMain(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "tiny.txt"
        self.data.write_text(TINY_TEXT, encoding="utf-8")
        self.runs_dir = self.root / "runs"

    def tearDown(self):
        self.temp.cleanup()

    def train(self, run_name, *extra):
        quiet(main, ["--data", str(self.data), "--batch-size", "1", "--hidden-size", "64",
                     "--seq-length", "25", "--learning-rate", "0.01", "--eval-every", "200",
                     "--eval-chars", "100", "--run-name", run_name,
                     "--runs-dir", str(self.runs_dir), *extra])
        return self.runs_dir / run_name

    def test_run_folder_follows_the_contract(self):
        run_dir = self.train("dev-tiny-s1", "--max-steps", "300")
        config = json.loads((run_dir / "config.json").read_text())
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(set(config), CONFIG_KEYS)
        self.assertEqual(set(summary), SUMMARY_KEYS)
        self.assertEqual(read_log(run_dir)[0], LOG_HEADER)
        self.assertEqual(config["vocab_size"], len(set(TINY_TEXT)))
        self.assertEqual(summary["stop_reason"], "max_steps")
        # o report.py lê o run sem adaptação
        runs = load_group(self.runs_dir, "dev")
        self.assertEqual([run["name"] for run in runs], ["dev-tiny-s1"])

    def test_batched_run_end_to_end(self):
        # com lotes o modelo é a BatchedRNN; o best.npz reavaliado dá o best_val_loss do summary
        run_dir = self.train("dev-b4-s1", "--batch-size", "4", "--seq-length", "10",
                             "--eval-every", "50", "--max-steps", "150")
        summary = json.loads((run_dir / "summary.json").read_text())
        params, vocab, config = load_checkpoint(run_dir / "best.npz")
        self.assertEqual(config["batch_size"], 4)
        model = BatchedRNN(vocab.size, config["hidden_size"])
        model.params = params
        _, val = train_val_split(vocab.encode(TINY_TEXT))
        loss = evaluate_loss(make_evaluator(model), val, config["eval_chars"])
        self.assertAlmostEqual(loss, summary["best_val_loss"], places=12)

    def test_memorizes_a_tiny_text(self):
        # critério da fase 4: decorar um texto minúsculo (perda de treino perto de zero)
        run_dir = self.train("dev-memoriza-s1", "--max-steps", "1000")
        last_train_loss = float(read_log(run_dir)[-1][4])
        self.assertLess(last_train_loss, 0.01)

    def test_refuses_to_overwrite_a_run(self):
        self.train("dev-tiny-s1", "--max-steps", "10")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.train("dev-tiny-s1", "--max-steps", "10")


if __name__ == "__main__":
    unittest.main()
