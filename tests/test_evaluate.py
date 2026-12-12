"""Testes do scripts/evaluate.py: validação inteira, caixa ignorada e o summary.json."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from charrnn.batches import train_val_split
from charrnn.checkpoint import load_checkpoint
from charrnn.losses import cross_entropy, softmax
from charrnn.rnn import BatchedRNN
from charrnn.text import Vocabulary
from scripts.evaluate import case_folding, evaluate_full, evaluate_run, folded_loss_sum, load_validation, main
from scripts.train import evaluate_loss, main as train_main

TEXT = "Once upon a time, Lily saw a cat. The cat was big.\nTim and Lily ran home.\n" * 40


def model_with_seed(vocab, hidden_size=12, seed=4):
    return BatchedRNN(vocab.size, hidden_size, seed=seed)


class TestCaseFolding(unittest.TestCase):
    def test_capitals_map_to_their_lowercase(self):
        vocab = Vocabulary(["\n", "A", "B", "a", "b", "c"])
        fold_index, folded_size = case_folding(vocab)
        self.assertEqual(folded_size, 4)  # \n a b c
        folded_chars = ["\n", "a", "b", "c"]
        self.assertEqual([folded_chars[i] for i in fold_index], ["\n", "a", "b", "a", "b", "c"])

    def test_lowercase_vocabulary_is_unchanged(self):
        vocab = Vocabulary.from_text("hello world\n")
        fold_index, folded_size = case_folding(vocab)
        self.assertEqual(folded_size, vocab.size)
        np.testing.assert_array_equal(fold_index, np.arange(vocab.size))

    def test_hand_computed_example(self):
        # vocabulário A a b: o alvo "A" com P(A) = 0,2 e P(a) = 0,5 vale -ln(0,7) sem caixa
        fold_index, folded_size = case_folding(Vocabulary(["A", "a", "b"]))
        probs = np.array([[0.2, 0.5, 0.3]])
        targets = np.array([0])
        self.assertAlmostEqual(folded_loss_sum(probs, targets, fold_index, folded_size), -math.log(0.7))

    def test_never_larger_than_the_loss_with_case(self):
        rng = np.random.default_rng(0)
        vocab = Vocabulary.from_text(TEXT)
        probs = softmax(rng.normal(size=(3, 20, vocab.size)))
        targets = rng.integers(vocab.size, size=(3, 20))
        folded = folded_loss_sum(probs, targets, *case_folding(vocab)) / targets.size
        self.assertLessEqual(folded, cross_entropy(probs, targets))

    def test_equal_to_the_loss_without_capitals(self):
        rng = np.random.default_rng(1)
        vocab = Vocabulary.from_text(TEXT.lower())
        probs = softmax(rng.normal(size=(2, 30, vocab.size)))
        targets = rng.integers(vocab.size, size=(2, 30))
        folded = folded_loss_sum(probs, targets, *case_folding(vocab)) / targets.size
        self.assertAlmostEqual(folded, cross_entropy(probs, targets), places=12)


class TestEvaluateFull(unittest.TestCase):
    def setUp(self):
        self.vocab = Vocabulary.from_text(TEXT)
        _, self.val = train_val_split(self.vocab.encode(TEXT))
        self.model = model_with_seed(self.vocab)

    def test_same_number_as_the_periodic_evaluation_on_the_whole_segment(self):
        # o evaluate.py percorre a validação como o train.py, só que inteira
        result = evaluate_full(self.model, self.val)
        expected = evaluate_loss(self.model, self.val, len(self.val))
        self.assertAlmostEqual(result["loss"], expected, places=12)
        self.assertIsNone(result["folded_loss"])
        self.assertGreater(result["num_targets"], len(self.val) - 33)  # ficam de fora menos de 32

    def test_folded_loss_is_smaller(self):
        result = evaluate_full(self.model, self.val, case_folding(self.vocab))
        self.assertLess(result["folded_loss"], result["loss"])

    def test_same_text_in_lowercase_gives_the_same_folded_target(self):
        # o modelo em minúsculas é medido no mesmo número de alvos que o com maiúsculas
        lower_vocab = Vocabulary.from_text(TEXT.lower())
        _, lower_val = train_val_split(lower_vocab.encode(TEXT.lower()))
        upper = evaluate_full(self.model, self.val, case_folding(self.vocab))
        lower = evaluate_full(model_with_seed(lower_vocab), lower_val, case_folding(lower_vocab))
        self.assertEqual(upper["num_targets"], lower["num_targets"])
        self.assertAlmostEqual(lower["folded_loss"], lower["loss"], places=12)


class TestEvaluateRun(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "tiny.txt"
        self.data.write_text(TEXT, encoding="utf-8")
        self.run_dir = self.root / "runs" / "dev-tiny-s1"
        with contextlib.redirect_stdout(io.StringIO()):
            train_main(["--data", str(self.data), "--batch-size", "4", "--hidden-size", "16",
                        "--seq-length", "20", "--eval-every", "20", "--max-steps", "60",
                        "--sample-every", "0", "--run-name", "dev-tiny-s1",
                        "--runs-dir", str(self.root / "runs")])

    def tearDown(self):
        self.temp.cleanup()

    def summary(self):
        return json.loads((self.run_dir / "summary.json").read_text())

    def test_adds_the_full_validation_keys_and_keeps_the_others(self):
        before = self.summary()
        added, _ = evaluate_run(self.run_dir, fold_case=True)
        after = self.summary()
        self.assertEqual(set(added), {"full_val_loss", "full_val_bpc", "full_val_bpc_folded"})
        self.assertEqual(after, {**before, **added})
        self.assertAlmostEqual(after["full_val_bpc"], after["full_val_loss"] / math.log(2))
        self.assertLess(after["full_val_bpc_folded"], after["full_val_bpc"])

    def test_without_fold_case_there_is_no_folded_key(self):
        added, _ = evaluate_run(self.run_dir)
        self.assertEqual(set(added), {"full_val_loss", "full_val_bpc"})
        self.assertNotIn("full_val_bpc_folded", self.summary())

    def test_matches_best_val_loss_when_eval_chars_covers_the_validation(self):
        # eval_chars (200 mil) é maior que a validação: a avaliação periódica já via o trecho todo
        evaluate_run(self.run_dir)
        summary = self.summary()
        self.assertAlmostEqual(summary["full_val_loss"], summary["best_val_loss"], places=12)

    def test_refuses_a_text_that_changed_since_training(self):
        _, vocab, config = load_checkpoint(self.run_dir / "best.npz")
        changed = self.root / "changed.txt"
        changed.write_text(TEXT.lower(), encoding="utf-8")  # outra variante: outro vocabulário
        with self.assertRaisesRegex(ValueError, "vocabulário"):
            load_validation(changed, vocab)
        longer = self.root / "longer.txt"
        longer.write_text(TEXT + TEXT, encoding="utf-8")  # mesmo vocabulário, outra validação
        with self.assertRaisesRegex(ValueError, "caracteres"):
            load_validation(longer, vocab, config["num_val_chars"])

    def test_main_reports_each_run_and_fails_on_errors(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main([str(self.run_dir), "--fold-case"])
        self.assertIn("bpc", output.getvalue())
        self.assertIn("sem caixa", output.getvalue())
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main([str(self.run_dir), str(self.root / "runs" / "nao-existe")])
        self.assertIn("full_val_loss", self.summary())  # o run bom foi avaliado mesmo assim


if __name__ == "__main__":
    unittest.main()
