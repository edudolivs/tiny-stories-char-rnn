"""Testes do scripts/generate.py: prime limpo, uma amostra por temperatura, saída."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from charrnn.checkpoint import save_checkpoint
from charrnn.rnn import SingleRNN
from charrnn.sampling import sample
from charrnn.text import Vocabulary
from scripts.generate import clean_prime, generate, main, parse_args

TEXT = 'Once upon a time, "Lily" said: hi!\nthe end.\n'


class TestCleanPrime(unittest.TestCase):
    def test_same_normalization_as_the_training_text(self):
        vocab = Vocabulary.from_text(TEXT)
        self.assertEqual(clean_prime("“Lily”", vocab), '"Lily"')
        self.assertEqual(clean_prime("Lilí", vocab), "Lili")

    def test_lowercase_model_gets_a_lowercase_prime(self):
        vocab = Vocabulary.from_text(TEXT.lower())
        self.assertEqual(clean_prime("Once upon", vocab), "once upon")

    def test_model_with_capitals_keeps_them(self):
        vocab = Vocabulary.from_text(TEXT)
        self.assertEqual(clean_prime("Once", vocab), "Once")

    def test_unknown_characters_are_listed(self):
        vocab = Vocabulary.from_text(TEXT)
        with self.assertRaisesRegex(ValueError, "'z'"):
            clean_prime("zebra", vocab)


class TestGenerate(unittest.TestCase):
    def test_one_sample_per_temperature_with_the_same_seed(self):
        vocab = Vocabulary.from_text(TEXT)
        model = SingleRNN(vocab.size, 16, seed=2)
        samples = generate(model, vocab, "Once", [0.5, 1.0, 1.5], 40, seed=7)
        self.assertEqual([temperature for temperature, _ in samples], [0.5, 1.0, 1.5])
        for temperature, text in samples:
            self.assertEqual(len(text), 40)
            self.assertEqual(text, sample(model, vocab, 40, temperature=temperature, prime="Once", seed=7))


class TestMain(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.directory.name) / "dev-s1"
        self.run_dir.mkdir()
        self.vocab = Vocabulary.from_text(TEXT)
        model = SingleRNN(self.vocab.size, 16, seed=2)
        save_checkpoint(self.run_dir / "best.npz", model.params, self.vocab, {"run_name": "dev-s1"})

    def tearDown(self):
        self.directory.cleanup()

    def run_main(self, *argv):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main([str(self.run_dir), *argv])
        return output.getvalue()

    def test_prints_prime_and_text_for_each_temperature(self):
        output = self.run_main("--prime", "Once", "--temperature", "0.5", "1.5", "--length", "30")
        blocks = [block for block in output.split("\n\n") if block.strip()]
        self.assertEqual(len(blocks), 2)
        self.assertTrue(blocks[0].startswith("=== dev-s1 | temperatura 0.5 | seed 1 ===\nOnce"))
        self.assertIn("temperatura 1.5", blocks[1])

    def test_same_seed_same_text(self):
        self.assertEqual(self.run_main("--length", "50"), self.run_main("--length", "50"))

    def test_invalid_arguments(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["--temperature", "0"], ["--length", "-1"]):
                with self.assertRaises(SystemExit):
                    parse_args(["run", *argv])

    def test_clear_error_for_missing_run_or_bad_prime(self):
        with self.assertRaisesRegex(SystemExit, "checkpoint não encontrado"):
            main([str(Path(self.directory.name) / "nao-existe")])
        with self.assertRaisesRegex(SystemExit, "fora do vocabulário"):
            main([str(self.run_dir), "--prime", "xyz"])


if __name__ == "__main__":
    unittest.main()
