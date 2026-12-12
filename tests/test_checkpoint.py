"""Testes de checkpoint.py: o que se salva volta igual, sem pickle."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from charrnn.checkpoint import find_checkpoint, load_checkpoint, load_model, save_checkpoint
from charrnn.rnn import BatchedRNN, SingleRNN
from charrnn.text import Vocabulary


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "best.npz"
        self.vocab = Vocabulary.from_text("Once upon a time, \"Lily\" said: hi!\n")
        self.model = SingleRNN(self.vocab.size, 8, seed=3)
        self.config = {"hidden_size": 8, "learning_rate": 0.002, "train_chars": None, "run_name": "E04-h8-s1"}

    def tearDown(self):
        self.directory.cleanup()

    def test_round_trip(self):
        save_checkpoint(self.path, self.model.params, self.vocab, self.config)
        params, vocab, config = load_checkpoint(self.path)
        self.assertEqual(list(params), list(self.model.params))  # mesmas chaves, mesma ordem
        for name, value in self.model.params.items():
            np.testing.assert_array_equal(params[name], value)
            self.assertEqual(params[name].dtype, np.float64)
        self.assertEqual(vocab, self.vocab)
        self.assertEqual(config, self.config)  # inclusive o None (null no JSON)

    def test_keeps_the_exact_file_name(self):
        # np.savez("best") gravaria "best.npz"; aqui o nome dado é o nome do arquivo
        path = Path(self.directory.name) / "modelo.checkpoint"
        save_checkpoint(path, self.model.params, self.vocab, self.config)
        self.assertTrue(path.exists())
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["modelo.checkpoint"])

    def test_overwrites_the_previous_checkpoint(self):
        save_checkpoint(self.path, self.model.params, self.vocab, self.config)
        changed = {name: value + 1.0 for name, value in self.model.params.items()}
        save_checkpoint(self.path, changed, self.vocab, self.config)
        params, _, _ = load_checkpoint(self.path)
        np.testing.assert_array_equal(params["W_hh"], changed["W_hh"])
        self.assertFalse(self.path.with_name("best.npz.tmp").exists())

    def test_loaded_params_are_independent_copies(self):
        save_checkpoint(self.path, self.model.params, self.vocab, self.config)
        params, _, _ = load_checkpoint(self.path)
        params["W_hh"] += 1.0  # o otimizador altera no lugar: precisa ser um array gravável
        np.testing.assert_array_equal(load_checkpoint(self.path)[0]["W_hh"], self.model.params["W_hh"])

    def test_loaded_model_gives_the_same_loss(self):
        save_checkpoint(self.path, self.model.params, self.vocab, self.config)
        params, vocab, config = load_checkpoint(self.path)
        restored = SingleRNN(vocab.size, config["hidden_size"])
        restored.params = params
        indices = vocab.encode("Once upon a time")
        expected = self.model.forward(indices[:-1], indices[1:], np.zeros(8))[0]
        self.assertEqual(restored.forward(indices[:-1], indices[1:], np.zeros(8))[0], expected)

    def test_file_has_no_pickled_objects(self):
        save_checkpoint(self.path, self.model.params, self.vocab, self.config)
        with np.load(self.path, allow_pickle=False) as data:  # levantaria erro se houvesse objeto
            self.assertEqual(
                sorted(data.files),
                ["config_json", "param_W_hh", "param_W_hy", "param_W_xh", "param_b_h", "param_b_y", "vocab_chars"],
            )



class TestLoadModel(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.directory.name) / "E04-h8-s1"
        self.run_dir.mkdir()
        self.vocab = Vocabulary.from_text("hello world\n")
        self.model = SingleRNN(self.vocab.size, 8, seed=3)
        save_checkpoint(self.run_dir / "best.npz", self.model.params, self.vocab, {"hidden_size": 8})

    def tearDown(self):
        self.directory.cleanup()

    def test_run_folder_or_file(self):
        self.assertEqual(find_checkpoint(self.run_dir), self.run_dir / "best.npz")
        self.assertEqual(find_checkpoint(self.run_dir / "best.npz"), self.run_dir / "best.npz")
        with self.assertRaises(FileNotFoundError):
            find_checkpoint(Path(self.directory.name) / "nao-existe")

    def test_builds_either_class_with_the_saved_weights(self):
        for model_class in (SingleRNN, BatchedRNN):
            model, vocab, config = load_model(self.run_dir, model_class)
            self.assertIsInstance(model, model_class)
            self.assertEqual((model.vocab_size, model.hidden_size), (self.vocab.size, 8))
            self.assertEqual(vocab, self.vocab)
            self.assertEqual(config, {"hidden_size": 8})
            for name, value in self.model.params.items():
                np.testing.assert_array_equal(model.params[name], value)

    def test_file_that_is_not_a_checkpoint_gives_a_clear_error(self):
        not_npz = self.run_dir / "config.json"
        not_npz.write_text("{}", encoding="utf-8")
        partial = self.run_dir / "parcial.npz"
        np.savez(partial, param_W_xh=np.zeros((2, 2)))
        for path in (not_npz, partial):
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "não é um checkpoint"):
                load_checkpoint(path)

    def test_vocabulary_must_match_the_weights(self):
        other_vocab = Vocabulary.from_text("abc")
        save_checkpoint(self.run_dir / "best.npz", self.model.params, other_vocab, {})
        with self.assertRaises(ValueError):
            load_model(self.run_dir, SingleRNN)


if __name__ == "__main__":
    unittest.main()
