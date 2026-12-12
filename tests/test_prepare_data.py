"""Testes de scripts/prepare_data.py sem rede: flags, nomes dos arquivos e o download."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import prepare_data


class TestArguments(unittest.TestCase):
    def test_uppercase_is_the_default(self):
        args = prepare_data.parse_args(["alice"])
        self.assertFalse(args.lowercase)
        self.assertFalse(args.keep_digits)
        self.assertIsNone(args.max_chars)

    def test_lowercase_flag(self):
        self.assertTrue(prepare_data.parse_args(["alice", "--lowercase"]).lowercase)


class TestProcessedPath(unittest.TestCase):
    def test_one_file_per_variant(self):
        self.assertEqual(prepare_data.processed_path_for("tinystories", lowercase=False),
                         Path("data/processed/tinystories.txt"))
        self.assertEqual(prepare_data.processed_path_for("tinystories", lowercase=True),
                         Path("data/processed/tinystories-lower.txt"))


class TestTargetVocabSize(unittest.TestCase):
    def test_digits_raise_the_target_of_both_variants(self):
        self.assertEqual(prepare_data.target_vocab_size(lowercase=False, keep_digits=False), 65)
        self.assertEqual(prepare_data.target_vocab_size(lowercase=False, keep_digits=True), 75)
        self.assertEqual(prepare_data.target_vocab_size(lowercase=True, keep_digits=False), 40)
        self.assertEqual(prepare_data.target_vocab_size(lowercase=True, keep_digits=True), 50)


class TestFormatStep(unittest.TestCase):
    def test_tinystories_is_cut_at_the_end_of_a_story(self):
        # a história B tem uma linha em branco no meio: cortar ali deixaria meia história
        raw = "A1\n\nA2<|endoftext|>B1\n\nB2<|endoftext|>C"
        self.assertEqual(prepare_data.apply_format_step(raw, "tinystories", 13), "A1\n\nA2")
        self.assertEqual(prepare_data.apply_format_step(raw, "tinystories", None),
                         "A1\n\nA2\n\nB1\n\nB2\n\nC")

    def test_other_formats_are_cut_at_a_blank_line(self):
        self.assertEqual(prepare_data.apply_format_step("aaaa\n\nbbbb\n\ncc", "plain", 13), "aaaa\n\nbbbb")


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def read(self):
        return self.content

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class TestDownload(unittest.TestCase):
    def test_uses_a_timeout_and_writes_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "raw" / "alice.txt"
            with mock.patch("urllib.request.urlopen", return_value=FakeResponse(b"texto")) as urlopen, \
                    contextlib.redirect_stdout(io.StringIO()):
                prepare_data.download("https://example.org/alice.txt", destination)
            self.assertEqual(urlopen.call_args.kwargs["timeout"], prepare_data.DOWNLOAD_TIMEOUT_S)
            self.assertEqual(destination.read_bytes(), b"texto")
            self.assertFalse(destination.with_suffix(".part").exists())

    def test_reuses_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "alice.txt"
            destination.write_text("já baixado")
            with mock.patch("urllib.request.urlopen") as urlopen, contextlib.redirect_stdout(io.StringIO()):
                prepare_data.download("https://example.org/alice.txt", destination)
            urlopen.assert_not_called()
            self.assertEqual(destination.read_text(), "já baixado")


if __name__ == "__main__":
    unittest.main()
