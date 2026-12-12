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
