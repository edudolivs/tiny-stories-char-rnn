"""Testes de text.py: limpeza (fase 0), vocabulário e encode/decode (fase 1)."""

import unittest
from pathlib import Path

import numpy as np

from charrnn.text import (
    Vocabulary,
    allowed_chars,
    clean_text,
    collapse_whitespace,
    filter_allowed_chars,
    join_stories,
    normalize_unicode,
    one_hot,
    replace_end_of_text,
    strip_gutenberg_boilerplate,
    truncate_at_boundary,
)


class TestGutenberg(unittest.TestCase):
    def test_keeps_only_the_book(self):
        raw = (
            "The Project Gutenberg eBook\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK ALICE ***\n"
            "Alice was beginning.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK ALICE ***\n"
            "License text\n"
        )
        self.assertEqual(strip_gutenberg_boilerplate(raw), "Alice was beginning.\n")

    def test_text_without_markers_is_unchanged(self):
        self.assertEqual(strip_gutenberg_boilerplate("just text\n"), "just text\n")


class TestTinyStories(unittest.TestCase):
    def test_end_of_text_becomes_blank_line(self):
        raw = "First story.\n<|endoftext|>\nSecond story."
        self.assertEqual(replace_end_of_text(raw), "First story.\n\n\n\nSecond story.")

    def test_truncate_does_not_split_a_story(self):
        text = "aaaa\n\nbbbb\n\ncccc"
        self.assertEqual(truncate_at_boundary(text, 13), "aaaa\n\nbbbb")

    def test_truncate_without_boundary_cuts_exactly(self):
        self.assertEqual(truncate_at_boundary("abcdefgh", 3), "abc")

    def test_truncate_short_text_is_unchanged(self):
        self.assertEqual(truncate_at_boundary("abc", 10), "abc")
        self.assertEqual(truncate_at_boundary("abc", None), "abc")


class TestNormalizeUnicode(unittest.TestCase):
    def test_curly_quotes_become_straight(self):
        self.assertEqual(normalize_unicode("“it’s”"), "\"it's\"")

    def test_dashes_become_hyphen(self):
        self.assertEqual(normalize_unicode("a—b–c"), "a-b-c")

    def test_accents_are_removed(self):
        self.assertEqual(normalize_unicode("café naïve"), "cafe naive")

    def test_ellipsis_is_expanded(self):
        self.assertEqual(normalize_unicode("wait…"), "wait...")

    def test_tabs_become_spaces_but_newlines_stay(self):
        self.assertEqual(normalize_unicode("a\tb\nc"), "a b\nc")


class TestJoinStories(unittest.TestCase):
    TEXT = "A1\n\nA2<|endoftext|>B1\n\nB2<|endoftext|>C"

    def test_without_limit_replaces_every_separator(self):
        self.assertEqual(join_stories(self.TEXT), "A1\n\nA2\n\nB1\n\nB2\n\nC")

    def test_cut_keeps_whole_stories(self):
        # "A1\n\nA2" (6) + "\n\n" + "B1\n\nB2" (6) = 14; com 13 a história B não cabe inteira,
        # e cortar na última linha em branco deixaria só "B1"
        self.assertEqual(join_stories(self.TEXT, 13), "A1\n\nA2")
        self.assertEqual(join_stories(self.TEXT, 14), "A1\n\nA2\n\nB1\n\nB2")

    def test_first_story_longer_than_the_limit(self):
        self.assertEqual(join_stories(self.TEXT, 4), "A1\n\n")


class TestFilterAllowedChars(unittest.TestCase):
    def test_vocabulary_sizes(self):
        # 52 letras (ou 26 com lowercase) + espaço + \n + 11 pontuações, mais 10 dígitos com keep_digits
        self.assertEqual(len(allowed_chars()), 65)
        self.assertEqual(len(allowed_chars(lowercase=True)), 39)
        self.assertEqual(len(allowed_chars(keep_digits=True)), 75)
        self.assertEqual(len(allowed_chars(keep_digits=True, lowercase=True)), 49)

    def test_uppercase_depends_on_flag(self):
        self.assertEqual(filter_allowed_chars("Ab")[0], "Ab")
        kept, discarded = filter_allowed_chars("Ab", lowercase=True)
        self.assertEqual(kept, "b")
        self.assertEqual(discarded["A"], 1)

    def test_counts_discarded_chars(self):
        kept, discarded = filter_allowed_chars("a_b_c*")
        self.assertEqual(kept, "abc")
        self.assertEqual(discarded["_"], 2)
        self.assertEqual(discarded["*"], 1)

    def test_digits_depend_on_flag(self):
        self.assertEqual(filter_allowed_chars("a1")[0], "a")
        self.assertEqual(filter_allowed_chars("a1", keep_digits=True)[0], "a1")


class TestCollapseWhitespace(unittest.TestCase):
    def test_repeated_spaces_are_joined(self):
        self.assertEqual(collapse_whitespace("a   b  c"), "a b c\n")

    def test_at_most_two_newlines_in_a_row(self):
        self.assertEqual(collapse_whitespace("a\n\n\n\n\nb"), "a\n\nb\n")

    def test_lines_are_trimmed(self):
        self.assertEqual(collapse_whitespace("  a \n b  "), "a\nb\n")


class TestCleanText(unittest.TestCase):
    def test_full_pipeline_keeps_uppercase_by_default(self):
        raw = "“Hello,” said Zoë — _twice_!\r\n\r\n\r\n\r\nThe End"
        clean, discarded = clean_text(raw)
        self.assertEqual(clean, "\"Hello,\" said Zoe - twice!\n\nThe End\n")
        self.assertEqual(discarded["_"], 2)

    def test_full_pipeline_lowercase(self):
        raw = "“Hello,” said Zoë — _twice_!\r\n\r\n\r\n\r\nThe End"
        clean, discarded = clean_text(raw, lowercase=True)
        self.assertEqual(clean, "\"hello,\" said zoe - twice!\n\nthe end\n")
        self.assertEqual(discarded["_"], 2)
        self.assertNotIn("H", discarded)  # o passo 3 converte antes de filtrar: nada se perde

    def test_accented_capitals_become_plain_capitals(self):
        self.assertEqual(clean_text("Émile and Ångström")[0], "Emile and Angstrom\n")

    def test_output_uses_only_allowed_chars(self):
        for lowercase in (False, True):
            with self.subTest(lowercase=lowercase):
                clean, _ = clean_text("Ünïcödé — «test» 123 #tag @user", lowercase=lowercase)
                self.assertTrue(set(clean) <= allowed_chars(lowercase=lowercase))


class TestVocabulary(unittest.TestCase):
    def test_chars_are_sorted_and_unique(self):
        vocab = Vocabulary.from_text("banana")
        self.assertEqual(vocab.chars, ["a", "b", "n"])
        self.assertEqual(vocab.size, 3)
        self.assertEqual(len(vocab), 3)

    def test_same_text_gives_same_indices(self):
        # a ordem não pode depender da ordem de um set
        self.assertEqual(Vocabulary.from_text("zyx abc"), Vocabulary.from_text("cba xyz"))

    def test_encode_returns_int_array(self):
        encoded = Vocabulary.from_text("banana").encode("nab")
        self.assertEqual(encoded.dtype, np.int64)
        np.testing.assert_array_equal(encoded, [2, 0, 1])

    def test_decode_accepts_list_and_array(self):
        vocab = Vocabulary.from_text("banana")
        self.assertEqual(vocab.decode([1, 0, 2]), "ban")
        self.assertEqual(vocab.decode(np.array([1, 0, 2])), "ban")

    def test_round_trip(self):
        text = 'alice said, "oh!"\nthe end.\n'
        vocab = Vocabulary.from_text(text)
        self.assertEqual(vocab.decode(vocab.encode(text)), text)

    def test_empty_text(self):
        vocab = Vocabulary.from_text("abc")
        self.assertEqual(vocab.encode("").shape, (0,))
        self.assertEqual(vocab.decode([]), "")

    def test_unknown_char_raises(self):
        vocab = Vocabulary.from_text("abc")
        with self.assertRaisesRegex(ValueError, "'z'"):
            vocab.encode("abz")


class TestOneHot(unittest.TestCase):
    def test_single_index(self):
        np.testing.assert_array_equal(one_hot(2, 4), [0.0, 0.0, 1.0, 0.0])

    def test_shape_for_a_batch(self):
        indices = np.array([[0, 1, 2], [3, 3, 0]])  # (B=2, T=3)
        vectors = one_hot(indices, 4)
        self.assertEqual(vectors.shape, (2, 3, 4))
        np.testing.assert_array_equal(vectors.sum(axis=-1), np.ones((2, 3)))
        np.testing.assert_array_equal(vectors.argmax(axis=-1), indices)

    def test_one_hot_times_matrix_selects_a_row(self):
        weights = np.arange(12.0).reshape(4, 3)  # (V=4, H=3), como W_xh
        np.testing.assert_array_equal(one_hot(1, 4) @ weights, weights[1])


PROCESSED_DIR = Path("data/processed")


class TestRealDatasets(unittest.TestCase):
    """Critério da fase 1 nos textos limpos de verdade (gerados pelo prepare_data)."""

    def test_round_trip_on_processed_files(self):
        files = sorted(PROCESSED_DIR.glob("*.txt"))
        if not files:
            self.skipTest("nenhum texto em data/processed; rode scripts.prepare_data antes")
        for path in files:
            with self.subTest(dataset=path.stem):
                text = path.read_text(encoding="utf-8")
                vocab = Vocabulary.from_text(text)
                self.assertEqual(vocab.decode(vocab.encode(text)), text)
                if path.stem.endswith("-lower"):
                    self.assertLessEqual(vocab.size, 49)  # 39 símbolos + 10 dígitos
                    self.assertFalse(any(ch.isupper() for ch in vocab.chars))
                else:
                    self.assertLessEqual(vocab.size, 75)  # 65 símbolos + 10 dígitos


if __name__ == "__main__":
    unittest.main()
