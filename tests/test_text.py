"""Testes da limpeza de texto (fase 0)."""

import unittest

from charrnn.text import (
    allowed_chars,
    clean_text,
    collapse_whitespace,
    filter_allowed_chars,
    normalize_unicode,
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


class TestFilterAllowedChars(unittest.TestCase):
    def test_vocabulary_has_39_symbols(self):
        # 26 letras + espaço + \n + 11 pontuações
        self.assertEqual(len(allowed_chars()), 39)
        self.assertEqual(len(allowed_chars(keep_digits=True)), 49)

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
    def test_full_pipeline(self):
        raw = "“Hello,” said Zoë — _twice_!\r\n\r\n\r\n\r\nThe End"
        clean, discarded = clean_text(raw)
        self.assertEqual(clean, "\"hello,\" said zoe - twice!\n\nthe end\n")
        self.assertEqual(discarded["_"], 2)

    def test_output_uses_only_allowed_chars(self):
        clean, _ = clean_text("Ünïcödé — «test» 123 #tag @user")
        self.assertTrue(set(clean) <= allowed_chars())


if __name__ == "__main__":
    unittest.main()
