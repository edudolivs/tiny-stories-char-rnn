"""Testes de scripts/check_refs.py, com repositórios falsos em pastas temporárias."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts.check_refs import compare, find_code_markers, find_doc_sections, main, python_files


def marker_comment(concept_id, text="explicação curta"):
    """Comentário de marcador montado por partes.

    Montado assim para que o texto deste arquivo de teste não contenha um
    marcador de verdade (o check_refs também lê a pasta tests/).
    """
    return "# " + "[" + concept_id + "] " + text


def doc_section(concept_id, title="Algum conceito"):
    return "## " + concept_id + " — " + title


class FakeRepoTestCase(unittest.TestCase):
    """Cria um repositório falso numa pasta temporária, apagada no fim de cada teste."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write(self, relative_path, lines):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def write_doc(self, concept_ids):
        lines = ["# Conceitos", ""]
        for concept_id in concept_ids:
            lines += [doc_section(concept_id), "", "Texto da seção.", ""]
        return self.write("CONCEITOS.md", lines)

    def run_main(self):
        """Roda main() na raiz falsa; devolve (código de saída, texto impresso)."""
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = main(["--root", str(self.root)])
        return exit_code, output.getvalue()


class TestFindCodeMarkers(FakeRepoTestCase):
    def test_finds_marker_with_line_number(self):
        path = self.write("charrnn/text.py", ["import numpy", "", marker_comment("C01"), "x = 1"])
        self.assertEqual(find_code_markers([path]), {"C01": [(path, 3)]})

    def test_finds_indented_marker(self):
        path = self.write("charrnn/rnn.py", ["def f():", "    " + marker_comment("C05"), "    pass"])
        self.assertEqual(find_code_markers([path]), {"C05": [(path, 2)]})

    def test_ignores_text_that_is_not_a_marker(self):
        path = self.write(
            "charrnn/text.py",
            [
                "# procure a seção Cxx no documento",
                "# [" + "C1] tem só um dígito",
                "x = '[" + "C01]'  # colchetes fora de comentário",
            ],
        )
        self.assertEqual(find_code_markers([path]), {})

    def test_same_concept_in_several_files_is_one_concept(self):
        first = self.write("charrnn/losses.py", [marker_comment("C07")])
        second = self.write("scripts/train.py", ["", marker_comment("C07")])
        markers = find_code_markers([first, second])
        self.assertEqual(list(markers), ["C07"])
        self.assertEqual(markers["C07"], [(first, 1), (second, 2)])


class TestPythonFiles(FakeRepoTestCase):
    def test_only_code_dirs_are_searched(self):
        self.write("charrnn/a.py", ["x = 1"])
        self.write("tests/sub/b.py", ["x = 1"])
        self.write("data/c.py", ["x = 1"])
        self.write("charrnn/notes.txt", ["x"])
        names = sorted(path.relative_to(self.root).as_posix() for path in python_files(self.root))
        self.assertEqual(names, ["charrnn/a.py", "tests/sub/b.py"])


class TestFindDocSections(FakeRepoTestCase):
    def test_finds_sections_with_line_numbers(self):
        path = self.write_doc(["C01", "C02"])
        self.assertEqual(find_doc_sections(path), {"C01": 3, "C02": 7})

    def test_ignores_mentions_outside_titles(self):
        path = self.write(
            "CONCEITOS.md",
            ["# Conceitos", "Procure por `[" + "C03]` no código.", "### " + "C04 — subtítulo"],
        )
        self.assertEqual(find_doc_sections(path), {})


class TestCompare(unittest.TestCase):
    def test_returns_both_differences_sorted(self):
        markers = {"C03": [], "C01": [], "C02": []}
        sections = {"C02": 1, "C05": 2, "C04": 3}
        self.assertEqual(compare(markers, sections), (["C01", "C03"], ["C04", "C05"]))


class TestMain(FakeRepoTestCase):
    def test_all_consistent_exits_with_zero(self):
        self.write("charrnn/text.py", [marker_comment("C01"), marker_comment("C02")])
        self.write_doc(["C01", "C02"])
        exit_code, output = self.run_main()
        self.assertEqual(exit_code, 0)
        self.assertIn("OK: 2 conceitos", output)

    def test_marker_without_section_exits_with_one(self):
        self.write("charrnn/text.py", [marker_comment("C01")])
        self.write("charrnn/batches.py", ["x = 1", marker_comment("C03")])
        self.write_doc(["C01"])
        exit_code, output = self.run_main()
        self.assertEqual(exit_code, 1)
        self.assertIn("Marcador sem seção: C03", output)
        self.assertIn("batches.py:2", output)

    def test_section_without_marker_exits_with_one(self):
        self.write("charrnn/text.py", [marker_comment("C01")])
        self.write_doc(["C01", "C02"])
        exit_code, output = self.run_main()
        self.assertEqual(exit_code, 1)
        self.assertIn("Seção sem marcador: C02", output)
        self.assertIn("CONCEITOS.md:7", output)

    def test_repeated_marker_counts_once(self):
        self.write("charrnn/rnn.py", [marker_comment("C10")])
        self.write("charrnn/optim.py", [marker_comment("C10")])
        self.write_doc(["C10"])
        exit_code, output = self.run_main()
        self.assertEqual(exit_code, 0)
        self.assertIn("OK: 1 conceito,", output)

    def test_missing_doc_exits_with_one(self):
        self.write("charrnn/text.py", [marker_comment("C01")])
        exit_code, output = self.run_main()
        self.assertEqual(exit_code, 1)
        self.assertIn("não existe", output)


if __name__ == "__main__":
    unittest.main()
