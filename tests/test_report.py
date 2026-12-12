"""Testes do scripts/report.py com runs fictícios num diretório temporário."""

import contextlib
import io
import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

from scripts.report import (
    axis_ticks,
    format_config_value,
    format_count,
    format_table,
    load_group,
    main,
    tick_labels,
    varying_config_keys,
)

SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"

BASE_CONFIG = {
    "data": "data/processed/tinystories.txt",
    "train_chars": None,
    "hidden_size": 512,
    "seq_length": 50,
    "batch_size": 32,
    "optimizer": "adam",
    "learning_rate": 0.002,
    "clip": 5.0,
    "eval_every": 500,
    "eval_chars": 200_000,
    "sample_every": 1000,
    "max_minutes": 20,
    "seed": 1,
    "git_commit": "e84edfe0123456789",
    "vocab_size": 63,
    "num_params": 360_000,
    "num_train_chars": 17_000_000,
    "num_val_chars": 1_900_000,
    "machine": "macOS-15-arm64 (arm)",
    "python_version": "3.12.0",
    "numpy_version": "2.1.0",
}

LOG_HEADER = "step,elapsed_s,chars_seen,epoch,train_loss,val_loss,chars_per_s"


def write_run(runs_dir, name, config=None, log_rows=None, summary=None):
    """Cria runs_dir/name/ com config.json, log.csv e summary.json fictícios."""
    run_dir = Path(runs_dir) / name
    run_dir.mkdir(parents=True)
    full_config = dict(BASE_CONFIG, run_name=name, **(config or {}))
    (run_dir / "config.json").write_text(json.dumps(full_config))
    if log_rows is None:
        log_rows = [(500, 60, 800_000, 0.05, 2.0, 2.1, 84_000),
                    (1000, 120, 1_600_000, 0.1, 1.5, 1.6, 83_000)]
    lines = [LOG_HEADER] + [",".join("" if v is None else str(v) for v in row) for row in log_rows]
    (run_dir / "log.csv").write_text("\n".join(lines) + "\n")
    if summary is None:
        summary = {
            "best_val_loss": 1.6, "best_step": 1000, "best_elapsed_s": 120,
            "steps": 1000, "elapsed_s": 120, "chars_seen": 1_600_000,
            "epochs": 0.1, "mean_chars_per_s": 83_500, "stop_reason": "max_minutes",
        }
    (run_dir / "summary.json").write_text(json.dumps(summary))
    return run_dir


def table_rows(markdown):
    """Linhas de dados de uma tabela Markdown, como listas de células."""
    lines = [line for line in markdown.splitlines() if line.startswith("|")]
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    return header, rows


class ReportTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runs_dir = self.root / "runs"
        self.out_dir = self.root / "relatorio"
        self.runs_dir.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def run_report(self, experiment_id="E04"):
        with contextlib.redirect_stdout(io.StringIO()):
            main([experiment_id, "--runs-dir", str(self.runs_dir), "--out-dir", str(self.out_dir)])
        return (self.out_dir / f"{experiment_id}.md").read_text(encoding="utf-8")

    def parse_svg(self, name):
        return ElementTree.parse(self.out_dir / name).getroot()


class TestGroup(ReportTestCase):
    def test_varying_columns(self):
        # hidden_size e num_params variam; seed, machine e git_commit não entram
        write_run(self.runs_dir, "E04-h128-s1", {"hidden_size": 128, "num_params": 30_000})
        write_run(self.runs_dir, "E04-h512-s1", {"hidden_size": 512, "num_params": 360_000})
        runs = load_group(self.runs_dir, "E04")
        self.assertEqual(varying_config_keys(runs), ["hidden_size", "num_params"])

    def test_seed_and_null_vs_absent_count_as_varying(self):
        write_run(self.runs_dir, "E03-tudo-s1", {"train_chars": None})
        write_run(self.runs_dir, "E03-tudo-s2", {"train_chars": None, "seed": 2})
        run_dir = write_run(self.runs_dir, "E03-tudo-s3", {"train_chars": None})
        config = json.loads((run_dir / "config.json").read_text())
        del config["train_chars"]
        (run_dir / "config.json").write_text(json.dumps(config))
        keys = varying_config_keys(load_group(self.runs_dir, "E03"))
        self.assertEqual(keys, ["train_chars", "seed"])

    def test_ignores_other_experiments_and_folders_without_config(self):
        write_run(self.runs_dir, "E04-h128-s1")
        write_run(self.runs_dir, "E05-seq25-s1")
        (self.runs_dir / "E04-incompleto").mkdir()
        names = [run["name"] for run in load_group(self.runs_dir, "E04")]
        self.assertEqual(names, ["E04-h128-s1"])

    def test_error_when_no_run_matches(self):
        write_run(self.runs_dir, "E05-seq25-s1")
        with self.assertRaises(FileNotFoundError):
            load_group(self.runs_dir, "E04")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            main(["E04", "--runs-dir", str(self.runs_dir), "--out-dir", str(self.out_dir)])
        self.assertIn("nenhum run E04-*", str(caught.exception.code))
        self.assertFalse(self.out_dir.exists())


class TestExtraRuns(ReportTestCase):
    def test_extra_run_joins_the_table_first(self):
        write_run(self.runs_dir, "E00-base-s1")
        write_run(self.runs_dir, "E04-h128-s1", {"hidden_size": 128})
        with contextlib.redirect_stdout(io.StringIO()):
            main(["E04", "--runs-dir", str(self.runs_dir), "--out-dir", str(self.out_dir),
                  "--extra", str(self.runs_dir / "E00-base-s1")])
        markdown = (self.out_dir / "E04.md").read_text(encoding="utf-8")
        header, rows = table_rows(markdown)
        self.assertEqual([row[0] for row in rows], ["E00-base-s1", "E04-h128-s1"])
        self.assertIn("--extra", markdown)
        polylines = self.parse_svg("E04-val-chars.svg").iter(f"{SVG_NAMESPACE}polyline")
        self.assertEqual(len(list(polylines)), 2)

    def test_extra_without_config_is_an_error(self):
        write_run(self.runs_dir, "E04-h128-s1")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            main(["E04", "--runs-dir", str(self.runs_dir), "--out-dir", str(self.out_dir),
                  "--extra", str(self.runs_dir / "nao-existe")])
        self.assertIn("config.json", str(caught.exception.code))


class TestTable(ReportTestCase):
    def test_rows_in_natural_name_order(self):
        for hidden in (1024, 128, 512, 256):
            write_run(self.runs_dir, f"E04-h{hidden}-s1", {"hidden_size": hidden})
        header, rows = table_rows(format_table(load_group(self.runs_dir, "E04")))
        self.assertEqual(header[:2], ["run", "`hidden_size`"])
        self.assertEqual(
            [row[0] for row in rows],
            ["E04-h128-s1", "E04-h256-s1", "E04-h512-s1", "E04-h1024-s1"],
        )
        self.assertEqual([row[1] for row in rows], ["128", "256", "512", "1024"])

    def test_bpc_is_loss_over_ln2(self):
        write_run(self.runs_dir, "E04-h512-s1", summary={"best_val_loss": 1.0})
        header, rows = table_rows(format_table(load_group(self.runs_dir, "E04")))
        cell = rows[0][header.index("melhor bpc (trecho)")]
        self.assertEqual(cell, f"{1.0 / math.log(2):.3f}".replace(".", ","))
        self.assertEqual(cell, "1,443")

    def test_missing_evaluate_fields_show_dash(self):
        evaluated = {
            "best_val_loss": 1.6, "chars_seen": 604_000_000, "epochs": 30.123,
            "mean_chars_per_s": 84_200, "stop_reason": "max_minutes",
            "full_val_loss": 1.1, "full_val_bpc": 1.587, "full_val_bpc_folded": 1.5,
        }
        write_run(self.runs_dir, "E02-lower-s1", summary=evaluated)
        write_run(self.runs_dir, "E02-upper-s1", summary={"best_val_loss": 1.7})
        header, rows = table_rows(format_table(load_group(self.runs_dir, "E02")))
        full = header.index("bpc (validação inteira)")
        folded = header.index("bpc (caixa ignorada)")
        self.assertEqual((rows[0][full], rows[0][folded]), ("1,587", "1,500"))
        self.assertEqual((rows[1][full], rows[1][folded]), ("—", "—"))
        self.assertEqual(rows[0][header.index("caracteres vistos")], "604 M")
        self.assertEqual(rows[0][header.index("passadas")], "30,12")
        self.assertEqual(rows[0][header.index("caracteres/s")], "84,2 k")
        self.assertEqual(rows[1][header.index("parada")], "—")

    def test_evaluate_columns_absent_when_no_run_has_them(self):
        write_run(self.runs_dir, "E04-h512-s1")
        header, _ = table_rows(format_table(load_group(self.runs_dir, "E04")))
        self.assertNotIn("bpc (validação inteira)", header)
        self.assertNotIn("bpc (caixa ignorada)", header)

    def test_run_without_summary(self):
        run_dir = write_run(self.runs_dir, "E04-h512-s1")
        (run_dir / "summary.json").unlink()
        markdown = self.run_report()
        _, rows = table_rows(markdown)
        self.assertEqual(rows[0][1:], ["—"] * 5)

    def test_counts_use_the_same_format_in_every_run(self):
        # num_params de 7643 e de 23.5 mil saem os dois em k; hidden_size continua como está
        self.assertEqual(format_config_value({"num_params": 7643}, "num_params"), "7,64 k")
        self.assertEqual(format_config_value({"num_params": 23_461}, "num_params"), "23,5 k")
        self.assertEqual(format_config_value({"hidden_size": 1024}, "hidden_size"), "1024")

    def test_format_count(self):
        self.assertEqual(format_count(604_000_000), "604 M")
        self.assertEqual(format_count(1_000_000), "1 M")
        self.assertEqual(format_count(17_123_456), "17,1 M")
        self.assertEqual(format_count(84_200), "84,2 k")
        self.assertEqual(format_count(512), "512")


class TestWarnings(ReportTestCase):
    def test_different_machines(self):
        write_run(self.runs_dir, "E04-h128-s1", {"machine": "macOS-arm64 (Air M4)"})
        write_run(self.runs_dir, "E04-h512-s1", {"machine": "Linux-x86_64 (Intel)"})
        markdown = self.run_report()
        self.assertIn("máquinas diferentes", markdown)
        self.assertNotIn("commits diferentes", markdown)

    def test_different_commits(self):
        write_run(self.runs_dir, "E04-h128-s1", {"git_commit": "aaaaaaa111"})
        write_run(self.runs_dir, "E04-h512-s1", {"git_commit": "bbbbbbb222"})
        markdown = self.run_report()
        self.assertIn("commits diferentes", markdown)
        self.assertIn("`aaaaaaa`", markdown)
        self.assertNotIn("máquinas diferentes", markdown)

    def test_same_environment_has_no_warning(self):
        write_run(self.runs_dir, "E04-h128-s1", {"hidden_size": 128})
        write_run(self.runs_dir, "E04-h512-s1")
        self.assertNotIn("Aviso", self.run_report())


class TestCharts(ReportTestCase):
    def test_svgs_are_valid_with_one_polyline_per_run(self):
        for hidden in (128, 256, 512):
            write_run(self.runs_dir, f"E04-h{hidden}-s1", {"hidden_size": hidden})
        markdown = self.run_report()
        for name in ("E04-val-chars.svg", "E04-val-time.svg"):
            self.assertIn(f"]({name})", markdown)
            root = self.parse_svg(name)
            self.assertEqual(root.tag, f"{SVG_NAMESPACE}svg")
            polylines = root.findall(f"{SVG_NAMESPACE}polyline")
            self.assertEqual(len(polylines), 3)
            texts = [element.text for element in root.iter(f"{SVG_NAMESPACE}text")]
            for hidden in (128, 256, 512):
                self.assertIn(f"E04-h{hidden}-s1", texts)  # legenda

    def test_single_point_run_and_zero_range(self):
        # um ponto só: faixa zero nos dois eixos; precisa sair um SVG válido com o ponto visível
        write_run(self.runs_dir, "E04-h512-s1",
                  log_rows=[(500, 60, 800_000, 0.05, 2.0, 2.1, 84_000)])
        self.run_report()
        root = self.parse_svg("E04-val-chars.svg")
        polyline = root.find(f"{SVG_NAMESPACE}polyline")
        self.assertEqual(len(polyline.get("points").split()), 1)
        self.assertIsNotNone(root.find(f"{SVG_NAMESPACE}circle"))
        for coordinate in polyline.get("points").replace(",", " ").split():
            self.assertTrue(math.isfinite(float(coordinate)))

    def test_log_rows_without_val_loss_are_skipped(self):
        write_run(self.runs_dir, "E04-h512-s1",
                  log_rows=[(0, 0, 0, 0, None, None, None),
                            (500, 60, 800_000, 0.05, 2.0, 2.1, 84_000),
                            (1000, 120, 1_600_000, 0.1, 1.5, 1.6, 83_000)])
        self.run_report()
        polyline = self.parse_svg("E04-val-time.svg").find(f"{SVG_NAMESPACE}polyline")
        self.assertEqual(len(polyline.get("points").split()), 2)

    def write_diverged_group(self):
        """E06 com um run normal e dois que divergiram (stop_reason "diverged")."""
        diverged_summary = {
            "best_val_loss": float("nan"), "best_step": None, "best_elapsed_s": None,
            "steps": 600, "elapsed_s": 70, "chars_seen": 960_000,
            "epochs": 0.06, "mean_chars_per_s": 84_000, "stop_reason": "diverged",
        }
        # vem primeiro na ordem natural e já começa com NaN: quebrava data_range e nice_step
        write_run(self.runs_dir, "E06-adam0.001-s1", {"learning_rate": 0.001},
                  log_rows=[(500, 60, 800_000, 0.05, "nan", "nan", 84_000),
                            (600, 70, 960_000, 0.06, "inf", "inf", 84_000)],
                  summary=diverged_summary)
        write_run(self.runs_dir, "E06-adam0.002-s1")
        # diverge depois de uma avaliação boa: a polyline saía com "nan" nas coordenadas
        write_run(self.runs_dir, "E06-adam0.005-s1", {"learning_rate": 0.005},
                  log_rows=[(500, 60, 800_000, 0.05, 2.0, 2.1, 84_000),
                            (600, 70, 960_000, 0.06, "nan", "nan", 84_000)],
                  summary=dict(diverged_summary, best_val_loss=2.1, best_step=500, best_elapsed_s=60))

    def test_diverged_runs_give_finite_svg_coordinates(self):
        self.write_diverged_group()
        self.run_report("E06")
        for name in ("E06-val-chars.svg", "E06-val-time.svg"):
            root = self.parse_svg(name)
            polylines = root.findall(f"{SVG_NAMESPACE}polyline")
            # o run só com NaN/inf não tem pontos: fica só na legenda, como "(sem pontos)"
            self.assertEqual(len(polylines), 2)
            for polyline in polylines:
                for coordinate in polyline.get("points").replace(",", " ").split():
                    self.assertTrue(math.isfinite(float(coordinate)), f"{name}: {coordinate}")
            texts = [element.text for element in root.iter(f"{SVG_NAMESPACE}text")]
            self.assertIn("E06-adam0.001-s1 (sem pontos)", texts)
            for text in texts:
                self.assertNotIn("nan", text.lower())

    def test_diverged_run_keeps_only_finite_points(self):
        self.write_diverged_group()
        self.run_report("E06")
        root = self.parse_svg("E06-val-time.svg")
        point_counts = sorted(len(p.get("points").split()) for p in root.findall(f"{SVG_NAMESPACE}polyline"))
        self.assertEqual(point_counts, [1, 2])  # adam0.005: só a avaliação antes do NaN

    def test_nan_in_summary_shows_as_missing(self):
        self.write_diverged_group()
        header, rows = table_rows(self.run_report("E06"))
        best = header.index("melhor bpc (trecho)")
        cells = {row[0]: row for row in rows}
        self.assertEqual(cells["E06-adam0.001-s1"][best], "—")
        self.assertNotIn("nan", " ".join(" ".join(row) for row in rows).lower())


class TestAxis(unittest.TestCase):
    def test_round_ticks_cover_the_range(self):
        ticks, step = axis_ticks(1.23, 2.87)
        self.assertEqual(step, 0.5)
        self.assertEqual(ticks, [1.0, 1.5, 2.0, 2.5, 3.0])
        self.assertEqual(tick_labels(ticks, step), ["1,0", "1,5", "2,0", "2,5", "3,0"])

    def test_large_values_use_units(self):
        ticks, step = axis_ticks(0, 604_000_000)
        self.assertEqual(ticks[0], 0)
        self.assertGreaterEqual(ticks[-1], 604_000_000)
        self.assertEqual(tick_labels(ticks, step)[:3], ["0", "200 M", "400 M"])

    def test_zero_range(self):
        ticks, _ = axis_ticks(1.5, 1.5)
        self.assertLess(ticks[0], 1.5)
        self.assertGreater(ticks[-1], 1.5)
        ticks, _ = axis_ticks(0.0, 0.0)
        self.assertLess(ticks[0], ticks[-1])


if __name__ == "__main__":
    unittest.main()
