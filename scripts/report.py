"""Gera a tabela e as curvas de um experimento a partir das pastas dos runs.

Uso (a partir da raiz do repositório):
    python -m scripts.report E04
    python -m scripts.report E04 --runs-dir runs --out-dir relatorio
    python -m scripts.report E04 --extra runs/E00-base-s1   # inclui o run base na comparação

Lê runs/E04-*/ (config.json, log.csv e summary.json, no formato dos contratos
para experimentos do CLAUDE.md) e escreve em relatorio/:
    E04.md             tabela com uma linha por run, avisos e as duas imagens
    E04-val-chars.svg  bpc de validação × caracteres vistos
    E04-val-time.svg   bpc de validação × tempo em minutos
Usa só a biblioteca padrão: os SVG são escritos à mão.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

LN2 = math.log(2)
MISSING = "—"

# chaves do config.json que descrevem o ambiente, não a configuração do treino
ENVIRONMENT_KEYS = {"run_name", "git_commit", "machine", "python_version", "numpy_version"}

# como mostrar um valor null do config.json (o resto vira "—")
NULL_LABELS = {"train_chars": "tudo"}

# cores bem distintas, legíveis por daltônicos (Okabe e Ito), mais preto e cinza
PALETTE = [
    "#0072B2", "#D55E00", "#009E73", "#E69F00",
    "#CC79A7", "#56B4E9", "#000000", "#7F7F7F",
]

# geometria dos gráficos, em pixels
WIDTH, HEIGHT = 760, 440
LEFT, RIGHT, TOP, BOTTOM = 70, 210, 40, 60


# ---------------------------------------------------------------- leitura


def read_json(path):
    """Lê um JSON; arquivo ausente vira dict vazio (run sem summary, por exemplo)."""
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_number(text):
    """Célula do CSV: número, ou None se estiver vazia."""
    text = text.strip()
    return float(text) if text else None


def read_log(path):
    """Lê o log.csv como uma lista de dicts {coluna: número ou None}."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return [
            {column: parse_number(value or "") for column, value in row.items()}
            for row in csv.DictReader(file)
        ]


def read_run(run_dir):
    """Junta os três arquivos de uma pasta de run num dict."""
    return {
        "name": run_dir.name,
        "config": read_json(run_dir / "config.json"),
        "summary": read_json(run_dir / "summary.json"),
        "log": read_log(run_dir / "log.csv"),
    }


def natural_key(name):
    """Ordena 'E04-h128' antes de 'E04-h1024' (números comparados como números)."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def load_group(runs_dir, experiment_id):
    """Lê todos os runs <experiment_id>-*/ que têm config.json, ordenados pelo nome."""
    run_dirs = [
        path
        for path in Path(runs_dir).glob(f"{experiment_id}-*")
        if (path / "config.json").is_file()
    ]
    if not run_dirs:
        raise FileNotFoundError(
            f"nenhum run {experiment_id}-* com config.json em {runs_dir}"
        )
    run_dirs.sort(key=lambda path: natural_key(path.name))
    return [read_run(path) for path in run_dirs]


def load_extra_runs(paths):
    """Lê runs de fora do prefixo (por exemplo, o run base compartilhado por vários experimentos)."""
    runs = []
    for path in map(Path, paths):
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"{path} não tem config.json")
        runs.append(read_run(path))
    return runs


def varying_config_keys(runs):
    """Chaves do config.json cujo valor muda entre os runs (na ordem em que aparecem)."""
    keys = []
    for run in runs:
        for key in run["config"]:
            if key not in keys and key not in ENVIRONMENT_KEYS:
                keys.append(key)

    def distinct_values(key):
        # [presente?, valor] distingue chave ausente de chave com valor null
        return {
            json.dumps([key in run["config"], run["config"].get(key)], sort_keys=True)
            for run in runs
        }

    return [key for key in keys if len(distinct_values(key)) > 1]


# ---------------------------------------------------------------- formatação


def format_decimal(value, decimals):
    """Número com vírgula decimal, como no resto do relatório: 1.2345 -> '1,23'."""
    return f"{value:.{decimals}f}".replace(".", ",")


def format_significant(value):
    """Três algarismos significativos, sem zeros inúteis: 84.23 -> '84,2'; 1.0 -> '1'."""
    if value == 0:
        return "0"
    decimals = max(0, 2 - math.floor(math.log10(abs(value))))
    text = format_decimal(value, decimals)
    if "," in text:
        text = text.rstrip("0").rstrip(",")
    return text


def format_count(value):
    """Contagens grandes em milhões ou milhares: 604e6 -> '604 M'; 84200 -> '84,2 k'."""
    for scale, unit in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            return f"{format_significant(value / scale)} {unit}"
    return format_significant(value)


# chaves que são contagens: sempre em k/M, para os runs de uma tabela ficarem no mesmo formato
COUNT_KEYS = {"num_params", "num_train_chars", "num_val_chars", "train_chars", "eval_chars"}


def format_config_value(config, key):
    """Valor de uma chave do config.json pronto para a tabela."""
    if key not in config:
        return MISSING
    value = config[key]
    if value is None:
        return NULL_LABELS.get(key, MISSING)
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, int):
        return format_count(value) if key in COUNT_KEYS or abs(value) >= 10_000 else str(value)
    if isinstance(value, float):
        return f"{value:g}".replace(".", ",")
    if isinstance(value, str):
        return value
    return json.dumps(value)


def bpc(loss):
    """Bits por caractere a partir da perda em nats."""
    return loss / LN2


def summary_cell(run, key, formatter):
    """Uma chave do summary.json formatada, ou '—' se o run não a tem (ou se é NaN/inf)."""
    value = run["summary"].get(key)
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return MISSING
    return formatter(value)


def table_columns(runs):
    """Lista de (cabeçalho, função run -> texto da célula) para a tabela."""
    columns = [("run", lambda run: run["name"])]
    for key in varying_config_keys(runs):
        columns.append((f"`{key}`", lambda run, key=key: format_config_value(run["config"], key)))

    columns.append(
        ("melhor bpc (trecho)",
         lambda run: summary_cell(run, "best_val_loss", lambda loss: format_decimal(bpc(loss), 3)))
    )
    # as métricas do evaluate.py só viram coluna se algum run as tiver
    optional_metrics = [
        ("full_val_bpc", "bpc (validação inteira)"),
        ("full_val_bpc_folded", "bpc (caixa ignorada)"),
    ]
    for key, header in optional_metrics:
        if any(key in run["summary"] for run in runs):
            columns.append(
                (header, lambda run, key=key: summary_cell(run, key, lambda v: format_decimal(v, 3)))
            )

    columns += [
        ("caracteres vistos", lambda run: summary_cell(run, "chars_seen", format_count)),
        ("passadas", lambda run: summary_cell(run, "epochs", lambda v: format_decimal(v, 2))),
        ("caracteres/s", lambda run: summary_cell(run, "mean_chars_per_s", format_count)),
        ("parada", lambda run: summary_cell(run, "stop_reason", str)),
    ]
    return columns


def markdown_cell(text):
    """Escapa a barra vertical, que quebraria a tabela."""
    return text.replace("|", "\\|")


def format_table(runs):
    """Tabela Markdown com uma linha por run."""
    columns = table_columns(runs)
    header = "| " + " | ".join(name for name, _ in columns) + " |"
    # texto à esquerda (nome do run, motivo da parada), números à direita
    left_aligned = {"run", "parada"}
    separator = "|" + "".join(
        "---|" if name in left_aligned else "---:|" for name, _ in columns
    )
    rows = [
        "| " + " | ".join(markdown_cell(cell(run)) for _, cell in columns) + " |"
        for run in runs
    ]
    return "\n".join([header, separator] + rows)


def group_by_value(runs, key, unknown, shorten=None):
    """{valor: [nomes dos runs]} para uma chave do config.json."""
    groups = {}
    for run in runs:
        value = run["config"].get(key)
        if not value:
            value = unknown
        elif shorten:
            value = shorten(value)
        groups.setdefault(value, []).append(run["name"])
    return groups


def describe_groups(groups):
    return "; ".join(f"`{value}` ({', '.join(names)})" for value, names in groups.items())


def environment_warnings(runs):
    """Avisos quando os runs vêm de máquinas ou commits diferentes."""
    warnings = []
    machines = group_by_value(runs, "machine", "desconhecida")
    if len(machines) > 1:
        warnings.append(
            "**Aviso:** os runs vieram de máquinas diferentes: "
            f"{describe_groups(machines)}. Tempos e caracteres/s de máquinas "
            "diferentes não se comparam (protocolo, passo 4)."
        )
    commits = group_by_value(runs, "git_commit", "desconhecido", shorten=lambda c: c[:7])
    if len(commits) > 1:
        warnings.append(
            "**Aviso:** os runs vieram de commits diferentes: "
            f"{describe_groups(commits)}. Confira se o código mudou entre eles."
        )
    return warnings


def format_markdown(runs, experiment_id, runs_dir, chart_files, extra_names=()):
    """O E04.md inteiro: título, tabela, legenda das colunas, avisos e imagens."""
    command = f"python -m scripts.report {experiment_id}"
    source = f"`{runs_dir}/{experiment_id}-*/`"
    if extra_names:
        command += "".join(f" --extra {runs_dir}/{name}" for name in extra_names)
        source += " e " + ", ".join(f"`{runs_dir}/{name}/`" for name in extra_names)
    lines = [
        f"# {experiment_id}",
        "",
        f"Gerado por `{command}` a partir de {source} ({len(runs)} runs).",
        "",
        format_table(runs),
        "",
        "*Melhor bpc (trecho)*: menor perda de validação durante o treino, medida nos "
        "primeiros `eval_chars` caracteres da validação, em bits por caractere "
        "(perda / ln 2). *Validação inteira* e *caixa ignorada* vêm do `evaluate.py` "
        "(`--fold-case`). *Passadas*: passadas pelo texto de treino. "
        "*Caracteres/s*: média do treino, sem o tempo de avaliação. "
        f"{MISSING} = o run não tem o campo.",
        "",
    ]
    for warning in environment_warnings(runs):
        lines += [f"> {warning}", ""]
    for title, filename in chart_files:
        lines += [f"![{title}]({filename})", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- eixos


def nice_step(raw_step):
    """Arredonda um passo para cima, para 1, 2 ou 5 × 10^k."""
    exponent = math.floor(math.log10(raw_step))
    fraction = raw_step / 10**exponent
    for nice in (1, 2, 5, 10):
        if fraction <= nice + 1e-9:
            return nice * 10**exponent


def axis_ticks(low, high, target_count=5):
    """Marcas redondas que cobrem [low, high]; devolve (marcas, passo)."""
    if high == low:
        # faixa zero (um ponto só, ou valores iguais): abre uma margem em volta
        padding = abs(low) * 0.1 or 1.0
        low, high = low - padding, high + padding
    step = nice_step((high - low) / (target_count - 1))
    first = math.floor(low / step + 1e-9)
    last = math.ceil(high / step - 1e-9)
    # round tira o ruído de ponto flutuante (0.30000000000000004); + 0.0 tira o -0.0
    ticks = [round(index * step, 12) + 0.0 for index in range(first, last + 1)]
    return ticks, step


def tick_labels(ticks, step):
    """Rótulos das marcas; usa k/M/G quando os valores são grandes ('200 M')."""
    largest = max(abs(tick) for tick in ticks)
    scale, unit = 1, ""
    for candidate_scale, candidate_unit in ((1e9, " G"), (1e6, " M"), (1e3, " k")):
        if largest >= candidate_scale:
            scale, unit = candidate_scale, candidate_unit
            break
    decimals = max(0, -math.floor(math.log10(step / scale) + 1e-9))
    return [
        format_decimal(tick / scale, decimals) + (unit if tick != 0 else "")
        for tick in ticks
    ]


# ---------------------------------------------------------------- SVG


def is_finite_number(value):
    """True para números de verdade; False para None, NaN e ±inf."""
    return value is not None and math.isfinite(value)


def curve_points(run, x_column, x_divisor):
    """Pontos (x, bpc de validação) do log.csv de um run.

    Linhas com NaN ou inf (run que divergiu, stop_reason "diverged") ficam de
    fora: no SVG, "nan" invalida a polyline, e min()/max() com NaN quebram os eixos.
    """
    return [
        (row[x_column] / x_divisor, bpc(row["val_loss"]))
        for row in run["log"]
        if is_finite_number(row.get(x_column)) and is_finite_number(row.get("val_loss"))
    ]


def data_range(values, default):
    return (min(values), max(values)) if values else default


def svg_text(x, y, text, anchor="middle", extra=""):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{extra}>'
        f"{escape(text)}</text>"
    )


def draw_chart(title, x_title, y_title, series):
    """Desenha um gráfico de linhas. series: lista de (nome, cor, pontos). Devolve o SVG."""
    plot_width = WIDTH - LEFT - RIGHT
    plot_height = HEIGHT - TOP - BOTTOM
    all_points = [point for _, _, points in series for point in points]

    # o eixo x começa em 0 (caracteres e tempo); o eixo y se ajusta aos dados
    x_low, x_high = data_range([x for x, _ in all_points], (0.0, 1.0))
    x_ticks, x_step = axis_ticks(min(0.0, x_low), x_high)
    y_ticks, y_step = axis_ticks(*data_range([y for _, y in all_points], (0.0, 1.0)))

    def to_pixel(x, y):
        px = LEFT + (x - x_ticks[0]) / (x_ticks[-1] - x_ticks[0]) * plot_width
        py = TOP + plot_height - (y - y_ticks[0]) / (y_ticks[-1] - y_ticks[0]) * plot_height
        return px, py

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="sans-serif" font-size="12">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
        svg_text(LEFT + plot_width / 2, TOP - 16, title, extra=' font-size="14" font-weight="bold"'),
    ]

    # grade, marcas e rótulos
    for tick, label in zip(x_ticks, tick_labels(x_ticks, x_step)):
        px, _ = to_pixel(tick, y_ticks[0])
        parts.append(f'<line x1="{px:.1f}" y1="{TOP}" x2="{px:.1f}" y2="{TOP + plot_height}" stroke="#e5e5e5"/>')
        parts.append(f'<line x1="{px:.1f}" y1="{TOP + plot_height}" x2="{px:.1f}" y2="{TOP + plot_height + 5}" stroke="#333"/>')
        parts.append(svg_text(px, TOP + plot_height + 19, label))
    for tick, label in zip(y_ticks, tick_labels(y_ticks, y_step)):
        _, py = to_pixel(x_ticks[0], tick)
        parts.append(f'<line x1="{LEFT}" y1="{py:.1f}" x2="{LEFT + plot_width}" y2="{py:.1f}" stroke="#e5e5e5"/>')
        parts.append(f'<line x1="{LEFT - 5}" y1="{py:.1f}" x2="{LEFT}" y2="{py:.1f}" stroke="#333"/>')
        parts.append(svg_text(LEFT - 8, py + 4, label, anchor="end"))
    parts.append(f'<rect x="{LEFT}" y="{TOP}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#333"/>')

    # títulos dos eixos
    parts.append(svg_text(LEFT + plot_width / 2, HEIGHT - 16, x_title))
    y_middle = TOP + plot_height / 2
    parts.append(svg_text(18, y_middle, y_title, extra=f' transform="rotate(-90 18 {y_middle:.1f})"'))

    # uma polyline por run; um run de um ponto só ganha também um círculo, para aparecer
    for name, color, points in series:
        if not points:
            continue
        pixels = [to_pixel(x, y) for x, y in points]
        coordinates = " ".join(f"{px:.1f},{py:.1f}" for px, py in pixels)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coordinates}"/>')
        if len(pixels) == 1:
            px, py = pixels[0]
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{color}"/>')

    # legenda à direita do gráfico
    legend_x = LEFT + plot_width + 16
    for index, (name, color, points) in enumerate(series):
        y = TOP + 10 + index * 20
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 22}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        label = name if points else f"{name} (sem pontos)"
        parts.append(svg_text(legend_x + 28, y + 4, label, anchor="start"))

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def chart_series(runs, x_column, x_divisor):
    """(nome, cor, pontos) de cada run; as cores seguem a ordem da tabela."""
    return [
        (run["name"], PALETTE[index % len(PALETTE)], curve_points(run, x_column, x_divisor))
        for index, run in enumerate(runs)
    ]


# ---------------------------------------------------------------- principal


def write_report(runs, experiment_id, runs_dir, out_dir, extra_names=()):
    """Escreve o .md e os dois SVG em out_dir; devolve os caminhos escritos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_title = "bpc de validação (trecho)"
    charts = [
        (f"{experiment_id}-val-chars.svg",
         f"{experiment_id}: bpc de validação × caracteres vistos",
         draw_chart(f"{experiment_id}: bpc de validação × caracteres vistos",
                    "caracteres vistos", y_title, chart_series(runs, "chars_seen", 1))),
        (f"{experiment_id}-val-time.svg",
         f"{experiment_id}: bpc de validação × tempo",
         draw_chart(f"{experiment_id}: bpc de validação × tempo",
                    "tempo real (minutos)", y_title, chart_series(runs, "elapsed_s", 60))),
    ]
    written = []
    for filename, _, svg in charts:
        path = out_dir / filename
        path.write_text(svg, encoding="utf-8")
        written.append(path)

    chart_files = [(title, filename) for filename, title, _ in charts]
    markdown_path = out_dir / f"{experiment_id}.md"
    markdown_path.write_text(
        format_markdown(runs, experiment_id, runs_dir, chart_files, extra_names), encoding="utf-8"
    )
    return [markdown_path] + written


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Tabela e curvas SVG de um experimento.")
    parser.add_argument("experiment_id", help="prefixo dos runs, por exemplo E04 (lê E04-*/)")
    parser.add_argument("--runs-dir", default="runs", help="pasta com as pastas dos runs")
    parser.add_argument("--out-dir", default="relatorio", help="onde escrever o .md e os SVG")
    parser.add_argument("--extra", action="append", default=[], metavar="PASTA",
                        help="pasta de um run de fora do prefixo a incluir (pode repetir)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        extra = load_extra_runs(args.extra)
        runs = extra + load_group(args.runs_dir, args.experiment_id)
    except FileNotFoundError as error:
        sys.exit(f"erro: {error}")
    extra_names = [run["name"] for run in extra]
    for path in write_report(runs, args.experiment_id, args.runs_dir, Path(args.out_dir), extra_names):
        print(f"Escrito {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
