"""Mede quantos caracteres por segundo o treino processa em cada tamanho de modelo (E01).

Uso (a partir da raiz do repositório):
    python -m scripts.benchmark                                   # grade do E01, ~3 min
    python -m scripts.benchmark --hidden-sizes 512 --batch-sizes 32 --seconds 60
    python -m scripts.benchmark --out relatorio/E01-benchmark.csv  # grava também E01-benchmark.json

Cada configuração repete o passo de treino do train.py (forward, backward,
clipping e Adam, com a SingleRNN quando o lote é 1) sobre índices aleatórios,
depois de alguns passos de aquecimento. O conteúdo do texto não muda o tempo
das contas, então não é preciso ler um arquivo.

A grade roda duas vezes, na ordem direta e na inversa, com metade de `--seconds`
em cada passada. Assim uma deriva lenta de velocidade (o Air esquentando)
pesa igual em todas as configurações, e a diferença entre as duas passadas dá
uma ideia do ruído da medição. V fica no laço mais interno, para os dois
vocabulários de cada (H, B) rodarem lado a lado.

Além do treino, mede a avaliação periódica (evaluate_loss do train.py, com os
padrões --eval-every e --eval-chars), que também conta no --max-minutes. A
tabela mostra:
    caracteres/s de treino     comparável à coluna chars_per_s do log.csv
    caracteres/s efetivos      com o tempo das avaliações; é o que um run processa
    milhões em 20 min e 2 h    a partir dos efetivos (um experimento e o treino final)

Esta grade mede a velocidade "a frio" (poucos segundos por configuração). A
perda de velocidade quando o Air esquenta sai de um run longo do train.py, na
coluna chars_per_s do log.csv (uma linha a cada --eval-every passos):
    python -m scripts.train --max-minutes 15 --run-name E01-heat-s1
"""

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from charrnn.optim import clip_gradients
from scripts import train
from scripts.train import ModelRunner, evaluate_loss, make_evaluator, make_model, make_optimizer

COLUMNS = (
    "hidden_size", "batch_size", "vocab_size", "seq_length", "steps", "seconds", "chars_per_s",
    "pass_spread", "eval_seconds", "effective_chars_per_s",
)
EXPERIMENT_MINUTES = 20
FINAL_MINUTES = 120
TRAIN_DEFAULTS = train.parse_args(["--run-name", "benchmark"])  # os mesmos padrões do train.py


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Caracteres por segundo do treino, por configuração.")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 128], help="1 = SingleRNN")
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[39, 65],
                        help="39 = minúsculas, 65 = com maiúsculas (TinyStories)")
    parser.add_argument("--seq-length", type=int, default=TRAIN_DEFAULTS.seq_length)
    parser.add_argument("--seconds", type=float, default=6.0,
                        help="tempo de treino medido por configuração, somando as duas passadas")
    parser.add_argument("--warmup-steps", type=int, default=3, help="passos antes de medir, em cada passada")
    parser.add_argument("--eval-every", type=int, default=TRAIN_DEFAULTS.eval_every)
    parser.add_argument("--eval-chars", type=int, default=TRAIN_DEFAULTS.eval_chars,
                        help="0 = não mede a avaliação")
    parser.add_argument("--clip", type=float, default=TRAIN_DEFAULTS.clip)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=None, help="também grava os resultados neste CSV (e um .json ao lado)")
    args = parser.parse_args(argv)
    sizes = [*args.hidden_sizes, *args.batch_sizes, *args.vocab_sizes, args.seq_length, args.eval_every]
    if min(sizes) < 1:
        parser.error("tamanhos precisam ser >= 1")
    if args.seconds <= 0 or args.warmup_steps < 0 or args.eval_chars < 0:
        parser.error("--seconds precisa ser > 0, --warmup-steps e --eval-chars >= 0")
    return args


def make_training_step(hidden_size, batch_size, vocab_size, seq_length, clip, seed):
    """Função sem argumentos que faz um passo de treino como o do train.py."""
    model = make_model(vocab_size, hidden_size, batch_size, seed)
    runner = ModelRunner(model, batch_size)
    optimizer = make_optimizer("adam", 0.002)
    rng = np.random.default_rng(seed)
    state = {"hidden": runner.zero_hidden()}

    def step():
        # dados novos a cada passo, como lotes que avançam pelo texto
        batch = rng.integers(vocab_size, size=(batch_size, seq_length + 1))
        _, state["hidden"], cache = runner.train_forward(batch[:, :-1], batch[:, 1:], state["hidden"])
        grads = runner.backward(cache)
        clip_gradients(grads, clip)
        optimizer.update(runner.params, grads)

    step.model = model  # para os testes conferirem a classe e os pesos
    return step


def measure(step, seconds, warmup_steps, clock=time.perf_counter):
    """Roda `step` até passar `seconds` (pelo menos um passo). Devolve (passos, segundos)."""
    for _ in range(warmup_steps):
        step()
    steps = 0
    start = clock()
    elapsed = 0.0
    while steps == 0 or elapsed < seconds:
        step()
        steps += 1
        elapsed = clock() - start
    return steps, elapsed


def measure_evaluation(hidden_size, vocab_size, eval_chars, seed, clock=time.perf_counter):
    """Segundos de uma avaliação periódica (evaluate_loss) com eval_chars caracteres."""
    if eval_chars == 0:
        return 0.0
    model = make_model(vocab_size, hidden_size, 1, seed)
    val = np.random.default_rng(seed).integers(vocab_size, size=eval_chars + 1)
    start = clock()
    evaluate_loss(make_evaluator(model), val, eval_chars)
    return clock() - start


def configurations(args):
    """Ordem das configurações: V no laço mais interno, para os dois V de cada (H, B) ficarem lado a lado."""
    return [
        (hidden_size, batch_size, vocab_size)
        for batch_size in args.batch_sizes
        for hidden_size in args.hidden_sizes
        for vocab_size in args.vocab_sizes
    ]


def effective_chars_per_s(chars_per_step, seconds_per_step, eval_every, eval_seconds):
    """Caracteres por segundo de relógio, contando uma avaliação a cada eval_every passos."""
    return chars_per_step * eval_every / (seconds_per_step * eval_every + eval_seconds)


def benchmark(args, clock=time.perf_counter, report=None):
    """Mede todas as combinações; devolve uma lista de dicts com as COLUMNS, na ordem de configurations."""
    configs = configurations(args)
    steps_of = {config: make_training_step(*config, args.seq_length, args.clip, args.seed) for config in configs}
    passes = {config: [] for config in configs}  # (passos, segundos) de cada passada
    # ordem direta e depois inversa: uma deriva lenta pesa igual em todas as configurações
    for order in (configs, configs[::-1]):
        for config in order:
            passes[config].append(measure(steps_of[config], args.seconds / 2, args.warmup_steps, clock))
    eval_seconds = {
        (hidden_size, vocab_size): measure_evaluation(hidden_size, vocab_size, args.eval_chars, args.seed, clock)
        for hidden_size, vocab_size in dict.fromkeys((h, v) for h, _, v in configs)
    }
    rows = []
    for hidden_size, batch_size, vocab_size in configs:
        chars_per_step = batch_size * args.seq_length
        measured = passes[(hidden_size, batch_size, vocab_size)]
        steps = sum(s for s, _ in measured)
        seconds = sum(t for _, t in measured)
        per_pass = [s * chars_per_step / t for s, t in measured]
        evaluation = eval_seconds[(hidden_size, vocab_size)]
        row = {
            "hidden_size": hidden_size,
            "batch_size": batch_size,
            "vocab_size": vocab_size,
            "seq_length": args.seq_length,
            "steps": steps,
            "seconds": seconds,
            "chars_per_s": steps * chars_per_step / seconds,
            "pass_spread": abs(per_pass[0] - per_pass[1]) / np.mean(per_pass),
            "eval_seconds": evaluation,
            "effective_chars_per_s": effective_chars_per_s(chars_per_step, seconds / steps,
                                                           args.eval_every, evaluation),
        }
        rows.append(row)
        if report is not None:
            report(row)
    return rows


def millions_in(chars_per_s, minutes):
    return chars_per_s * minutes * 60 / 1e6


def format_number(value, decimals=0):
    """Número no formato do relatório: ponto nos milhares e vírgula nos decimais."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def format_row(row):
    return (
        f"| {row['hidden_size']} | {row['batch_size']} | {row['vocab_size']} "
        f"| {format_number(row['chars_per_s'])} | {format_number(100 * row['pass_spread'], 1)}% "
        f"| {format_number(row['eval_seconds'], 2)} | {format_number(row['effective_chars_per_s'])} "
        f"| {format_number(millions_in(row['effective_chars_per_s'], EXPERIMENT_MINUTES))} "
        f"| {format_number(millions_in(row['effective_chars_per_s'], FINAL_MINUTES))} |"
    )


TABLE_HEADER = (
    "| H | B | V | caracteres/s de treino | diferença entre passadas | s por avaliação "
    f"| caracteres/s efetivos | milhões em {EXPERIMENT_MINUTES} min | milhões em {FINAL_MINUTES // 60} h |\n"
    "|---|---|---|---|---|---|---|---|---|"
)


def run_metadata(args):
    """O que identifica a medição: máquina e versões como no config.json dos runs, e os parâmetros."""
    return {
        "machine": f"{platform.platform()} ({platform.processor()})",
        "git_commit": train.git_commit(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "seconds": args.seconds,
        "warmup_steps": args.warmup_steps,
        "seq_length": args.seq_length,
        "eval_every": args.eval_every,
        "eval_chars": args.eval_chars,
        "clip": args.clip,
        "seed": args.seed,
    }


def write_results(rows, metadata, path):
    """Grava o CSV em `path` e os metadados num .json com o mesmo nome."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    metadata = run_metadata(args)
    total = len(configurations(args))
    print(f"Máquina: {metadata['machine']}, Python {metadata['python_version']}, NumPy {metadata['numpy_version']}")
    print(f"{total} configurações × {args.seconds:g} s (duas passadas), seq_length {args.seq_length}, Adam, "
          f"clipping {args.clip:g}; avaliação de {format_number(args.eval_chars)} caracteres a cada {args.eval_every} passos\n")
    print("Medindo (a tabela sai no fim, depois das duas passadas)...\n", flush=True)
    rows = benchmark(args)
    print(TABLE_HEADER)
    for row in rows:
        print(format_row(row))
    if args.out:
        write_results(rows, metadata, args.out)
        print(f"\nResultados em {args.out} e {Path(args.out).with_suffix('.json')}")


if __name__ == "__main__":
    main(sys.argv[1:])
