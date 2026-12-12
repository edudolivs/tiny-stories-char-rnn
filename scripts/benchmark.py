"""Mede quantos caracteres por segundo o treino processa em cada tamanho de modelo (E01).

Uso (a partir da raiz do repositório):
    python -m scripts.benchmark                                   # grade do E01, ~3 min
    python -m scripts.benchmark --hidden-sizes 512 --batch-sizes 32 --seconds 60
    python -m scripts.benchmark --out relatorio/E01-benchmark.csv

Cada configuração repete o passo de treino do train.py (forward, backward,
clipping e Adam, com a SingleRNN quando o lote é 1) sobre índices aleatórios,
por `--seconds` segundos depois de alguns passos de aquecimento. O conteúdo do
texto não muda o tempo das contas, então não é preciso ler um arquivo.

A tabela mostra os caracteres por segundo e quantos milhões de caracteres
cabem em 20 min (um run de experimento) e em 2 h (o treino final). Para ver a
perda de velocidade quando o Air esquenta, rode uma configuração por vários
minutos (--seconds 600) ou olhe a coluna chars_per_s do log.csv de um run longo.
"""

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np

from charrnn.optim import clip_gradients
from scripts.train import ModelRunner, make_model, make_optimizer

COLUMNS = ("hidden_size", "batch_size", "vocab_size", "seq_length", "steps", "seconds", "chars_per_s")
EXPERIMENT_MINUTES = 20
FINAL_MINUTES = 120


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Caracteres por segundo do passo de treino, por configuração.")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 128], help="1 = SingleRNN")
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[39, 65],
                        help="39 = minúsculas, 65 = com maiúsculas (TinyStories)")
    parser.add_argument("--seq-length", type=int, default=50)
    parser.add_argument("--seconds", type=float, default=3.0, help="tempo medido por configuração")
    parser.add_argument("--warmup-steps", type=int, default=3, help="passos antes de medir")
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=None, help="também grava os resultados neste CSV")
    args = parser.parse_args(argv)
    sizes = [*args.hidden_sizes, *args.batch_sizes, *args.vocab_sizes, args.seq_length]
    if min(sizes) < 1:
        parser.error("tamanhos precisam ser >= 1")
    if args.seconds <= 0 or args.warmup_steps < 0:
        parser.error("--seconds precisa ser > 0 e --warmup-steps >= 0")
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


def benchmark(args, clock=time.perf_counter, report=None):
    """Mede todas as combinações; devolve uma lista de dicts com as COLUMNS."""
    rows = []
    for vocab_size in args.vocab_sizes:
        for batch_size in args.batch_sizes:
            for hidden_size in args.hidden_sizes:
                step = make_training_step(hidden_size, batch_size, vocab_size, args.seq_length, args.clip, args.seed)
                steps, seconds = measure(step, args.seconds, args.warmup_steps, clock)
                row = {
                    "hidden_size": hidden_size,
                    "batch_size": batch_size,
                    "vocab_size": vocab_size,
                    "seq_length": args.seq_length,
                    "steps": steps,
                    "seconds": seconds,
                    "chars_per_s": steps * batch_size * args.seq_length / seconds,
                }
                rows.append(row)
                if report is not None:
                    report(row)
    return rows


def millions_in(chars_per_s, minutes):
    return chars_per_s * minutes * 60 / 1e6


def format_row(row):
    chars_per_s = row["chars_per_s"]
    return (
        f"| {row['hidden_size']} | {row['batch_size']} | {row['vocab_size']} | {chars_per_s:,.0f} "
        f"| {1000 * row['seconds'] / row['steps']:.1f} "
        f"| {millions_in(chars_per_s, EXPERIMENT_MINUTES):,.0f} | {millions_in(chars_per_s, FINAL_MINUTES):,.0f} |"
    )


TABLE_HEADER = (
    "| H | B | V | caracteres/s | ms por passo "
    f"| milhões em {EXPERIMENT_MINUTES} min | milhões em {FINAL_MINUTES // 60} h |\n"
    "|---|---|---|---|---|---|---|"
)


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def machine_description():
    """A mesma descrição de máquina do config.json dos runs, mais as versões."""
    return (f"{platform.platform()} ({platform.processor()}), Python {platform.python_version()}, "
            f"NumPy {np.__version__}")


def main(argv=None):
    args = parse_args(argv)
    total = len(args.hidden_sizes) * len(args.batch_sizes) * len(args.vocab_sizes)
    print(f"Máquina: {machine_description()}")
    print(f"{total} configurações × {args.seconds:g} s, seq_length {args.seq_length}, Adam, clipping {args.clip:g}\n")
    print(TABLE_HEADER)
    rows = benchmark(args, report=lambda row: print(format_row(row), flush=True))
    if args.out:
        write_csv(rows, args.out)
        print(f"\nResultados em {args.out}")


if __name__ == "__main__":
    main(sys.argv[1:])
