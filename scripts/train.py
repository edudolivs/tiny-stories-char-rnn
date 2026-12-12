"""Treina a RNN de caracteres e grava tudo numa pasta de run.

Uso (a partir da raiz do repositório):
    python -m scripts.train --data data/processed/names.txt --batch-size 1 --run-name dev-names-s1
    python -m scripts.train --hidden-size 512 --max-minutes 20 --run-name E04-h512-s1

A pasta runs/<run-name>/ recebe config.json, log.csv, summary.json e, quando
existirem charrnn/checkpoint.py e charrnn/sampling.py, best.npz e samples.txt.
O formato de cada arquivo está em "Contratos para experimentos" no CLAUDE.md.

Com --batch-size 1 o modelo é a SingleRNN; com lotes maiores, a BatchedRNN.
"""

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from charrnn.batches import iterate_batches, train_val_split
from charrnn.optim import SGD, Adagrad, Adam, clip_gradients
from charrnn.rnn import BatchedRNN, SingleRNN, count_params
from charrnn.text import Vocabulary

OPTIMIZERS = {"sgd": SGD, "adagrad": Adagrad, "adam": Adam}
# taxas da Configuração base; o SGD não tem uma, então exige --learning-rate
DEFAULT_LEARNING_RATES = {"adagrad": 0.1, "adam": 0.002}

LOG_COLUMNS = ("step", "elapsed_s", "chars_seen", "epoch", "train_loss", "val_loss", "chars_per_s")
SAMPLE_LENGTH = 200

# Avaliação: fixos, e não ligados a --batch-size e --seq-length, para que runs com lotes
# e sequências diferentes (E05, E07) sejam medidos exatamente do mesmo jeito.
EVAL_STREAMS = 32  # fluxos contíguos avaliados em paralelo pela BatchedRNN
EVAL_CHUNK = 100  # caracteres por pedaço; com o estado levado adiante, não muda a perda


# ---------------------------------------------------------------- argumentos


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Treina a RNN de caracteres.")
    parser.add_argument("--data", default="data/processed/tinystories.txt", help="texto limpo")
    parser.add_argument("--train-chars", type=int, default=None,
                        help="usa só os primeiros N caracteres do treino (a validação não muda)")
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--seq-length", type=int, default=50, help="passos de BPTT")
    parser.add_argument("--batch-size", type=int, default=32, help="1 = SingleRNN")
    parser.add_argument("--optimizer", choices=sorted(OPTIMIZERS), default="adam")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="padrão: 0.002 no Adam, 0.1 no Adagrad")
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--eval-every", type=int, default=500, help="passos entre avaliações")
    parser.add_argument("--eval-chars", type=int, default=200_000,
                        help="caracteres do começo da validação usados nas avaliações")
    parser.add_argument("--sample-every", type=int, default=1000, help="0 desliga as amostras")
    parser.add_argument("--max-minutes", type=float, default=20.0, help="limite de tempo real")
    parser.add_argument("--max-steps", type=int, default=None, help="limite de passos (testes)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run-name", required=True, help="ex.: E04-h512-s1")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args(argv)
    args.learning_rate = resolve_learning_rate(parser, args)
    for name in ("hidden_size", "seq_length", "batch_size", "eval_every", "eval_chars"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} precisa ser >= 1")
    return args


def resolve_learning_rate(parser, args):
    """A taxa dada, ou a da Configuração base para o otimizador escolhido."""
    if args.learning_rate is not None:
        return args.learning_rate
    if args.optimizer not in DEFAULT_LEARNING_RATES:
        parser.error(f"--optimizer {args.optimizer} precisa de --learning-rate")
    return DEFAULT_LEARNING_RATES[args.optimizer]


# ---------------------------------------------------------------- dados


def load_data(path, train_chars):
    """Texto limpo → (vocabulário, treino, validação), como arrays de índices.

    O vocabulário sai do texto inteiro e a validação é separada antes do corte
    de --train-chars, então ela é a mesma em todos os runs do mesmo arquivo.
    """
    text = Path(path).read_text(encoding="utf-8")
    vocab = Vocabulary.from_text(text)
    train, val = train_val_split(vocab.encode(text))
    if train_chars is not None:
        if train_chars < 2:
            raise ValueError("--train-chars precisa ser >= 2")
        train = train[:train_chars]
    return vocab, train, val


# ---------------------------------------------------------------- modelo


class ModelRunner:
    """Dá à SingleRNN (sem lotes) e à BatchedRNN (com lotes) a mesma interface de treino.

    Os lotes de iterate_batches têm forma (B, T); a SingleRNN recebe a linha 0,
    com forma (T,), e o estado oculto (H,).
    """

    def __init__(self, model, batch_size):
        self.model = model
        self.batch_size = batch_size
        self.unbatched = isinstance(model, SingleRNN)

    @property
    def params(self):
        return self.model.params

    def zero_hidden(self):
        if self.unbatched:
            return np.zeros(self.model.hidden_size)
        return np.zeros((self.batch_size, self.model.hidden_size))

    def train_forward(self, inputs, targets, hidden):
        if self.unbatched:
            return self.model.forward(inputs[0], targets[0], hidden)
        return self.model.forward(inputs, targets, hidden)

    def backward(self, cache):
        return self.model.backward(cache)


def make_model(vocab_size, hidden_size, batch_size, seed):
    """SingleRNN com --batch-size 1; BatchedRNN com lotes maiores."""
    if batch_size == 1:
        return SingleRNN(vocab_size, hidden_size, seed=seed)
    return BatchedRNN(vocab_size, hidden_size, seed=seed)


def make_optimizer(name, learning_rate):
    return OPTIMIZERS[name](learning_rate=learning_rate)


# ---------------------------------------------------------------- avaliação


def make_evaluator(model):
    """BatchedRNN que usa os MESMOS arrays de pesos do modelo treinado.

    O otimizador altera os pesos no lugar, então o avaliador sempre vê os pesos atuais.
    Como SingleRNN e BatchedRNN fazem a mesma conta (tests/test_equivalence.py), a
    validação é medida do mesmo jeito qualquer que seja a classe usada no treino.
    """
    evaluator = BatchedRNN(model.vocab_size, model.hidden_size)
    evaluator.params = model.params
    return evaluator


def evaluate_loss(evaluator, val_data, eval_chars, streams=EVAL_STREAMS, chunk=EVAL_CHUNK):
    """Perda média no começo da validação (até eval_chars alvos).

    O trecho é dividido em `streams` fluxos contíguos, avaliados em paralelo em pedaços
    de `chunk` caracteres, com o estado levado adiante dentro de cada fluxo (C09), como
    nos lotes do treino (C04). Cada fluxo começa com estado zero, e o resto do fim do
    trecho que não forma um pedaço completo fica de fora (menos de streams × chunk).
    Com validação curta, usa menos fluxos e pedaços menores.
    """
    segment = val_data[: eval_chars + 1]
    if len(segment) < 2:
        raise ValueError("validação curta demais para avaliar")
    num_targets = len(segment) - 1
    streams = max(1, min(streams, num_targets // chunk))
    chunk = min(chunk, num_targets // streams)
    hidden = np.zeros((streams, evaluator.hidden_size))
    total_loss, total_chars = 0.0, 0
    for inputs, targets in iterate_batches(segment, streams, chunk):
        loss, hidden, _ = evaluator.forward(inputs, targets, hidden)
        total_loss += loss * targets.size
        total_chars += targets.size
    return total_loss / total_chars


# ---------------------------------------------------------------- pasta do run


def git_commit():
    """Commit atual do repositório, ou 'desconhecido' fora de um repositório git."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "desconhecido"
    return result.stdout.strip()


def build_config(args, vocab, params, train, val):
    """Conteúdo do config.json: as flags e o ambiente do run (nomes do contrato)."""
    return {
        "run_name": args.run_name,
        "data": args.data,
        "train_chars": args.train_chars,
        "hidden_size": args.hidden_size,
        "seq_length": args.seq_length,
        "batch_size": args.batch_size,
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "clip": args.clip,
        "eval_every": args.eval_every,
        "eval_chars": args.eval_chars,
        "sample_every": args.sample_every,
        "max_minutes": args.max_minutes,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "git_commit": git_commit(),
        "vocab_size": vocab.size,
        "num_params": count_params(params),
        "num_train_chars": int(len(train)),
        "num_val_chars": int(len(val)),
        "machine": f"{platform.platform()} ({platform.processor()})",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }


class RunWriter:
    """Escreve os arquivos de runs/<run-name>/ conforme o treino avança."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True)  # falha se já existe: não sobrescreve resultados
        self.log_path = self.run_dir / "log.csv"
        with self.log_path.open("w", newline="") as log_file:
            csv.writer(log_file).writerow(LOG_COLUMNS)

    def write_json(self, name, data):
        (self.run_dir / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def append_log(self, row):
        with self.log_path.open("a", newline="") as log_file:
            csv.writer(log_file).writerow(format_log_value(row[column]) for column in LOG_COLUMNS)

    def append_sample(self, step, text):
        with (self.run_dir / "samples.txt").open("a", encoding="utf-8") as samples:
            samples.write(f"=== passo {step} ===\n{text}\n\n")


def format_log_value(value):
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else str(value)
    return str(value)


# ---------------------------------------------------------------- ganchos da Nicole


def make_checkpoint_hook(run_dir, model, vocab, config):
    """Salva best.npz com charrnn.checkpoint.save_checkpoint, se o módulo já existir."""
    try:
        from charrnn.checkpoint import save_checkpoint
    except ImportError:
        print("Aviso: charrnn/checkpoint.py ainda não existe; best.npz não será salvo.")
        return None
    return lambda: save_checkpoint(Path(run_dir) / "best.npz", model.params, vocab, config)


def make_sample_hook(model, vocab, seed):
    """Gera uma amostra com charrnn.sampling.sample, se o módulo já existir."""
    try:
        from charrnn.sampling import sample
    except ImportError:
        print("Aviso: charrnn/sampling.py ainda não existe; samples.txt não será escrito.")
        return None
    return lambda step: sample(model, vocab, SAMPLE_LENGTH, temperature=1.0, seed=seed + step)


# ---------------------------------------------------------------- loop de treino


class TrainState:
    """Contadores do treino e o que muda entre duas linhas do log."""

    def __init__(self):
        self.step = 0
        self.chars_seen = 0
        self.train_seconds = 0.0
        self.best_val_loss = None
        self.best_step = None
        self.best_elapsed_s = None
        self.last_logged_step = None
        self.reset_window()

    def reset_window(self):
        self.window_loss_sum = 0.0
        self.window_steps = 0
        self.window_chars = 0
        self.window_seconds = 0.0


def train_loop(runner, optimizer, train_data, val_data, args, writer,
               save_best=None, make_sample=None, clock=time.perf_counter, evaluator=None):
    """Treina até o limite de tempo, de passos, divergir ou Ctrl+C; devolve o summary."""
    if evaluator is None:
        evaluator = make_evaluator(runner.model)
    state = TrainState()
    start = clock()
    max_seconds = args.max_minutes * 60 if args.max_minutes is not None else math.inf
    stop_reason = None

    def log_evaluation(train_loss):
        """Mede a validação, escreve uma linha no log e guarda o melhor modelo."""
        val_loss = evaluate_loss(evaluator, val_data, args.eval_chars)
        elapsed = clock() - start
        row = {
            "step": state.step,
            "elapsed_s": elapsed,
            "chars_seen": state.chars_seen,
            "epoch": state.chars_seen / len(train_data),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "chars_per_s": state.window_chars / state.window_seconds if state.window_seconds > 0 else 0.0,
        }
        writer.append_log(row)
        print_progress(row)
        # [C15] O melhor modelo é o de menor perda na VALIDAÇÃO: a de treino continua caindo quando ele começa a decorar
        if math.isfinite(val_loss) and (state.best_val_loss is None or val_loss < state.best_val_loss):
            state.best_val_loss = val_loss
            state.best_step = state.step
            state.best_elapsed_s = elapsed
            if save_best is not None:
                save_best()
        state.last_logged_step = state.step
        state.reset_window()

    try:
        while stop_reason is None:
            # [C09] Estado zerado no começo de cada passada: no fim dela, a linha b não continua o texto (C04)
            hidden = runner.zero_hidden()
            for inputs, targets in iterate_batches(train_data, args.batch_size, args.seq_length):
                step_start = clock()
                loss, last_hidden, cache = runner.train_forward(inputs, targets, hidden)
                if not math.isfinite(loss):
                    stop_reason = "diverged"
                    state.window_loss_sum, state.window_steps = math.nan, 1
                    break
                grads = runner.backward(cache)
                clip_gradients(grads, args.clip)
                optimizer.update(runner.params, grads)
                # [C09] BPTT truncado: o estado final deste lote é o inicial do seguinte (a linha b continua o texto),
                # mas o gradiente não atravessa a fronteira, porque o lote anterior já foi atualizado
                hidden = last_hidden

                seconds = clock() - step_start
                state.step += 1
                chars = args.batch_size * args.seq_length
                state.chars_seen += chars
                state.train_seconds += seconds
                state.window_loss_sum += loss
                state.window_steps += 1
                state.window_chars += chars
                state.window_seconds += seconds

                if state.step % args.eval_every == 0:
                    log_evaluation(state.window_loss_sum / state.window_steps)
                if make_sample is not None and args.sample_every and state.step % args.sample_every == 0:
                    writer.append_sample(state.step, make_sample(state.step))
                if args.max_steps is not None and state.step >= args.max_steps:
                    stop_reason = "max_steps"
                elif clock() - start >= max_seconds:
                    stop_reason = "max_minutes"
                if stop_reason is not None:
                    break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("\nInterrompido (Ctrl+C); fechando o run.")

    # última linha do log, a menos que o passo final já tenha sido avaliado
    if state.window_steps > 0 or state.last_logged_step != state.step:
        train_loss = state.window_loss_sum / state.window_steps if state.window_steps else math.nan
        log_evaluation(train_loss)

    elapsed = clock() - start
    return {
        "best_val_loss": state.best_val_loss,
        "best_step": state.best_step,
        "best_elapsed_s": state.best_elapsed_s,
        "steps": state.step,
        "elapsed_s": elapsed,
        "chars_seen": state.chars_seen,
        "epochs": state.chars_seen / len(train_data),
        "mean_chars_per_s": state.chars_seen / state.train_seconds if state.train_seconds > 0 else 0.0,
        "stop_reason": stop_reason,
    }


def print_progress(row):
    val_bpc = row["val_loss"] / math.log(2)
    print(
        f"passo {row['step']:>7} | {row['elapsed_s'] / 60:6.1f} min | "
        f"treino {row['train_loss']:.3f} | validação {row['val_loss']:.3f} ({val_bpc:.3f} bpc) | "
        f"{row['chars_per_s']:,.0f} car/s",
        flush=True,
    )


# ---------------------------------------------------------------- principal


def main(argv=None):
    args = parse_args(argv)
    try:
        vocab, train_data, val_data = load_data(args.data, args.train_chars)
        model = make_model(vocab.size, args.hidden_size, args.batch_size, args.seed)
        # confere já aqui que há texto para pelo menos um lote (erro claro antes de criar a pasta)
        iterate_batches(train_data, args.batch_size, args.seq_length)
    except (OSError, ValueError) as error:
        sys.exit(f"erro: {error}")

    run_dir = Path(args.runs_dir) / args.run_name
    if run_dir.exists():
        sys.exit(f"erro: {run_dir} já existe; escolha outro --run-name ou apague a pasta")
    writer = RunWriter(run_dir)
    config = build_config(args, vocab, model.params, train_data, val_data)
    writer.write_json("config.json", config)
    print(f"Run {args.run_name}: V = {vocab.size}, {config['num_params']:,} parâmetros, "
          f"{len(train_data):,} caracteres de treino, {len(val_data):,} de validação")

    runner = ModelRunner(model, args.batch_size)
    optimizer = make_optimizer(args.optimizer, args.learning_rate)
    summary = train_loop(
        runner, optimizer, train_data, val_data, args, writer,
        save_best=make_checkpoint_hook(run_dir, model, vocab, config),
        make_sample=make_sample_hook(model, vocab, args.seed) if args.sample_every else None,
    )
    writer.write_json("summary.json", summary)
    print(f"Fim ({summary['stop_reason']}): melhor validação {summary['best_val_loss']} "
          f"no passo {summary['best_step']}; resultados em {run_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
