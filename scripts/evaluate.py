"""Mede a perda na validação inteira com o melhor checkpoint de cada run.

Uso (a partir da raiz do repositório):
    python -m scripts.evaluate runs/E04-h512-s1
    python -m scripts.evaluate runs/E02-* --fold-case

Para cada pasta de run: carrega o best.npz, refaz a validação a partir do texto
do config gravado no best.npz (os últimos 10%, como no treino), percorre-a inteira com
iterate_eval_chunks e acrescenta ao summary.json, sem apagar as outras chaves:
    full_val_loss        perda média por caractere (nats)
    full_val_bpc         a mesma perda em bits por caractere
    full_val_bpc_folded  só com --fold-case: bpc ignorando a caixa das letras (C01)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from charrnn.batches import iterate_eval_chunks, train_val_split
from charrnn.checkpoint import load_model
from charrnn.losses import bits_per_char
from charrnn.rnn import BatchedRNN
from charrnn.text import Vocabulary


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Perda na validação inteira, no best.npz de cada run.")
    parser.add_argument("runs", nargs="+", help="pastas de run (runs/<run-name>)")
    parser.add_argument("--fold-case", action="store_true",
                        help="também mede o bpc ignorando maiúsculas/minúsculas (compara as variantes do E02)")
    parser.add_argument("--data", default=None,
                        help="texto limpo; padrão: o `data` do config gravado no best.npz")
    return parser.parse_args(argv)


# ---------------------------------------------------------------- dados


def load_validation(data_path, vocab, expected_chars=None):
    """Refaz a validação do treino: o texto inteiro codificado e a sua cauda de 10%.

    O vocabulário do checkpoint precisa ser o do texto (ele foi montado com o texto
    inteiro); se o arquivo foi regenerado com outra variante, a validação mudaria
    sem aviso, então isso é um erro. `expected_chars` é o `num_val_chars` do config.
    """
    text = Path(data_path).read_text(encoding="utf-8")
    text_vocab = Vocabulary.from_text(text)
    if text_vocab != vocab:
        raise ValueError(
            f"{data_path} tem outro vocabulário que o do checkpoint ({text_vocab.size} × {vocab.size} "
            "símbolos): o texto mudou desde o treino"
        )
    _, val = train_val_split(vocab.encode(text))
    if expected_chars is not None and len(val) != expected_chars:
        raise ValueError(
            f"a validação de {data_path} tem {len(val)} caracteres, mas o run usou {expected_chars}: "
            "o texto mudou desde o treino"
        )
    return val


# ---------------------------------------------------------------- caixa das letras


def case_folding(vocab):
    """Índices do vocabulário → índices do vocabulário sem maiúsculas.

    Devolve (fold_index, folded_size): `fold_index[i]` é a posição de
    `vocab.chars[i].lower()` entre os símbolos em minúsculas. Num vocabulário só
    com minúsculas, é a identidade.
    """
    folded_chars = sorted({char.lower() for char in vocab.chars})
    position = {char: index for index, char in enumerate(folded_chars)}
    fold_index = np.array([position[char.lower()] for char in vocab.chars])
    return fold_index, len(folded_chars)


# [C01] Caixa ignorada: P(a) + P(A) vira a probabilidade de "a", e o alvo "A" vira "a"
def folded_loss_sum(probs, targets, fold_index, folded_size):
    """Soma das perdas (nats) contra o alvo em minúsculas, juntando as probabilidades de cada par.

    `probs` (..., V) são as probabilidades do modelo e `targets` (...) os alvos
    originais. Assim um modelo com maiúsculas e um em minúsculas são medidos no
    mesmo texto em minúsculas, com o mesmo número de alvos.
    """
    folding_matrix = np.zeros((len(fold_index), folded_size))
    folding_matrix[np.arange(len(fold_index)), fold_index] = 1.0
    folded_probs = probs @ folding_matrix  # (..., V_folded): cada coluna soma a letra e a sua maiúscula
    folded_targets = fold_index[targets]
    picked = np.take_along_axis(folded_probs, folded_targets[..., None], axis=-1)[..., 0]
    return float(-np.log(picked).sum())


# ---------------------------------------------------------------- avaliação


def evaluate_full(model, val_data, folding=None):
    """Percorre a validação inteira e devolve {perda, perda sem caixa (ou None), alvos}.

    O percurso é o da avaliação periódica do train.py (iterate_eval_chunks: fluxos
    contíguos em paralelo, estado levado adiante dentro de cada fluxo), agora no
    trecho todo. `model` é uma BatchedRNN; `folding` é o resultado de case_folding(vocab),
    ou None para não medir a perda sem caixa.
    """
    hidden = None
    loss_sum, folded_sum, num_targets = 0.0, 0.0, 0
    for inputs, targets in iterate_eval_chunks(val_data):
        if hidden is None:
            hidden = np.zeros((inputs.shape[0], model.hidden_size))
        loss, hidden, cache = model.forward(inputs, targets, hidden)
        loss_sum += loss * targets.size
        num_targets += targets.size
        if folding is not None:
            folded_sum += folded_loss_sum(cache["probs"], targets, *folding)
    return {
        "loss": loss_sum / num_targets,
        "folded_loss": folded_sum / num_targets if folding is not None else None,
        "num_targets": num_targets,
    }


def evaluate_run(run_dir, fold_case=False, data_path=None):
    """Avalia um run e atualiza o summary.json dele; devolve as chaves acrescentadas."""
    run_dir = Path(run_dir)
    model, vocab, config = load_model(run_dir, BatchedRNN)
    val = load_validation(data_path or config["data"], vocab, config.get("num_val_chars"))
    result = evaluate_full(model, val, case_folding(vocab) if fold_case else None)

    added = {"full_val_loss": result["loss"], "full_val_bpc": bits_per_char(result["loss"])}
    if fold_case:
        added["full_val_bpc_folded"] = bits_per_char(result["folded_loss"])
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    summary.update(added)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return added, result["num_targets"]


def main(argv=None):
    args = parse_args(argv)
    failed = False
    for run_dir in args.runs:
        try:
            added, num_targets = evaluate_run(run_dir, args.fold_case, args.data)
        except (OSError, ValueError, KeyError) as error:
            print(f"{run_dir}: erro: {error}", file=sys.stderr)
            failed = True
            continue
        folded = f" | sem caixa {added['full_val_bpc_folded']:.4f} bpc" if "full_val_bpc_folded" in added else ""
        print(f"{run_dir}: {num_targets:,} caracteres | perda {added['full_val_loss']:.4f} | "
              f"{added['full_val_bpc']:.4f} bpc{folded}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
