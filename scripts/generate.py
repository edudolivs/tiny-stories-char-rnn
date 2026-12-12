"""Gera texto com o modelo de um run, numa ou em várias temperaturas.

Uso (a partir da raiz do repositório):
    python -m scripts.generate runs/E09-final-s1 --prime "Once upon a time" --temperature 0.8 --length 500
    python -m scripts.generate runs/dev-names-s1 --temperature 0.5 1.0 1.5 --length 300

O primeiro argumento é a pasta do run (usa o best.npz dela) ou o caminho de um
checkpoint. Com várias temperaturas, todas usam a mesma seed: a diferença entre
as amostras vem só da temperatura (C16).
"""

import argparse
import sys

from charrnn.checkpoint import load_model
from charrnn.rnn import SingleRNN
from charrnn.sampling import sample
from charrnn.text import normalize_newlines, normalize_unicode


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Gera texto com o modelo de um run.")
    parser.add_argument("run", help="pasta do run (lê best.npz) ou arquivo de checkpoint")
    parser.add_argument("--prime", default="", help="texto que o modelo lê antes de gerar")
    parser.add_argument("--temperature", type=float, nargs="+", default=[1.0],
                        help="uma ou mais temperaturas > 0 (padrão: 1.0)")
    parser.add_argument("--length", type=int, default=500, help="caracteres gerados por amostra")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if args.length < 0:
        parser.error("--length precisa ser >= 0")
    if any(temperature <= 0 for temperature in args.temperature):
        parser.error("--temperature precisa ser > 0")
    return args


def clean_prime(prime, vocab):
    """Passa o prime pela mesma normalização do texto de treino.

    Aspas curvas, travessões e acentos viram os símbolos do vocabulário, e um
    modelo treinado em minúsculas recebe o prime em minúsculas. Caracteres que
    continuam fora do vocabulário levantam ValueError, com a lista deles.
    """
    prime = normalize_unicode(normalize_newlines(prime))
    if not any(char.isupper() for char in vocab.chars):
        prime = prime.lower()
    unknown = sorted(set(prime) - set(vocab.chars))
    if unknown:
        raise ValueError(f"o prime tem caracteres fora do vocabulário do modelo: {unknown!r}")
    return prime


def generate(model, vocab, prime, temperatures, length, seed):
    """Uma amostra por temperatura: lista de (temperatura, texto gerado sem o prime)."""
    return [
        (temperature, sample(model, vocab, length, temperature=temperature, prime=prime, seed=seed))
        for temperature in temperatures
    ]


def main(argv=None):
    args = parse_args(argv)
    try:
        # a SingleRNN basta: a amostragem anda um caractere por vez
        model, vocab, config = load_model(args.run, SingleRNN)
        prime = clean_prime(args.prime, vocab)
    except (OSError, ValueError) as error:
        sys.exit(f"erro: {error}")

    name = config.get("run_name", args.run)
    for temperature, text in generate(model, vocab, prime, args.temperature, args.length, args.seed):
        print(f"=== {name} | temperatura {temperature:g} | seed {args.seed} ===")
        print(prime + text)
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
