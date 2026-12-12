"""Baixa um dataset, limpa o texto e imprime estatísticas.

Uso (a partir da raiz do repositório):
    python -m scripts.prepare_data names
    python -m scripts.prepare_data alice
    python -m scripts.prepare_data tinystories --lowercase
    python -m scripts.prepare_data tinystories --max-chars 3000000

O texto baixado fica sem alteração em data/raw/<nome>.txt (e não é baixado de
novo se já existir). O texto limpo vai para data/processed/<nome>.txt, com
maiúsculas, ou data/processed/<nome>-lower.txt com --lowercase: as duas
variantes coexistem (E02).
"""

import argparse
import sys
import urllib.request
from pathlib import Path

from charrnn.text import (
    clean_text,
    join_stories,
    normalize_newlines,
    strip_gutenberg_boilerplate,
    text_stats,
    truncate_at_boundary,
)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# vocabulário esperado de cada variante, sem dígitos (ver allowed_chars)
TARGET_VOCAB_SIZE = {"lower": 40, "upper": 65}
NUM_DIGITS = 10
DOWNLOAD_TIMEOUT_S = 60


def gutenberg_url(book_id):
    return f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"


# Cada dataset tem uma URL e um formato, que decide o passo 1 da limpeza:
# "plain" não tem nada a remover, "gutenberg" tem cabeçalho e rodapé,
# "tinystories" tem o separador <|endoftext|>.
DATASETS = {
    "names": {
        "url": "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt",
        "format": "plain",
    },
    "alice": {"url": gutenberg_url(11), "format": "gutenberg"},
    "frankenstein": {"url": gutenberg_url(84), "format": "gutenberg"},
    "sherlock": {"url": gutenberg_url(1661), "format": "gutenberg"},
    "pride": {"url": gutenberg_url(1342), "format": "gutenberg"},
    "shakespeare": {
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "format": "plain",
    },
    "tinystories": {
        # usamos a validação (~19 MB), não o treino (~1,9 GB)
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
        "format": "tinystories",
    },
}


def download(url, destination):
    """Baixa url para destination, a menos que o arquivo já exista."""
    if destination.exists():
        print(f"Usando arquivo já baixado: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Baixando {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "charrnn-prepare-data"})
    # sem timeout, uma conexão que para de responder deixaria o script parado para sempre
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
        content = response.read()
    # escreve num arquivo temporário e renomeia, para um download interrompido
    # não deixar um arquivo pela metade que seria reaproveitado depois
    partial = destination.with_suffix(".part")
    partial.write_bytes(content)
    partial.rename(destination)


def apply_format_step(text, dataset_format, max_chars):
    """Passo 1: o que depende da origem do texto."""
    text = normalize_newlines(text)
    if dataset_format == "tinystories":
        return join_stories(text, max_chars)
    if dataset_format == "gutenberg":
        text = strip_gutenberg_boilerplate(text)
    return truncate_at_boundary(text, max_chars)


def describe_char(ch):
    """Mostra caracteres invisíveis de um jeito legível ('\\n', 'espaço')."""
    if ch == "\n":
        return "'\\n'"
    if ch == " ":
        return "espaço"
    return repr(ch)


def processed_path_for(dataset, lowercase):
    """data/processed/<dataset>.txt (com maiúsculas) ou <dataset>-lower.txt."""
    suffix = "-lower" if lowercase else ""
    return PROCESSED_DIR / f"{dataset}{suffix}.txt"


def target_vocab_size(lowercase, keep_digits):
    """Meta do aviso de vocabulário: depende da caixa e dos dígitos."""
    target = TARGET_VOCAB_SIZE["lower" if lowercase else "upper"]
    return target + NUM_DIGITS if keep_digits else target


def print_stats(raw_text, clean, discarded, target_vocab_size):
    """Passo 6: imprime tamanho, vocabulário, frequências e descartes."""
    stats = text_stats(clean)
    total = stats["num_chars"]
    print()
    print(f"Tamanho bruto:  {len(raw_text):>12,} caracteres")
    print(f"Tamanho limpo:  {total:>12,} caracteres")
    print(f"Vocabulário:    {stats['vocab_size']:>12} símbolos (meta: ~{target_vocab_size})")
    print("Símbolos:      ", "".join(sorted(stats["char_counts"])).replace("\n", "\\n"))

    print("\nFrequência por caractere:")
    for ch, count in stats["char_counts"].most_common():
        print(f"  {describe_char(ch):>8}  {count:>10,}  {100 * count / total:6.2f}%")

    total_discarded = sum(discarded.values())
    print(f"\nCaracteres descartados: {total_discarded:,} ({len(discarded)} tipos distintos)")
    for ch, count in discarded.most_common():
        print(f"  {describe_char(ch):>8}  U+{ord(ch):04X}  {count:>10,}")

    if stats["vocab_size"] > target_vocab_size:
        print(f"\nAviso: vocabulário acima de {target_vocab_size} símbolos.")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Baixa e limpa um dataset de texto.")
    parser.add_argument("dataset", choices=sorted(DATASETS), help="nome do dataset")
    parser.add_argument(
        "--keep-digits", action="store_true", help="mantém os dígitos 0-9 no vocabulário"
    )
    parser.add_argument(
        "--lowercase",
        action="store_true",
        help="passa tudo para minúsculas e grava <dataset>-lower.txt (padrão: mantém maiúsculas)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="corta o texto bruto neste tamanho (sem partir uma história no meio)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dataset = DATASETS[args.dataset]

    raw_path = RAW_DIR / f"{args.dataset}.txt"
    download(dataset["url"], raw_path)
    raw_text = raw_path.read_text(encoding="utf-8-sig")  # -sig descarta o BOM do Gutenberg

    text = apply_format_step(raw_text, dataset["format"], args.max_chars)
    clean, discarded = clean_text(text, keep_digits=args.keep_digits, lowercase=args.lowercase)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed_path = processed_path_for(args.dataset, args.lowercase)
    processed_path.write_text(clean, encoding="utf-8")
    print(f"Texto limpo salvo em {processed_path}")

    print_stats(raw_text, clean, discarded, target_vocab_size(args.lowercase, args.keep_digits))


if __name__ == "__main__":
    main(sys.argv[1:])
