"""Texto: limpeza, vocabulário e conversão entre caracteres e índices.

Primeira metade: os passos de limpeza do plano (1 a 5) e as estatísticas
(passo 6, `text_stats`). Segunda metade: `Vocabulary` (encode/decode) e
`one_hot`.
"""

import string
import unicodedata
from collections import Counter

import numpy as np

GUTENBERG_START = "*** START OF"
GUTENBERG_END = "*** END OF"
END_OF_TEXT = "<|endoftext|>"

PUNCTUATION = ".,;:!?'\"-()"

# Caracteres trocados antes de normalizar: aspas curvas viram aspas retas e
# todos os tipos de travessão viram hífen.
CHAR_REPLACEMENTS = {
    "‘": "'",  # aspa simples de abertura
    "’": "'",  # aspa simples de fechamento (e apóstrofo tipográfico)
    "‚": "'",
    "‛": "'",
    "′": "'",  # sinal de minuto, usado como apóstrofo
    "´": "'",  # acento agudo solto
    "`": "'",
    "“": '"',  # aspa dupla de abertura
    "”": '"',  # aspa dupla de fechamento
    "„": '"',
    "‟": '"',
    "″": '"',
    "«": '"',  # aspas angulares
    "»": '"',
    "‐": "-",  # hífen
    "‑": "-",  # hífen sem quebra
    "‒": "-",  # traço numérico
    "–": "-",  # meia-risca
    "—": "-",  # travessão
    "―": "-",  # barra horizontal
    "−": "-",  # sinal de menos
}


def allowed_chars(keep_digits=False, lowercase=False):
    """Conjunto de caracteres que sobrevivem à limpeza.

    Com maiúsculas (o padrão) são 65 símbolos; com `lowercase`, 39. Os dígitos somam 10.
    """
    letters = string.ascii_lowercase if lowercase else string.ascii_letters
    chars = set(letters) | {" ", "\n"} | set(PUNCTUATION)
    if keep_digits:
        chars |= set(string.digits)
    return chars


def normalize_newlines(text):
    """Converte quebras de linha do Windows (\\r\\n) e do Mac antigo (\\r) em \\n."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def strip_gutenberg_boilerplate(text):
    """Passo 1 (Gutenberg): mantém só o livro, entre as linhas *** START OF e *** END OF.

    As linhas de marcação também saem. Sem marcadores, o texto volta inteiro.
    """
    start = text.find(GUTENBERG_START)
    if start != -1:
        # o livro começa na linha seguinte à do marcador
        line_end = text.find("\n", start)
        text = text[line_end + 1:] if line_end != -1 else ""
    end = text.find(GUTENBERG_END)
    if end != -1:
        text = text[:end]
    return text


def replace_end_of_text(text):
    """Passo 1 (TinyStories): troca o separador <|endoftext|> por uma linha em branco."""
    return text.replace(END_OF_TEXT, "\n\n")


def join_stories(text, max_chars=None):
    """Passo 1 (TinyStories): troca <|endoftext|> por linha em branco e corta em max_chars.

    O corte fica no fim da última história inteira que cabe em max_chars (medido
    no texto já com as linhas em branco). Cortar na última linha em branco não
    serve aqui: algumas histórias têm uma linha em branco no meio.
    """
    if max_chars is None:
        return replace_end_of_text(text)
    stories = text.split(END_OF_TEXT)
    kept, size = [], 0
    for story in stories:
        added = len(story) + (2 if kept else 0)  # 2 = a linha em branco entre duas histórias
        if size + added > max_chars:
            break
        kept.append(story)
        size += added
    if not kept:  # nem a primeira história cabe: corta no meio dela
        return replace_end_of_text(text)[:max_chars]
    return "\n\n".join(kept)


def truncate_at_boundary(text, max_chars):
    """Passo 1 (Gutenberg e textos sem formato especial): corta em max_chars.

    Recua até a última linha em branco antes do limite, para não partir um
    parágrafo; se não houver nenhuma, corta exatamente em max_chars. O
    TinyStories usa join_stories, que corta no fim de uma história.
    """
    if max_chars is None or len(text) <= max_chars:
        return text
    cut = text.rfind("\n\n", 0, max_chars)
    return text[:cut] if cut > 0 else text[:max_chars]


def normalize_unicode(text):
    """Passo 2: aspas curvas → retas, travessões → hífen, remove acentos.

    A decomposição NFKD separa cada letra acentuada em letra + acento
    ("é" → "e" + "´") e expande formas de compatibilidade ("…" → "...");
    depois descartamos os acentos (marcas combinantes).
    """
    for original, replacement in CHAR_REPLACEMENTS.items():
        text = text.replace(original, replacement)
    decomposed = unicodedata.normalize("NFKD", text)
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    # tabs e outros espaços viram espaço comum; \n fica como está
    return "".join(" " if ch.isspace() and ch != "\n" else ch for ch in without_accents)


def filter_allowed_chars(text, keep_digits=False, lowercase=False):
    """Passo 4: remove o que não está no vocabulário permitido.

    Devolve o texto filtrado e um Counter com quantas vezes cada caractere foi
    descartado (usado nas estatísticas do passo 6).
    """
    allowed = allowed_chars(keep_digits, lowercase)
    kept = []
    discarded = Counter()
    for ch in text:
        if ch in allowed:
            kept.append(ch)
        else:
            discarded[ch] += 1
    return "".join(kept), discarded


def collapse_whitespace(text):
    """Passo 5: junta espaços repetidos e limita a 2 quebras de linha seguidas.

    Também tira espaços no começo e no fim de cada linha e do texto todo.
    """
    lines = [" ".join(line.split()) for line in text.split("\n")]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip("\n") + "\n"


def clean_text(text, keep_digits=False, lowercase=False):
    """Passos 2 a 5 em ordem. Devolve (texto_limpo, Counter_de_descartados).

    Por padrão as maiúsculas ficam; `lowercase=True` faz o passo 3 (tudo em minúsculas).
    """
    text = normalize_newlines(text)
    text = normalize_unicode(text)
    if lowercase:
        text = text.lower()
    text, discarded = filter_allowed_chars(text, keep_digits, lowercase)
    text = collapse_whitespace(text)
    return text, discarded


def text_stats(text):
    """Passo 6: tamanho, vocabulário e frequência de cada caractere."""
    counts = Counter(text)
    return {
        "num_chars": len(text),
        "vocab_size": len(counts),
        "char_counts": counts,
    }


# [C01] Modelagem por caractere: cada caractere do texto limpo é um símbolo do vocabulário
class Vocabulary:
    """Lista ordenada de caracteres; a posição de cada caractere é o seu índice."""

    def __init__(self, chars):
        # [C02] Ordem fixa (sorted): o mesmo texto sempre gera os mesmos índices
        self.chars = sorted(set(chars))
        self.char_to_index = {ch: index for index, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        """Vocabulário com todos os caracteres distintos que aparecem no texto."""
        return cls(text)

    @property
    def size(self):
        return len(self.chars)

    def __len__(self):
        return self.size

    def __eq__(self, other):
        return isinstance(other, Vocabulary) and self.chars == other.chars

    def __repr__(self):
        return f"Vocabulary({''.join(self.chars)!r})"

    def encode(self, text):
        """Texto → array 1D de índices inteiros (int64)."""
        unknown = set(text) - set(self.char_to_index)
        if unknown:
            raise ValueError(f"caracteres fora do vocabulário: {sorted(unknown)!r}")
        return np.array([self.char_to_index[ch] for ch in text], dtype=np.int64)

    def decode(self, indices):
        """Índices (lista ou array de inteiros) → texto."""
        return "".join(self.chars[int(index)] for index in indices)


# [C02] One-hot: o índice i vira um vetor de tamanho V com 1 na posição i e 0 no resto
def one_hot(indices, vocab_size):
    """Índices com forma qualquer S → array float64 de forma S + (vocab_size,)."""
    indices = np.asarray(indices)
    return np.eye(vocab_size)[indices]
