"""Perda: softmax, entropia cruzada e as métricas derivadas dela.

Todas as funções trabalham no último eixo, então servem para um caractere
`(V,)`, uma sequência `(T, V)` ou um lote de sequências `(B, T, V)`.
"""

import math

import numpy as np

from charrnn.text import one_hot


# [C06] Softmax estável: subtrair o maior logit não muda o resultado e impede exp() de estourar
def softmax(logits):
    """Logits com forma S + (V,) → probabilidades com a mesma forma (somam 1 no último eixo)."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


# [C07] Entropia cruzada: -log da probabilidade dada ao caractere certo, média sobre todos os caracteres
def cross_entropy(probs, targets):
    """Perda média por caractere.

    `probs` tem forma S + (V,) e `targets` (índices inteiros) tem forma S.
    Devolve um float: a média de -log probs[..., alvo] sobre os S caracteres.
    """
    targets = np.asarray(targets)
    target_probs = np.take_along_axis(probs, targets[..., np.newaxis], axis=-1)[..., 0]
    return float(-np.mean(np.log(target_probs)))


# [C07] Gradiente da entropia cruzada média em relação aos logits: (probs - one_hot) / N
def cross_entropy_grad_logits(probs, targets):
    """Derivada de `cross_entropy(softmax(logits), targets)` em relação aos logits.

    Mesma forma de `probs`. A divisão por N (número de caracteres) vem da média.
    """
    targets = np.asarray(targets)
    num_chars = targets.size
    return (probs - one_hot(targets, probs.shape[-1])) / num_chars


def perplexity(loss):
    """exp(perda): o número de caracteres entre os quais o modelo está 'em dúvida'."""
    return math.exp(loss)


def bits_per_char(loss):
    """Perda em bits (log na base 2) em vez de nats: perda / ln 2."""
    return loss / math.log(2)
