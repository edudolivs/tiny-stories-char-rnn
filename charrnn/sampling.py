"""Gerar texto com um modelo treinado, um caractere por vez, com temperatura.

Funciona com a `SingleRNN` e com a `BatchedRNN`: usa só `model.step` com um
caractere de cada vez e o estado oculto de forma (H,).
"""

import numpy as np

from charrnn.losses import softmax

# sem --prime, a geração começa como depois de uma linha em branco: o começo de um texto
DEFAULT_START = "\n"


# [C16] Temperatura: dividir os logits por τ antes da softmax; τ < 1 concentra as probabilidades, τ > 1 espalha
def apply_temperature(logits, temperature):
    """Probabilidades do próximo caractere para uma temperatura τ > 0."""
    if temperature <= 0:
        raise ValueError(f"temperature precisa ser > 0, recebeu {temperature}")
    return softmax(np.asarray(logits) / temperature)


def start_indices(vocab, prime):
    """Índices que alimentam o modelo antes de gerar: o prime, ou um começo padrão."""
    if prime:
        return vocab.encode(prime)  # ValueError se o prime tem caractere fora do vocabulário
    if DEFAULT_START in vocab.char_to_index:
        return vocab.encode(DEFAULT_START)
    return np.array([0])  # vocabulário sem "\n": começa pelo primeiro caractere


def sample(model, vocab, length, temperature=1.0, prime="", seed=None):
    """Gera `length` caracteres depois do `prime` e devolve só os gerados (sem o prime).

    `seed` fixa o sorteio: o mesmo modelo, prime, temperatura e seed dão o mesmo texto.
    """
    if length < 0:
        raise ValueError(f"length precisa ser >= 0, recebeu {length}")
    rng = np.random.default_rng(seed)
    hidden = np.zeros(model.hidden_size)

    # [C16] O prime passa pelo modelo como no treino: o estado oculto acumula o contexto antes do primeiro sorteio
    for char_idx in start_indices(vocab, prime):
        logits, hidden = model.step(char_idx, hidden)

    generated = []
    for _ in range(length):
        probs = apply_temperature(logits, temperature)
        # [C16] Sortear de acordo com as probabilidades, não pegar o mais provável: o argmax repete os mesmos trechos
        char_idx = rng.choice(len(probs), p=probs)
        generated.append(char_idx)
        logits, hidden = model.step(char_idx, hidden)
    return vocab.decode(generated)
