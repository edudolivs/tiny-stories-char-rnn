"""Lotes: divisão treino/validação e lotes contíguos para o BPTT truncado.

`train_val_split` separa a validação (a cauda do texto). `iterate_batches`
corta um array de índices em lotes `(inputs, targets)` de forma `(B, T)`, em
que a linha `b` do lote `k+1` continua exatamente a linha `b` do lote `k`.
`iterate_eval_chunks` faz o mesmo para avaliar um trecho inteiro em paralelo.
"""

import numpy as np

EVAL_STREAMS = 32  # fluxos contíguos avaliados em paralelo
EVAL_CHUNK = 100  # caracteres por pedaço; com o estado levado adiante, não muda a perda


def _check_int_array_1d(data):
    """Converte para array e confirma que é 1D de inteiros (saída do Vocabulary.encode)."""
    data = np.asarray(data)
    if data.ndim != 1:
        raise ValueError(f"data deve ser 1D, mas tem forma {data.shape}")
    if not np.issubdtype(data.dtype, np.integer):
        raise ValueError(f"data deve conter inteiros, mas tem dtype {data.dtype}")
    return data


# [C03] Validação = os últimos val_fraction do texto, contíguos e fixos, separados antes de qualquer corte
def train_val_split(data, val_fraction=0.1):
    """Array 1D de índices → (train, val), com val = cauda do texto.

    O número de caracteres de validação é `round(len(data) * val_fraction)`.
    Nada é perdido nem repetido: `np.concatenate([train, val])` é `data`.
    """
    data = _check_int_array_1d(data)
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction deve estar entre 0 e 1 (exclusive), recebeu {val_fraction}")
    num_val = int(round(len(data) * val_fraction))
    split_at = len(data) - num_val
    train, val = data[:split_at], data[split_at:]
    if len(train) == 0 or len(val) == 0:
        raise ValueError(
            f"texto curto demais para dividir: {len(data)} caracteres dão "
            f"{len(train)} de treino e {len(val)} de validação"
        )
    return train, val


def num_batches(num_chars, batch_size, seq_length):
    """Quantos lotes completos `(batch_size, seq_length)` cabem em `num_chars` caracteres.

    O `- 1` existe porque o último alvo precisa de um caractere depois da última entrada.
    """
    return max(0, (num_chars - 1) // (batch_size * seq_length))


# [C04] Fluxos contíguos: o texto vira B trechos seguidos, um por linha do lote
def split_into_streams(data, batch_size, seq_length):
    """Array 1D → (input_streams, target_streams), cada um de forma (B, L).

    `L = num_batches * seq_length`. O fluxo `b` cobre `data[b*L : (b+1)*L]`
    como entrada e o mesmo trecho deslocado em 1 como alvo. O resto do fim do
    texto, que não forma um lote completo, é descartado.
    """
    data = _check_int_array_1d(data)
    if batch_size < 1 or seq_length < 1:
        raise ValueError(f"batch_size e seq_length devem ser >= 1, recebeu {batch_size} e {seq_length}")
    batches_per_pass = num_batches(len(data), batch_size, seq_length)
    if batches_per_pass == 0:
        raise ValueError(
            f"data curto demais: {len(data)} caracteres, mas um lote com "
            f"batch_size={batch_size} e seq_length={seq_length} precisa de "
            f"{batch_size * seq_length + 1}"
        )
    stream_length = batches_per_pass * seq_length
    used = batch_size * stream_length
    input_streams = data[:used].reshape(batch_size, stream_length)
    target_streams = data[1:used + 1].reshape(batch_size, stream_length)
    return input_streams, target_streams


def iterate_batches(data, batch_size, seq_length):
    """Gera `(inputs, targets)` inteiros de forma `(batch_size, seq_length)`.

    O lote `k` pega as colunas `[k*T, (k+1)*T)` de cada fluxo, então a linha
    `b` do lote `k+1` continua a linha `b` do lote `k`, e o estado oculto final
    de um lote serve de estado inicial do seguinte. Uma chamada é uma passada
    pelo texto, com `num_batches(len(data), batch_size, seq_length)` lotes.

    Com `batch_size=1` (SingleRNN) as formas são `(1, T)`: o chamador usa a
    linha 0 (`inputs[0]`, `targets[0]`).

    Os lotes são visões (views) de `data`: não os altere no lugar.
    Erros de argumento aparecem já na chamada, não no primeiro `next()`.
    """
    input_streams, target_streams = split_into_streams(data, batch_size, seq_length)
    batches_per_pass = input_streams.shape[1] // seq_length
    # [C04] Lote k = colunas [k*T, (k+1)*T) de cada fluxo: a linha b do lote k+1 continua a do lote k
    return (
        (
            input_streams[:, k * seq_length:(k + 1) * seq_length],
            target_streams[:, k * seq_length:(k + 1) * seq_length],
        )
        for k in range(batches_per_pass)
    )


def iterate_eval_chunks(data, max_streams=EVAL_STREAMS, chunk_length=EVAL_CHUNK):
    """Gera `(inputs, targets)` de forma `(S, ≤ chunk_length)` que cobrem `data` quase inteiro.

    Serve para avaliar: o trecho vira `S = min(max_streams, alvos // chunk_length)`
    fluxos contíguos (pelo menos 1), cada um com `L = alvos // S` alvos seguidos.
    Os pedaços percorrem as colunas de `chunk_length` em `chunk_length`, e o último
    pode ser mais curto. A linha `s` de um pedaço continua a linha `s` do anterior,
    então o estado oculto é levado adiante dentro de cada fluxo. Fica de fora só o
    fim do trecho que não fecha uma coluna: menos de `S` caracteres.
    """
    data = _check_int_array_1d(data)
    if max_streams < 1 or chunk_length < 1:
        raise ValueError(f"max_streams e chunk_length devem ser >= 1, recebeu {max_streams} e {chunk_length}")
    num_targets = len(data) - 1
    if num_targets < 1:
        raise ValueError(f"data curto demais para avaliar: {len(data)} caracteres")
    num_streams = max(1, min(max_streams, num_targets // chunk_length))
    stream_length = num_targets // num_streams
    # com L = alvos // S cabe exatamente um "lote" (S, L): split_into_streams dá os S fluxos
    input_streams, target_streams = split_into_streams(data, num_streams, stream_length)
    return (
        (input_streams[:, start:start + chunk_length], target_streams[:, start:start + chunk_length])
        for start in range(0, stream_length, chunk_length)
    )
