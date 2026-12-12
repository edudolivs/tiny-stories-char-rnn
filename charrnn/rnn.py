"""RNN simples (vanilla): inicialização dos pesos, a versão sem lotes (`SingleRNN`) e a com lotes (`BatchedRNN`).

Convenção de vetores-linha (ver "Contratos entre módulos" no CLAUDE.md):

    h_t      = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)
    logits_t = h_t @ W_hy + b_y

com W_xh (V, H), W_hh (H, H), W_hy (H, V), b_h (H,) e b_y (V,).
"""

import numpy as np

from charrnn.losses import cross_entropy, cross_entropy_grad_logits, softmax


# [C12] Xavier/Glorot uniforme: U(-a, a) com a = sqrt(6 / (fan_in + fan_out)), variância 2 / (fan_in + fan_out)
def glorot_uniform(fan_in, fan_out, rng):
    """Matriz (fan_in, fan_out) sorteada para manter a variância do sinal entre camadas."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


def init_params(vocab_size, hidden_size, rng):
    """Parâmetros iniciais: pesos Glorot e vieses zero. Usado pelas duas classes de RNN."""
    return {
        "W_xh": glorot_uniform(vocab_size, hidden_size, rng),
        "W_hh": glorot_uniform(hidden_size, hidden_size, rng),
        "W_hy": glorot_uniform(hidden_size, vocab_size, rng),
        "b_h": np.zeros(hidden_size),
        "b_y": np.zeros(vocab_size),
    }


def count_params(params):
    """Total de números treináveis no dicionário de parâmetros."""
    return sum(value.size for value in params.values())


class SingleRNN:
    """RNN sem lotes, um caractere por vez: a versão didática.

    `inputs` e `targets` são índices inteiros com forma (T,); o estado oculto tem forma (H,).
    """

    def __init__(self, vocab_size, hidden_size, seed=1):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        rng = np.random.default_rng(seed)
        self.params = init_params(vocab_size, hidden_size, rng)

    def step(self, char_idx, h):
        """Um passo da recorrência: (índice do caractere, h_{t-1}) → (logits_t, h_t)."""
        p = self.params
        # [C05] Recorrência: W_xh[char_idx] é x_t @ W_xh com x_t one-hot (C02); a tanh mantém h em (-1, 1)
        h_next = np.tanh(p["W_xh"][char_idx] + h @ p["W_hh"] + p["b_h"])
        logits = h_next @ p["W_hy"] + p["b_y"]
        return logits, h_next

    def forward(self, inputs, targets, h_prev):
        """Roda a sequência inteira. Devolve (perda média, h_last, cache para o backward)."""
        # hidden_states[t] é o estado *antes* do passo t; hidden_states[0] = h_prev
        hidden_states = [h_prev]
        all_logits = []
        for char_idx in inputs:
            logits, h = self.step(char_idx, hidden_states[-1])
            all_logits.append(logits)
            hidden_states.append(h)

        probs = softmax(np.stack(all_logits))  # (T, V)
        loss = cross_entropy(probs, targets)
        cache = {
            "inputs": np.asarray(inputs),
            "targets": np.asarray(targets),
            "hidden_states": np.stack(hidden_states),  # (T + 1, H)
            "probs": probs,
        }
        return loss, hidden_states[-1], cache

    def backward(self, cache):
        """BPTT: gradientes da perda média em relação a cada parâmetro (mesmas chaves e formas).

        Não faz clipping; isso é tarefa do otimizador (C11).
        """
        p = self.params
        inputs = cache["inputs"]
        hidden_states = cache["hidden_states"]
        grads = {name: np.zeros_like(value) for name, value in p.items()}

        # (T, V), já dividido por T porque a perda é a média
        dlogits = cross_entropy_grad_logits(cache["probs"], cache["targets"])
        # gradiente que chega a h_t vindo do passo t + 1 (zero depois do último passo)
        dh_from_next = np.zeros(self.hidden_size)

        for t in reversed(range(len(inputs))):
            h = hidden_states[t + 1]
            h_prev = hidden_states[t]

            # camada de saída: logits_t = h_t @ W_hy + b_y
            grads["W_hy"] += np.outer(h, dlogits[t])
            grads["b_y"] += dlogits[t]

            # [C08] BPTT: o gradiente do estado oculto recebe a contribuição do passo seguinte
            dh = dlogits[t] @ p["W_hy"].T + dh_from_next

            # derivada da tanh: d tanh(a) / da = 1 - tanh(a)² = 1 - h_t²
            dpre_activation = dh * (1.0 - h**2)

            grads["b_h"] += dpre_activation
            grads["W_xh"][inputs[t]] += dpre_activation  # só a linha do caractere de entrada
            grads["W_hh"] += np.outer(h_prev, dpre_activation)
            dh_from_next = dpre_activation @ p["W_hh"].T

        return grads


class BatchedRNN:
    """RNN com lotes: B sequências independentes processadas juntas, a versão rápida.

    `inputs` e `targets` são índices inteiros com forma (B, T); o estado oculto tem forma (B, H).
    As contas são as da `SingleRNN`, com uma linha por sequência do lote: com B = 1 e os
    mesmos pesos (mesma seed), as duas dão a mesma perda e os mesmos gradientes.
    """

    def __init__(self, vocab_size, hidden_size, seed=1):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        rng = np.random.default_rng(seed)
        self.params = init_params(vocab_size, hidden_size, rng)

    def step(self, char_idx, h):
        """Um passo da recorrência para o lote: índices (B,) e h (B, H) → logits (B, V) e h (B, H).

        Também aceita um caractere só (índice escalar e h (H,)), como a `SingleRNN.step`:
        é assim que a amostragem usa as duas classes.
        """
        p = self.params
        # [C17] W_xh[char_idx] com char_idx (B,) pega uma linha por sequência: (B, H), o mesmo que one_hot (B, V) @ W_xh
        h_next = np.tanh(p["W_xh"][char_idx] + h @ p["W_hh"] + p["b_h"])
        logits = h_next @ p["W_hy"] + p["b_y"]
        return logits, h_next

    def forward(self, inputs, targets, h_prev):
        """Roda o lote inteiro. Devolve (perda média sobre os B·T caracteres, h_last (B, H), cache)."""
        inputs = np.asarray(inputs)
        batch_size, seq_length = inputs.shape
        # sem esta checagem, um h_prev (H,) passaria por broadcast para todas as linhas sem erro
        if np.shape(h_prev) != (batch_size, self.hidden_size):
            raise ValueError(
                f"h_prev deve ter forma (B, H) = {(batch_size, self.hidden_size)}, recebeu {np.shape(h_prev)}"
            )
        # hidden_states[:, t] é o estado *antes* do passo t; hidden_states[:, 0] = h_prev
        hidden_states = np.empty((batch_size, seq_length + 1, self.hidden_size))
        hidden_states[:, 0] = h_prev
        for t in range(seq_length):
            # [C17] Um passo de tempo para as B sequências de uma vez: (B, H) @ (H, H) no lugar de B produtos (H,) @ (H, H)
            _, hidden_states[:, t + 1] = self.step(inputs[:, t], hidden_states[:, t])

        # a camada de saída não depende do passo anterior: um produto só para todos os passos
        logits = hidden_states[:, 1:] @ self.params["W_hy"] + self.params["b_y"]  # (B, T, V)
        probs = softmax(logits)
        loss = cross_entropy(probs, targets)  # média sobre B·T caracteres
        cache = {
            "inputs": inputs,
            "targets": np.asarray(targets),
            "hidden_states": hidden_states,  # (B, T + 1, H)
            "probs": probs,
        }
        return loss, hidden_states[:, -1].copy(), cache

    def backward(self, cache):
        """BPTT para o lote: gradientes da perda média (mesmas chaves e formas que os parâmetros).

        As contas são as da `SingleRNN.backward` (C08), com uma linha por sequência.
        Não faz clipping; isso é tarefa do otimizador (C11).
        """
        p = self.params
        inputs = cache["inputs"]
        hidden_states = cache["hidden_states"]
        batch_size, seq_length = inputs.shape
        hidden_size = self.hidden_size
        outputs = hidden_states[:, 1:]  # h_t, (B, T, H)
        previous = hidden_states[:, :-1]  # h_{t-1}, (B, T, H)

        # (B, T, V), já dividido por N = B·T porque a perda é a média
        dlogits = cross_entropy_grad_logits(cache["probs"], cache["targets"])

        grads = {}
        # [C17] Somar sobre o lote e o tempo é um produto de matrizes com as B·T linhas empilhadas: (H, B·T) @ (B·T, V)
        grads["W_hy"] = outputs.reshape(-1, hidden_size).T @ dlogits.reshape(-1, self.vocab_size)
        grads["b_y"] = dlogits.sum(axis=(0, 1))

        # parcela do gradiente de h_t que vem da previsão do próprio passo t, para todos os passos
        dh_from_output = dlogits @ p["W_hy"].T  # (B, T, H)
        dpre_activations = np.empty_like(outputs)  # δa_t de cada passo, (B, T, H)
        dh_from_next = np.zeros((batch_size, hidden_size))
        for t in reversed(range(seq_length)):
            dh = dh_from_output[:, t] + dh_from_next
            dpre_activations[:, t] = dh * (1.0 - outputs[:, t] ** 2)
            # [C10] Cada passo para trás multiplica o gradiente por diag(1 - h²) W_hh^T: T passos podem encolhê-lo ou explodi-lo
            dh_from_next = dpre_activations[:, t] @ p["W_hh"].T

        flat_dpre = dpre_activations.reshape(-1, hidden_size)  # (B·T, H)
        grads["W_hh"] = previous.reshape(-1, hidden_size).T @ flat_dpre
        grads["b_h"] = flat_dpre.sum(axis=0)
        # [C17] Índices repetidos (o mesmo caractere em vários lugares do lote) precisam de np.add.at: com += cada linha somaria uma vez só
        grads["W_xh"] = np.zeros_like(p["W_xh"])
        np.add.at(grads["W_xh"], inputs.reshape(-1), flat_dpre)

        return {name: grads[name] for name in p}  # mesma ordem de chaves que params
