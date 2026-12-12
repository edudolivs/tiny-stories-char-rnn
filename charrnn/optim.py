"""Otimizadores (SGD, Adagrad, Adam) e clipping de gradiente.

`params` e `grads` são dicts com as mesmas chaves ("W_xh", "W_hh", "W_hy",
"b_h", "b_y") e arrays NumPy como valores. Todos os otimizadores alteram
`params` no lugar: os arrays continuam sendo os mesmos objetos, só os valores
mudam, então quem guardou uma referência a eles vê a atualização.
"""

import numpy as np


# [C11] Clipping: limita cada componente do gradiente ao intervalo [-clip, clip]
def clip_gradients(grads, clip):
    """Limita cada componente de cada gradiente a [-clip, clip], no lugar."""
    if clip <= 0:
        raise ValueError(f"clip precisa ser positivo, recebeu {clip}")
    for grad in grads.values():
        np.clip(grad, -clip, clip, out=grad)


def check_same_keys(params, grads):
    """Falha cedo se params e grads não tiverem exatamente as mesmas chaves."""
    if params.keys() != grads.keys():
        raise KeyError(
            f"params e grads com chaves diferentes: {sorted(params)} != {sorted(grads)}"
        )


class SGD:
    """Descida do gradiente simples: um passo de tamanho fixo contra o gradiente."""

    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def update(self, params, grads):
        check_same_keys(params, grads)
        for name, param in params.items():
            # [C14] SGD: theta <- theta - lr * g
            param -= self.learning_rate * grads[name]


class Adagrad:
    """Taxa de aprendizado própria para cada número, que diminui conforme ele recebe gradiente."""

    def __init__(self, learning_rate=0.1, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.sum_squared_grads = {}  # criado no primeiro update, um array por parâmetro

    def update(self, params, grads):
        check_same_keys(params, grads)
        for name, param in params.items():
            grad = grads[name]
            if name not in self.sum_squared_grads:
                self.sum_squared_grads[name] = np.zeros_like(param)
            memory = self.sum_squared_grads[name]
            # [C14] Adagrad: acumula g² e divide o passo pela raiz do acumulado
            memory += grad**2
            param -= self.learning_rate * grad / (np.sqrt(memory) + self.epsilon)


class Adam:
    """Média móvel do gradiente (momento) dividida pela raiz da média móvel de g²."""

    def __init__(self, learning_rate=0.002, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.step_count = 0
        self.first_moment = {}  # média móvel de g
        self.second_moment = {}  # média móvel de g²

    def update(self, params, grads):
        check_same_keys(params, grads)
        self.step_count += 1
        # [C14] Correção de viés: as médias começam em zero e ficariam pequenas demais no início
        bias_correction1 = 1 - self.beta1**self.step_count
        bias_correction2 = 1 - self.beta2**self.step_count
        for name, param in params.items():
            grad = grads[name]
            if name not in self.first_moment:
                self.first_moment[name] = np.zeros_like(param)
                self.second_moment[name] = np.zeros_like(param)
            m = self.first_moment[name]
            v = self.second_moment[name]
            # [C14] Adam: m e v são médias móveis exponenciais de g e de g²
            m *= self.beta1
            m += (1 - self.beta1) * grad
            v *= self.beta2
            v += (1 - self.beta2) * grad**2
            m_hat = m / bias_correction1
            v_hat = v / bias_correction2
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
