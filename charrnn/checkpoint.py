"""Salvar e carregar um modelo treinado num arquivo .npz (só NumPy, sem pickle).

O arquivo guarda tudo o que o `generate.py` e o `evaluate.py` precisam para
funcionar sozinhos: os parâmetros, o vocabulário e a configuração do run.

    param_W_xh, param_W_hh, ...   um array por parâmetro (o prefixo separa dos outros campos)
    vocab_chars                   os caracteres do vocabulário, em ordem (array de strings)
    config_json                   a configuração do run, como texto JSON
"""

import json
import os
from pathlib import Path

import numpy as np

from charrnn.text import Vocabulary

PARAM_PREFIX = "param_"


def save_checkpoint(path, params, vocab, config):
    """Grava params (dict de arrays), vocab (Vocabulary) e config (dict JSON) em `path`.

    Escreve primeiro num arquivo temporário e depois o renomeia: um Ctrl+C no
    meio da escrita deixa o checkpoint anterior inteiro, nunca um arquivo pela metade.
    """
    path = Path(path)
    arrays = {PARAM_PREFIX + name: np.asarray(value) for name, value in params.items()}
    arrays["vocab_chars"] = np.array(vocab.chars, dtype=str)
    arrays["config_json"] = np.array(json.dumps(config, ensure_ascii=False))
    temporary = path.with_name(path.name + ".tmp")
    # com um arquivo aberto, np.savez não acrescenta ".npz" ao nome
    with temporary.open("wb") as file:
        np.savez(file, **arrays)
    os.replace(temporary, path)


def load_checkpoint(path):
    """Lê um arquivo de save_checkpoint. Devolve (params, vocab, config)."""
    with np.load(path, allow_pickle=False) as data:
        params = {
            name[len(PARAM_PREFIX):]: data[name].copy()
            for name in data.files
            if name.startswith(PARAM_PREFIX)
        }
        vocab = Vocabulary(data["vocab_chars"].tolist())
        config = json.loads(str(data["config_json"]))
    return params, vocab, config
