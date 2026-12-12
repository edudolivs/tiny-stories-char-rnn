"""Salvar e carregar um modelo treinado num arquivo .npz (só NumPy, sem pickle).

O arquivo guarda tudo o que o `generate.py` e o `evaluate.py` precisam para
funcionar sozinhos: os parâmetros, o vocabulário e a configuração do run.

    param_W_xh, param_W_hh, ...   um array por parâmetro (o prefixo separa dos outros campos)
    vocab_chars                   os caracteres do vocabulário, em ordem (array de strings)
    config_json                   a configuração do run, como texto JSON
"""

import json
import os
import zipfile
from pathlib import Path

import numpy as np

from charrnn.text import Vocabulary

PARAM_PREFIX = "param_"
BEST_CHECKPOINT = "best.npz"  # nome do checkpoint dentro da pasta do run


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
    """Lê um arquivo de save_checkpoint. Devolve (params, vocab, config).

    Um arquivo que não foi gravado por save_checkpoint (um .txt, um config.json, um
    .npz sem os campos) levanta ValueError com uma mensagem só, em vez do erro do NumPy.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            params = {
                name[len(PARAM_PREFIX):]: data[name].copy()
                for name in data.files
                if name.startswith(PARAM_PREFIX)
            }
            vocab = Vocabulary(data["vocab_chars"].tolist())
            config = json.loads(str(data["config_json"]))
    except (ValueError, KeyError, AttributeError, zipfile.BadZipFile) as error:
        raise ValueError(f"{path} não é um checkpoint gravado por save_checkpoint") from error
    return params, vocab, config


def find_checkpoint(path):
    """Pasta de um run → o seu best.npz; um arquivo é devolvido como está."""
    path = Path(path)
    if path.is_dir():
        path = path / BEST_CHECKPOINT
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint não encontrado: {path}")
    return path


def load_model(path, model_class):
    """Checkpoint → (modelo da classe pedida com os pesos salvos, vocab, config).

    `model_class` é a `SingleRNN` ou a `BatchedRNN`: as duas usam os mesmos parâmetros,
    então um checkpoint salvo por uma serve à outra. `path` pode ser a pasta do run.
    """
    params, vocab, config = load_checkpoint(find_checkpoint(path))
    vocab_size, hidden_size = params["W_xh"].shape
    if vocab_size != vocab.size:
        raise ValueError(f"checkpoint inconsistente: W_xh tem {vocab_size} linhas e o vocabulário {vocab.size}")
    model = model_class(vocab_size, hidden_size)
    model.params = params
    return model, vocab, config
