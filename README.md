# tiny-stories-char-rnn

Uma char-RNN (RNN simples, sem LSTM) escrita à mão em Python, só com NumPy e a biblioteca padrão. O modelo lê um texto em inglês caractere por caractere, aprende a prever o próximo e depois gera texto novo. Forward, retropropagação no tempo (BPTT), otimizadores e amostragem são implementados do zero, com explicações em [CONCEITOS.md](CONCEITOS.md).

## Como rodar

Todos os comandos rodam a partir da raiz do repositório, com os scripts executados como módulos (`python -m scripts.x`). A lista completa de comandos e flags está na seção "Comandos" do [CLAUDE.md](CLAUDE.md).

Instalar a dependência (só `numpy`):

```bash
pip install -r requirements.txt
```

Preparar os dados (baixa para `data/raw/` e grava o texto limpo em `data/processed/`):

```bash
python -m scripts.prepare_data names
python -m scripts.prepare_data tinystories
```

Rodar os testes:

```bash
python -m unittest discover -s tests -v
```

Treinar, gerar texto e medir desempenho: (a preencher quando `train.py`, `generate.py` e `benchmark.py` existirem).

## Ordem sugerida de leitura

Os módulos de `charrnn/` estão em ordem de dependência: cada um usa só os anteriores.

1. `text.py`: limpeza, vocabulário, encode/decode e one-hot
2. `batches.py`: divisão treino/validação e lotes contíguos (a preencher)
3. `losses.py`: softmax, entropia cruzada e perplexidade (a preencher)
4. `rnn.py`: `SingleRNN` (sem lotes) e `BatchedRNN` (com lotes) (a preencher)
5. `optim.py`: SGD, Adagrad, Adam e clipping (a preencher)
6. `scripts/train.py`: loop de treino (a preencher)
7. `sampling.py`: geração com temperatura (a preencher)

Ao encontrar um marcador como `[C02]` num comentário, procure a seção `C02` no [CONCEITOS.md](CONCEITOS.md).

## Resultados

A validação da implementação e os experimentos estão em [RELATORIO.md](RELATORIO.md) (a preencher).
