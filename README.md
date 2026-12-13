# tiny-stories-char-rnn

Uma char-RNN (RNN simples, sem LSTM) escrita à mão em Python, só com NumPy e a biblioteca padrão. O modelo lê um texto em inglês caractere por caractere, aprende a prever o próximo e depois gera texto novo. Forward, retropropagação no tempo (BPTT), otimizadores e amostragem são implementados do zero, com explicações em [CONCEITOS.md](CONCEITOS.md). O backward é provado por checagem numérica de gradiente, e todas as escolhas de dados, modelo e treino foram medidas em experimentos, descritos no [RELATORIO.md](RELATORIO.md).

## Resultados

O modelo final (`runs/E09-final-s1`) é uma RNN com 512 unidades ocultas e 329 mil parâmetros, treinada por 2 h na CPU de um MacBook Air M4. Ela viu 535 milhões de caracteres, ~31 passadas pelos 17,2 milhões de caracteres de treino do TinyStories. Na validação inteira, chega a **1,310 bits por caractere** (perplexidade 2,48 por caractere; o chute uniforme entre os 65 símbolos custa 6,02 bits). Com temperatura 0,8 e `--prime "Once upon a time"`:

> Once upon a time, there was a good friend. I will not find it." Anna thanked Benny found a big spider of other laugh. The favorite cake to help her. They said goodbye, but he was ready to help him.

As palavras e a gramática local saem quase sempre certas (97,6% das palavras geradas existem no texto de treino), mas as frases não formam uma história: é o limite de uma RNN simples por caractere.

A configuração foi escolhida por nove experimentos (E01–E09), um por decisão: orçamento de tempo, maiúsculas, tamanho do texto, tamanho da rede, passos de BPTT, otimizador e taxa, lote, temperatura e o treino final. Todos estão no [RELATORIO.md](RELATORIO.md), com tabelas, curvas e amostras. A primeira seção do relatório prova que a implementação está correta: gradcheck com erro relativo < 1e-5 em todos os parâmetros, e as duas RNNs dando os mesmos gradientes.

## Como rodar

Todos os comandos rodam a partir da raiz do repositório, com os scripts executados como módulos (`python -m scripts.x`), para o pacote `charrnn` entrar no `sys.path`. A lista completa de flags está na seção "Comandos" do [CLAUDE.md](CLAUDE.md).

Instalar a dependência (só `numpy`):

```bash
pip install -r requirements.txt
```

Rodar os testes (gradcheck, formas das matrizes, equivalência entre as duas RNNs, scripts):

```bash
python -m unittest discover -s tests -v
```

Preparar os dados. O script baixa o texto para `data/raw/` e grava a versão limpa em `data/processed/` (`<dataset>.txt`, ou `<dataset>-lower.txt` com `--lowercase`):

```bash
python -m scripts.prepare_data names
python -m scripts.prepare_data tinystories
python -m scripts.prepare_data tinystories --lowercase
```

No Python do python.org para macOS, um `CERTIFICATE_VERIFY_FAILED` no download se resolve rodando `Install Certificates.command`, da pasta do Python em Aplicativos (ou baixando o arquivo à mão para `data/raw/<dataset>.txt`, que o script reaproveita).

Gerar texto com o modelo final, que está no repositório (`runs/E09-final-s1/best.npz`, 2,5 MB; os checkpoints dos outros runs ficam fora do git):

```bash
python -m scripts.generate runs/E09-final-s1 --prime "Once upon a time" --temperature 0.8 --length 500
```

Treinar. Cada run grava `runs/<run-name>/` com a configuração, o log, as amostras, o resumo e o melhor checkpoint (`best.npz`):

```bash
python -m scripts.train --data data/processed/tinystories.txt --max-minutes 20 --run-name meu-run-s1
python -m scripts.train --data data/processed/names.txt --batch-size 1 --hidden-size 128 --max-minutes 5 --run-name nomes-s1  # SingleRNN
```

Avaliar na validação inteira, gerar texto e montar a tabela e as curvas de um experimento:

```bash
python -m scripts.evaluate runs/meu-run-s1 --fold-case
python -m scripts.generate runs/meu-run-s1 --prime "Once upon a time" --temperature 0.5 1.0 1.5 --length 500
python -m scripts.report E04 --extra runs/E06-adam0.0005-s1
```

Medir a velocidade da máquina (grade do E01) e conferir os marcadores `[Cxx]`:

```bash
python -m scripts.benchmark --out relatorio/E01-benchmark.csv
python -m scripts.check_refs
```

## Ordem sugerida de leitura

Os módulos de `charrnn/` estão em ordem de dependência: cada um usa só os anteriores.

1. `charrnn/text.py`: limpeza, vocabulário, encode/decode e one-hot (C01, C02)
2. `charrnn/batches.py`: divisão treino/validação, lotes contíguos e o percurso da avaliação (C03, C04)
3. `charrnn/losses.py`: softmax estável, entropia cruzada, perplexidade e bpc (C06, C07)
4. `charrnn/rnn.py`: `SingleRNN` (sem lotes, didática) e `BatchedRNN` (com lotes, rápida): inicialização, forward e BPTT (C05, C08, C10, C12, C17)
5. `charrnn/optim.py`: SGD, Adagrad, Adam e clipping (C11, C14)
6. `charrnn/sampling.py`: geração com temperatura (C16)
7. `charrnn/checkpoint.py`: salvar e carregar o modelo com `np.savez`
8. `scripts/train.py`: loop de treino, BPTT truncado com o estado levado entre lotes, validação periódica e pasta do run (C09, C15)
9. `tests/test_gradcheck.py`: a prova de que o backward está certo (C13)

Ao encontrar um marcador como `[C02]` num comentário, procure a seção `C02` no [CONCEITOS.md](CONCEITOS.md).

Os scripts que não fazem parte do modelo (`prepare_data`, `evaluate`, `generate`, `benchmark`, `report`, `check_refs`) ficam em `scripts/`.
