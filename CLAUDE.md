# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Projeto

Char-RNN (RNN simples, vanilla) escrita à mão em Python usando **apenas NumPy e a biblioteca padrão**. O modelo aprende a prever o próximo caractere de um texto em inglês e depois gera texto novo. Forward, backward (BPTT), otimizadores e amostragem são implementados do zero. LSTM está fora do escopo.

Plano completo (fonte de verdade para decisões): https://claude.ai/artifact/MxSr48DxtCGg55CidMQgny

Equipe: **Eduardo** e **Nicole**. A divisão de trabalho está em [Divisão do trabalho](#divisão-do-trabalho).

Estado: projeto completo. Todo o código está na `main`: limpeza de texto e `prepare_data.py`, `charrnn/` inteiro (vocabulário, lotes, perdas, as duas RNNs com o gradcheck, otimizadores, amostragem, checkpoint) e os scripts `train`, `evaluate`, `generate`, `benchmark`, `report` e `check_refs`. Os experimentos E01–E09 rodaram (dezembro de 2026), com os runs em `runs/`, as tabelas e curvas em `relatorio/` e os resultados no `RELATORIO.md`; o modelo final é o `runs/E09-final-s1` (1,310 bpc), e o `best.npz` dele está no git, o único checkpoint versionado. Atualize este arquivo se algo mudar na implementação.

Toda escolha de dados, modelo e treino é tratada como **variável de experimento**: tem uma flag, um valor base provisório e um experimento (`E01`…`E09`) que a valida. Todos os experimentos entram no relatório final `RELATORIO.md`. Veja [Configuração base](#configuração-base) e [Experimentos e relatório](#experimentos-e-relatório).

## Regras do projeto

- **Dependências:** só `numpy` (em `requirements.txt`) e a biblioteca padrão. Nada de PyTorch, pytest, pandas, matplotlib etc. Testes usam `unittest`.
- **Idioma:** nomes de variáveis e funções em inglês; comentários em português.
- **Legibilidade antes de desempenho:** nomes explícitos (`hidden_state`, `logits`, `probs`), funções curtas, um conceito por função. Vetorizar só quando isso não esconde a ideia.
- **Duas versões da RNN ficam no código final:** `SingleRNN` (sem lotes, didática) e `BatchedRNN` (com lotes, rápida). Um teste garante que, com lote de tamanho 1, as duas dão a mesma perda e os mesmos gradientes.
- **Backward é provado por gradcheck numérico** (erro relativo < 1e-5 em todos os parâmetros, nas duas classes), nunca comparando com outra biblioteca.
- **Hardware:** MacBook Air M4, 16 GB, só CPU. Orçamento de até 2 h de treino por dataset. O Air não tem ventoinha e perde velocidade em treinos longos: o limite de tempo do `train.py` usa tempo real (wall clock) e o benchmark deve rodar alguns minutos.
- **Seed fixa** em tudo que for aleatório.

### Marcadores `[Cxx]` e CONCEITOS.md

Explicações não ficam no código: ficam em `CONCEITOS.md`, ligadas ao código por identificadores estáveis `C01`…`C17` (não por número de linha).

- No código: comentário `# [C08] BPTT: o gradiente do estado oculto recebe a contribuição do passo seguinte` logo acima do trecho.
- No CONCEITOS.md: seção `## C08 — Retropropagação no tempo (BPTT)` com intuição → fórmulas → exemplo numérico pequeno → armadilhas comuns, mais `**Onde no código:**` (arquivo → função, "procure por [C08]") e `**Para aprofundar:**` (referência).
- `scripts/check_refs.py` avisa sobre marcador no código sem seção no CONCEITOS.md, ou o contrário. Rode-o sempre que criar, renomear ou remover um marcador.

| ID | Conceito | Onde |
|---|---|---|
| C01 | Modelagem de linguagem por caractere | `text.py`, README |
| C02 | Vocabulário, índices e one-hot | `text.py` |
| C03 | Treino/validação e por que separar | `batches.py` |
| C04 | Sequências truncadas e lotes contíguos | `batches.py` |
| C05 | Equações da RNN (recorrência, tanh) | `rnn.py` forward |
| C06 | Softmax estável (subtrair o máximo) | `losses.py` |
| C07 | Entropia cruzada, perda inicial ≈ ln(V), perplexidade | `losses.py`, `train.py` |
| C08 | Retropropagação no tempo (BPTT) | `rnn.py` backward |
| C09 | BPTT truncado e estado oculto levado entre lotes | `train.py` |
| C10 | Gradientes que explodem ou desaparecem | `rnn.py`, `optim.py` |
| C11 | Clipping de gradiente | `optim.py` |
| C12 | Inicialização dos pesos (Xavier/Glorot) | `rnn.py` init |
| C13 | Checagem numérica de gradiente | `tests/` |
| C14 | Otimizadores: SGD → Adagrad → Adam | `optim.py` |
| C15 | Overfitting e curva de validação | `train.py` |
| C16 | Amostragem com temperatura | `sampling.py` |
| C17 | Mini-batches: o que muda nas formas das matrizes | `rnn.py` |

## Comandos

Rode tudo a partir da raiz do repositório. Os scripts importam o pacote `charrnn`, então execute-os como módulos (`python -m scripts.x`) para a raiz entrar no `sys.path`.

```bash
pip install -r requirements.txt
```

```bash
python -m unittest discover -s tests -v
```

Um único teste (módulo, classe ou método):

```bash
python -m unittest tests.test_gradcheck.TestSingleRNN.test_all_params
```

```bash
python -m scripts.prepare_data names --keep-digits
python -m scripts.prepare_data tinystories               # arquivo inteiro, com maiúsculas
python -m scripts.prepare_data tinystories --lowercase   # variante só com minúsculas (E02)
python -m scripts.train --data data/processed/tinystories.txt --hidden-size 512 --max-minutes 20 --run-name E04-h512-s1
python -m scripts.train --data data/processed/names.txt --batch-size 1 --hidden-size 128 --max-minutes 5 --run-name dev-names-s1  # SingleRNN (sem lotes)
python -m scripts.evaluate runs/E04-h512-s1 --fold-case  # validação inteira no best.npz do run
python -m scripts.report E04 --extra runs/E06-adam0.0005-s1  # tabela e curvas dos runs E04-* mais o run base
python -m scripts.generate runs/E09-final-s1 --prime "Once upon a time" --temperature 0.8 --length 500
python -m scripts.generate runs/E09-final-s1 --temperature 0.5 1.0 1.5  # mesma seed, uma amostra por temperatura
python -m scripts.benchmark                              # grade do E01 (~3 min); --out relatorio/E01-benchmark.csv grava o CSV e um .json com a máquina
python -m scripts.train --max-minutes 15 --run-name E01-heat-s1  # perda de velocidade com o Air quente: coluna chars_per_s do log.csv
python -m scripts.check_refs
```

Para rodar a fila de um experimento sem acompanhar (por exemplo, de madrugada), use um laço no shell:

```bash
for h in 128 256 512 1024; do python -m scripts.train --hidden-size $h --max-minutes 20 --run-name E04-h$h-s1; done
```

`prepare_data` aceita `names`, `alice`, `frankenstein`, `sherlock`, `pride`, `shakespeare` e `tinystories` (validação do TinyStories; `--max-chars` corta no fim da última história inteira, e não na última linha em branco, porque 11 das 21.990 histórias têm linha em branco no meio). Baixa para `data/raw/` (reaproveita o arquivo se já existir; o download desiste depois de 60 s sem resposta) e grava o texto limpo em `data/processed/<dataset>.txt`, ou `<dataset>-lower.txt` com `--lowercase`; a pasta `data/` fica fora do git. No Python do python.org para macOS, um `CERTIFICATE_VERIFY_FAILED` no download se resolve rodando `Install Certificates.command`, da pasta do Python em Aplicativos.

(No `prepare_data` já existem `--lowercase`, `--keep-digits` e `--max-chars`. As outras flags seguem a [Configuração base](#configuração-base): são propostas até serem implementadas; se um nome mudar no código, atualize a tabela e estes comandos.)

## Arquitetura

```
charrnn/        # pacote; ordem de leitura = ordem de dependência
  text.py       # limpeza, vocabulário, encode/decode
  batches.py    # divisão treino/validação 90/10, lotes contíguos
  losses.py     # softmax, entropia cruzada, perplexidade
  rnn.py        # SingleRNN (sem lotes) e BatchedRNN (com lotes)
  optim.py      # SGD, Adagrad, Adam, clipping
  sampling.py   # geração com temperatura
  checkpoint.py # salvar/carregar com np.savez
scripts/        # prepare_data, train, evaluate, generate, benchmark, report, check_refs
tests/          # gradcheck, formas das matrizes, encode/decode, equivalência Single×Batched
data/raw/       # textos baixados, sem alteração (fora do git)
data/processed/ # textos limpos, um arquivo por variante (fora do git)
runs/           # uma pasta por run de treino; vai para o git, menos os .npz (exceto o do E09-final-s1)
relatorio/      # tabelas e curvas SVG geradas pelo report.py
RELATORIO.md    # relatório final: validação da implementação + experimentos
```

Ordem de leitura e de dependência: `text` → `batches` → `losses` → `rnn` → `optim` → `sampling` → `checkpoint` → `train`. **Cada módulo depende só dos anteriores**; não introduza imports na direção contrária.

### Pré-processamento (`prepare_data.py` + `text.py`)

Passos, nesta ordem: (1) remove cabeçalho/rodapé do Gutenberg (`*** START OF` / `*** END OF`); no TinyStories troca `<|endoftext|>` por linha em branco e corta em `--max-chars` no fim de uma história (`join_stories`); (2) normaliza Unicode (aspas curvas → `'` `"`, travessões → `-`, remove acentos); (3) minúsculas, só com `--lowercase`; (4) mantém só letras (`a-z`, e `A-Z` sem `--lowercase`), espaço, `\n` e `. , ; : ! ? ' " - ( )`, mais dígitos se `--keep-digits`; (5) junta espaços repetidos e limita a 2 quebras de linha seguidas; (6) imprime estatísticas (tamanho, vocabulário, frequência por caractere, contagem de cada caractere descartado). Vocabulário esperado: ≈ 40 símbolos em minúsculas, ≈ 65 com maiúsculas.

### Contratos entre módulos

Estes contratos permitem que Eduardo e Nicole trabalhem em paralelo. **Fechem-nos juntos na fase 0** antes de escrever código dependente; se mudarem, atualizem esta seção no mesmo commit.

- **Parâmetros** (dict compartilhado pelas duas classes, convenção de vetores-linha, `V` = vocabulário, `H` = tamanho oculto): `W_xh (V, H)`, `W_hh (H, H)`, `W_hy (H, V)`, `b_h (H,)`, `b_y (V,)`. Recorrência: `h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)`, `logits_t = h_t @ W_hy + b_y`. Gradientes usam as mesmas chaves.
- **Perda:** entropia cruzada **média por caractere** (é o que faz a perda inicial ≈ ln(V): ≈ 3,7 com 39 símbolos, em minúsculas, e ≈ 4,2 com 65, com maiúsculas); perplexidade = `exp(perda)`. Em `charrnn/losses.py`, tudo no último eixo (serve para `(T, V)` e `(B, T, V)`): `softmax(logits)`, `cross_entropy(probs, targets) -> float` (média sobre todos os caracteres de `targets`, que tem a forma de `probs` sem o último eixo), `cross_entropy_grad_logits(probs, targets)` = `(probs - one_hot(targets)) / N` com `N = targets.size` (ponto de partida do backward), `perplexity(loss)` e `bits_per_char(loss) = loss / ln 2`.
- **Modelo:** `forward(inputs, targets, h_prev) -> (loss, h_last, cache)`, `backward(cache) -> grads`, `step(char_idx, h) -> (logits, h_next)` para amostragem. `SingleRNN`: `inputs`/`targets` `(T,)`, `h` `(H,)`. `BatchedRNN`: `(B, T)` e `(B, H)`; o `step` da `BatchedRNN` aceita índices `(B,)` com `h` `(B, H)` e também um índice só com `h` `(H,)`, como o da `SingleRNN` (é assim que a amostragem usa as duas). Construtor `(vocab_size, hidden_size, seed=1)`, que guarda `self.vocab_size` e `self.hidden_size` (o `sample` e o avaliador do `train.py` usam esses atributos), com os pesos em `self.params`, criados por `init_params(vocab_size, hidden_size, np.random.default_rng(seed))` de `charrnn/rnn.py` (Glorot uniforme, vieses zero; as duas classes usam a mesma função, então a mesma seed dá os mesmos pesos). `backward` devolve o gradiente da perda **média** (já dividido por `N`, o número de caracteres) e **não faz clipping** (fica no otimizador); não calcula o gradiente de `h_prev`. `count_params(params)` dá o total de parâmetros para o `config.json`.
- **Vocabulário** (`charrnn/text.py`): `Vocabulary.from_text(text)` monta o vocabulário com o texto inteiro, antes da divisão treino/validação; `vocab.chars` é a lista ordenada de caracteres (é o que o checkpoint guarda; `Vocabulary(chars)` reconstrói); `vocab.size` = `V`; `vocab.encode(text) -> np.ndarray int64 (N,)`, que levanta `ValueError` com caractere desconhecido; `vocab.decode(indices) -> str`. `one_hot(indices, V)` devolve float64 com forma `indices.shape + (V,)`.
- **Lotes:** `iterate_batches(data, batch_size, seq_length)` gera `(inputs, targets)` inteiros `(B, T)`, com `targets` = `inputs` deslocado em 1 caractere, e lotes contíguos (a linha `b` do lote `k+1` continua a linha `b` do lote `k`) para o estado oculto ser levado adiante.
- **Otimizadores** (`charrnn/optim.py`): `SGD(learning_rate)`, `Adagrad(learning_rate=0.1)` e `Adam(learning_rate=0.002)`, cada um com `update(params, grads)`, que altera `params` no lugar (os arrays continuam os mesmos objetos) e levanta `KeyError` se as chaves de `params` e `grads` forem diferentes. Crie o otimizador uma vez, antes do loop: ele guarda estado entre passos. `clip_gradients(grads, clip)` limita cada componente a `[-clip, clip]` (`np.clip`), também no lugar, e não devolve nada; chame entre `backward` e `update`.
- **Checkpoint** (`charrnn/checkpoint.py`): um `.npz` com parâmetros, vocabulário e configuração (hiperparâmetros), suficiente para `generate.py` e `evaluate.py` funcionarem sozinhos. `save_checkpoint(path, params, vocab, config)` grava no nome exato de `path` (escreve num temporário e renomeia, então um Ctrl+C não deixa o arquivo pela metade); `config` é um dict que vira JSON. `load_checkpoint(path) -> (params, vocab, config)` lê sem pickle e devolve cópias graváveis dos parâmetros. `load_model(path, model_class) -> (model, vocab, config)` monta a `SingleRNN` ou a `BatchedRNN` com esses pesos; `path` pode ser a pasta do run (usa o `best.npz` dela).
- **Amostragem** (`charrnn/sampling.py`): `sample(model, vocab, length, temperature=1.0, prime="", seed=None) -> str` devolve só o texto gerado (sem o `prime`), usando `model.step` com um caractere por vez e estado `(H,)`, então serve às duas classes. Sem `prime`, começa depois de um `\n`. `temperature` precisa ser > 0; `prime` com caractere fora do vocabulário levanta `ValueError`. `apply_temperature(logits, temperature)` dá as probabilidades do próximo caractere.

### Contratos para experimentos

Estes contratos fazem todo run sair comparável e pronto para o relatório, sem trabalho manual depois.

- **Uma variante de dados por arquivo:** `prepare_data` grava `data/processed/<dataset>.txt` (com maiúsculas) e `<dataset>-lower.txt` (com `--lowercase`), para as duas variantes coexistirem.
- **Validação fixa:** `train_val_split(data, val_fraction=0.1) -> (train, val)` (em `batches.py`) separa os últimos `round(len(data) * val_fraction)` caracteres do texto limpo, num bloco contíguo, **antes** de qualquer corte; `train --train-chars N` corta só o treino. Assim todos os runs de um dataset são avaliados no mesmo texto. Para variar o tamanho do treino, use `--train-chars`, não `prepare_data --max-chars`.
- **Avaliação periódica num trecho fixo:** a cada `--eval-every` passos, a perda de validação é medida nos primeiros `--eval-chars` caracteres da validação. A conta é `evaluate_loss(make_evaluator(model), val, eval_chars)` de `scripts/train.py`: uma `BatchedRNN` que usa os mesmos pesos do modelo treinado (vale também para runs com a `SingleRNN`). O percurso é o de `iterate_eval_chunks(segment)` de `charrnn/batches.py`, que divide o trecho em `S = min(32, alvos // 100)` fluxos contíguos (pelo menos 1), cada um com `alvos // S` caracteres e começando do estado zero, e os avalia em paralelo em pedaços de 100 caracteres (o último pode ser mais curto), com o estado levado adiante dentro de cada fluxo. Ficam de fora menos de `S` caracteres do fim. Esses números (`EVAL_STREAMS`, `EVAL_CHUNK`) são fixos e não seguem `--batch-size` nem `--seq-length`, para runs do E05 e do E07 serem medidos do mesmo jeito. O `evaluate.py` percorre a validação inteira com o mesmo `iterate_eval_chunks` (é dele que saem também as probabilidades para o `--fold-case`). A validação inteira do TinyStories (~1,9 milhão de caracteres) levaria tanto tempo quanto o treino entre duas avaliações. A validação inteira roda uma vez no fim, com `scripts/evaluate.py`.
- **Pasta do run** `runs/<run-name>/`, escrita pelo `train.py` e lida pelo `evaluate.py` e pelo `report.py` com estes nomes exatos. Perdas sempre em nats (entropia cruzada média por caractere); `elapsed_s` é tempo real desde o início do treino, avaliações incluídas (é o que `--max-minutes` limita); `chars_seen` = passos × `batch_size` × `seq_length`.
  - `config.json`: `run_name`; uma chave por flag do `train.py`, com o nome da [Configuração base](#configuração-base) em snake_case: `data` (caminho do texto), `train_chars` (`null` = treino inteiro), `hidden_size`, `seq_length`, `batch_size`, `optimizer` (`"sgd"`, `"adagrad"` ou `"adam"`), `learning_rate`, `clip`, `eval_every`, `eval_chars`, `sample_every`, `max_minutes`, `max_steps` (`null` = sem limite de passos), `seed`; e mais `git_commit` (`git rev-parse HEAD`), `vocab_size` (`V`), `num_params`, `num_train_chars` (depois do corte de `--train-chars`), `num_val_chars`, `machine` (`platform.platform()` e `platform.processor()` numa string só), `python_version`, `numpy_version`. Flag nova no `train.py` = chave nova aqui.
  - `log.csv`: cabeçalho `step,elapsed_s,chars_seen,epoch,train_loss,val_loss,chars_per_s`; uma linha a cada `eval_every` passos e uma última quando o treino para. `epoch` = passadas pelo treino, fracionária (`chars_seen / num_train_chars`); `train_loss` = média dos passos desde a linha anterior; `val_loss` = perda nos primeiros `eval_chars` caracteres da validação, medida como em "Avaliação periódica"; `chars_per_s` = velocidade de treino desde a linha anterior, sem o tempo de avaliação e de amostras (comparável ao `benchmark.py`; mostra a perda de velocidade quando o Air esquenta).
  - `samples.txt`: as amostras periódicas, cada uma com o passo em que foi gerada.
  - `best.npz`: checkpoint de menor `val_loss` (fora do git; a exceção, no `.gitignore`, é o do modelo final, `runs/E09-final-s1/best.npz`).
  - `summary.json`, escrito quando o treino para: `best_val_loss`, `best_step`, `best_elapsed_s`, `steps`, `elapsed_s`, `chars_seen`, `epochs`, `mean_chars_per_s` (mesma definição de `chars_per_s`, no treino inteiro), `stop_reason` (`"max_minutes"`, `"max_steps"`, `"interrupted"` com Ctrl+C ou `"diverged"` com perda NaN). O `evaluate.py` acrescenta, preservando as outras chaves, `full_val_loss` e `full_val_bpc` (validação inteira, no `best.npz`) e, só com `--fold-case`, `full_val_bpc_folded`.
- **Métrica principal:** bits por caractere na validação (`bpc = perda / ln 2`). Modelos com vocabulários diferentes (E02) não se comparam pelo bpc de cada um, porque o modelo com maiúsculas também precisa prever a caixa. Para isso, `evaluate.py --fold-case` soma as probabilidades de cada par (`a` + `A`, …) e mede a perda sobre o texto em minúsculas, que é o mesmo alvo para os dois modelos. O relatório mostra as duas métricas.

### Configuração base

Os experimentos mudam uma variável por vez a partir desta base. Um valor só vira decisão depois do experimento que o valida; os resultados estão no `RELATORIO.md`. A base inicial tinha Adam 0,002, instável nesta rede: o E06 rodou primeiro e trocou a taxa por 0,0005 antes dos outros experimentos.

| Variável | Flag | Base (decidida pelos experimentos) | Validada por |
|---|---|---|---|
| Caixa das letras | `prepare_data --lowercase` | maiúsculas mantidas (E02: melhores mesmo com a caixa ignorada) | E02 |
| Dígitos | `prepare_data --keep-digits` | fora | — |
| Texto de treino | `train --data`, `--train-chars` | TinyStories, arquivo de validação inteiro (~19 MB; 90% para treino); menos texto foi pior | E03 |
| Tamanho oculto | `--hidden-size` | 512 (vence em 20 min e em 2 h; H 1024 é 3× mais lenta e, com Adam 0,0005, para de melhorar no meio do treino) | E04 |
| Passos de BPTT | `--seq-length` | 50 | E05 |
| Otimizador e taxa | `--optimizer`, `--learning-rate` | Adam 0,0005, padrão do `train.py` (Adagrad: 0,1) | E06 |
| Lote | `--batch-size` | 32 (1 na `SingleRNN`) | E07 |
| Temperatura | `generate --temperature` | 1,0 (padrão, a distribuição do modelo; 0,8 dá o texto mais legível) | E08 |
| Clipping | `--clip` | 5,0 | — |
| Avaliação | `--eval-every`, `--eval-chars` | 500 passos, 200 mil caracteres | — |
| Amostras | `--sample-every` | 1000 passos, 200 caracteres | — |
| Tempo | `--max-minutes` | 20 nos experimentos, 120 no treino final | — |
| Limite de passos | `--max-steps` | nenhum (usado em testes e checagens rápidas) | — |
| Seed | `--seed` | 1 (segunda seed: 2) | — |

Velocidades medidas no E01 (`relatorio/E01-benchmark.csv`, MacBook Air M4, `seq_length` 50, V = 65, B = 32): H 128 ≈ 405 mil caracteres/s, H 256 ≈ 213 mil, H 512 ≈ 85 mil, H 1024 ≈ 28 mil; a `SingleRNN` (B = 1) é ~18× mais lenta em H 512. Em 2 h, H 512 vê ~560 milhões de caracteres, ~33 passadas pelo treino do TinyStories.

**Run base compartilhado:** a base aparece em vários experimentos, mas roda uma vez só; o run dela (`E06-adam0.0005-s1`, depois da troca de taxa) entra nas tabelas dos outros com `python -m scripts.report E04 --extra runs/E06-adam0.0005-s1`. `E00-base-s1` é a base original, com Adam 0,002.

### Datasets

Desenvolvimento: `names.txt` (makemore, ~230 mil caracteres, treina em minutos) e depois Alice (Gutenberg #11, ~145 mil, 10–20 min). Treino principal: TinyStories, arquivo de validação inteiro (~19 MB; o `prepare_data` já baixa o arquivo todo, basta não passar `--max-chars`). Alternativa ao principal: Tiny Shakespeare (~1,1 milhão; 65 → 39 símbolos com minúsculas). Intermediários: Frankenstein (#84), Sherlock Holmes (#1661), Orgulho e Preconceito (#1342).

## Fases e critérios de pronto

Cada fase só fecha quando o critério passa. Dentro de uma fase, os dois trabalham em paralelo; alguns módulos independentes (marcados com ⇢) podem começar antes da fase oficial.

| Fase | O que se constrói | Pronto quando |
|---|---|---|
| 0. Preparação | Estrutura, `prepare_data.py`, dois datasets | Texto limpo com ≈ 40 símbolos em minúsculas (≈ 65 com maiúsculas) e estatísticas coerentes |
| 1. Dados | `text.py`, `batches.py` | `decode(encode(t)) == t`; formas dos lotes corretas; alvo = entrada deslocada em 1 |
| 2. Forward e perda | `rnn.py` forward (as duas classes), `losses.py` | Perda inicial ≈ ln(V) |
| 3. Backward | BPTT nas duas classes + gradcheck | Erro relativo < 1e-5 em todos os parâmetros; Single e Batched (B=1) dão perda e gradientes iguais |
| 4. Loop de treino | `train.py` (pasta do run completa), `optim.py` (clipping, Adagrad, Adam), validação, checkpoint do melhor, amostras, limite de tempo | Decora um texto minúsculo (perda ~0) e gera nomes plausíveis no names.txt; a pasta do run tem todos os arquivos do contrato |
| 5. Geração e avaliação | `generate.py` (`--prime`, `--temperature`, `--length`), `evaluate.py`, `report.py` | Temperaturas 0,5 / 1,0 / 1,5 geram textos visivelmente diferentes; `report.py` gera tabela e curvas de um experimento de teste |
| 6. Experimentos | `benchmark.py` e os experimentos E01–E08 | Cada experimento tem seção completa no `RELATORIO.md`, com runs no git |
| 7. Acabamento | Treino final (E09), `RELATORIO.md`, revisão do CONCEITOS.md, `check_refs.py`, README com ordem de leitura | `check_refs` sem avisos, todos os testes passam e o relatório está completo |

## Experimentos e relatório

Toda decisão do plano que pode ser medida vira um experimento, e todos entram no `RELATORIO.md`. O relatório também prova que a implementação está correta, com os números dos critérios de pronto das fases.

### Protocolo

1. **Antes de rodar**, escreva a seção do experimento no `RELATORIO.md`: a decisão que ele valida, a hipótese, a variável e seus valores, a configuração fixa (a base), o orçamento, as seeds e a máquina.
2. Rode cada configuração com `--run-name <ID>-<variável><valor>-s<seed>` (por exemplo `E04-h512-s1`). O `report.py` agrupa os runs pelo prefixo do ID.
3. Mude só a variável do experimento; o resto fica na [base](#configuração-base). Compare com o mesmo orçamento de tempo real, e registre também os caracteres vistos, para separar "aprende melhor" de "processa mais rápido".
4. Todos os runs de uma comparação rodam **na mesma máquina**, ligada na tomada e sem outro processo pesado. O `config.json` registra a máquina. Tempos de máquinas diferentes não se comparam.
5. Rode `evaluate.py` em cada run (validação inteira) e depois `report.py <ID>`, que gera a tabela e as curvas em `relatorio/`.
6. Commite a pasta `runs/` (sem os `.npz`) e escreva o resultado e a conclusão no relatório. Se a diferença entre configurações for menor que a diferença entre seeds, é empate: diga isso em vez de escolher uma.

### Experimentos previstos

| ID | Decisão que valida | Valores | Seeds | Runs | Responsável |
|---|---|---|---|---|---|
| E01 | Orçamento: que tamanho de modelo cabe em 2 h | `benchmark.py`: H 128/256/512/1024 × B 1/32/128, V 39/65 (o TinyStories em minúsculas e com maiúsculas); mais um run de 15 min para medir a perda de velocidade quando o Air esquenta | — | — | Eduardo (o `benchmark.py` é da Nicole) |
| E02 | Maiúsculas × minúsculas | `--lowercase` sim / não, comparados pelo bpc com `--fold-case` e pelas amostras | 2 | 4 | Eduardo |
| E03 | Tamanho do texto de treino | `--train-chars` 1M / 3M / 10M / tudo | 1 | 4 | Eduardo |
| E04 | Tamanho da rede | `--hidden-size` 128 / 256 / 512 / 1024 | 1 | 4 | Eduardo |
| E05 | Passos de BPTT | `--seq-length` 25 / 50 / 100 | 1 | 3 | Eduardo |
| E06 | Otimizador e taxa | Adagrad 0,05 / 0,1 / 0,2; Adam 0,00025 / 0,0005 / 0,001 / 0,002 / 0,005 | 1 | 8 | Eduardo |
| E07 | Lote | `--batch-size` 32 / 128 | 1 | 2 | Eduardo |
| E08 | Temperatura na geração | 0,5 / 0,8 / 1,0 / 1,5 no modelo do E09, com amostras lado a lado | — | — | Eduardo |
| E09 | Treino final | melhor combinação de E02–E07, 120 min | 1 | 1 | Eduardo |

São ~23 runs de 20 min, ~8 h de máquina, mais as 2 h do E09. Se E03 e E04 apontarem para os extremos maiores, vale uma grade 2×2 (H 256/512 × treino 3M/tudo) para confirmar que a rede maior precisa de mais dados.

### Estrutura do RELATORIO.md

1. **Implementação validada:** erro do gradcheck por parâmetro nas duas classes, equivalência Single × Batched, perda inicial × ln(V), decorar um texto minúsculo, testes passando.
2. **Um capítulo por experimento (E01–E08):** decisão, hipótese, configuração, tabela (bpc final, caracteres vistos, passadas, caracteres/s), curvas, amostras e conclusão.
3. **Modelo final (E09):** configuração, curvas, bpc e amostras em três temperaturas.
4. **Limitações:** uma máquina só, poucas seeds, orçamento curto nos experimentos.

O `report.py` usa só a biblioteca padrão (sem matplotlib). Ele lê `runs/<ID>-*/`, escreve a tabela em Markdown e desenha as curvas como SVG escrito à mão: `val_loss` por caracteres vistos e por tempo, uma linha por run.

## Divisão do trabalho

Regra geral: **cada pessoa é dona dos módulos que escreve e das seções `[Cxx]` desses módulos no CONCEITOS.md.** Mudanças num módulo do outro passam pela revisão de quem é responsável por ele.

| Fase | Eduardo | Nicole |
|---|---|---|
| 0 | Estrutura do repo (`charrnn/`, `scripts/`, `tests/`, `requirements.txt`, esqueletos de README e CONCEITOS.md); ⇢ `check_refs.py` | Funções de limpeza em `text.py` + `prepare_data.py` (passos 1–6); baixar names.txt e Alice (e testar TinyStories) |
| Juntos | Fechar os [contratos entre módulos](#contratos-entre-módulos) | ← |
| 1 | `batches.py` + testes (C03, C04), usando arrays sintéticos até o `text.py` ficar pronto | Vocabulário, `encode`/`decode` em `text.py` + testes (C01, C02) |
| 2 | `losses.py` (C06, C07); `SingleRNN` init + forward (C05, C12) | `BatchedRNN` forward (C17); ⇢ `optim.py`: SGD, Adagrad, Adam, clipping (C11, C14) |
| 3 | `SingleRNN.backward` (C08); teste de equivalência Single × Batched com B=1 | `BatchedRNN.backward`; utilitário e testes de gradcheck para as duas classes (C13); C10 |
| 4 | `train.py`: loop, BPTT truncado com estado levado entre lotes, validação periódica, limite de tempo real (C09, C15), todas as flags da base, `--train-chars`, `--eval-chars` e a pasta do run | ⇢ `checkpoint.py`; ⇢ `sampling.py` com temperatura (C16), usado pelo `train.py` para as amostras periódicas; ⇢ `prepare_data --lowercase` com maiúsculas como padrão (ajustar testes, C01 e C02) |
| 5 | `report.py` (tabelas e curvas SVG) | — |

Todas as fases estão prontas: a etapa A (Nicole) e a etapa B (Eduardo, experimentos, relatório e README) foram concluídas. A divisão abaixo fica como registro. Depois das fases 0 a 4 e do `report.py`, o restante foi redividido em duas etapas seguidas: a da Nicole, agora, termina tudo de que os experimentos dependem; a do Eduardo, depois, roda os experimentos e fecha o projeto de uma vez.

**Etapa A — Nicole, agora (fases 4 e 5 e preparação da 6):**

1. Fechar o critério da fase 4: treinar no `names.txt` e conferir que gera nomes plausíveis. Antes, ver se a ordem do arquivo deixa só nomes raros na validação (cauda fixa, C03) e registrar a conclusão.
2. `generate.py` (`--prime`, `--temperature`, `--length`, lendo o `best.npz` de um run).
3. `evaluate.py`: validação inteira com `iterate_eval_chunks`, `--fold-case`, chaves `full_val_*` no `summary.json`.
4. Critérios da fase 5: temperaturas 0,5 / 1,0 / 1,5 visivelmente diferentes no names.txt e no Alice; `report.py` com tabela e curvas de um experimento de teste com runs reais.
5. `benchmark.py`, validado com uma rodada curta (os números do E01 são do Eduardo, medidos na máquina dos experimentos).
6. `RELATORIO.md`, seção 1 completa: erro do gradcheck por parâmetro nas duas classes e testes passando.
7. Revisar as seções de Eduardo no CONCEITOS.md (C03–C09, C12, C15) e completar a lista de [referências](#referências-citadas-no-conceitosmd) com as seções do Goodfellow citadas.

**Etapa B — Eduardo, de uma vez, depois que a etapa A estiver na `main` (fases 6 e 7):**

1. Regenerar `data/processed/` (TinyStories com e sem `--lowercase`) e rodar o E01 com o `benchmark.py` na máquina dos experimentos.
2. Todos os experimentos de treino, seguindo o [protocolo](#protocolo): E02, E03, E04, E05, E06 e E07, a grade 2×2 se E03 e E04 pedirem, e depois o E09 com a melhor combinação e o E08 no modelo do E09.
3. `RELATORIO.md`: um capítulo por experimento, o modelo final e as limitações.
4. Revisar as seções de Nicole no CONCEITOS.md (C01, C02, C10, C11, C13, C14, C16, C17).
5. README: como rodar, resultados e ordem de leitura.

Como todos os experimentos de treino ficam com o Eduardo, eles rodam na mesma máquina, como pede o protocolo.

Pontos de sincronização (um precisa do outro):

- **Fim da fase 0:** contratos fechados. Sem isso, `SingleRNN` e `BatchedRNN` divergem e o teste de equivalência quebra.
- **Fase 3:** o teste de equivalência (Eduardo) precisa das duas classes; o gradcheck (Nicole) precisa do `SingleRNN.backward`. Quem terminar antes escreve o teste contra a interface e espera o outro.
- **Fase 4:** `train.py` (Eduardo) integra `optim.py`, `checkpoint.py` e `sampling.py` (Nicole). Como os três começam cedo (⇢), devem estar prontos quando o loop começar.
- **Etapa A → etapa B:** o Eduardo começa quando `generate.py`, `evaluate.py` e `benchmark.py` estiverem na `main`. O formato da pasta do run está nos [contratos para experimentos](#contratos-para-experimentos); quem mudar um campo atualiza o contrato no mesmo commit.
- **Dentro da etapa B:** os experimentos dependem do E01 para dimensionar cada treino dentro do orçamento (tempo ≈ caracteres × passadas / caracteres por segundo). E09 depende das conclusões de E02–E07, e E08 do modelo do E09.

Fluxo de git: uma branch por tarefa (`eduardo/batches`, `nicole/optim` etc.) e PR para `main`; o outro revisa. Antes de abrir o PR, rode os testes e o `check_refs`.

## Referências citadas no CONCEITOS.md

- Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015) e o gist `min-char-rnn.py` — C01, C02, C04, C05, C07, C08, C09, C11, C16
- Goodfellow, Bengio e Courville, *Deep Learning*: seção 3.13 (C07); 4.1 (C06); 5.2 (C15); 5.3 (C03); 6.2.2.3 (C02, C06, C07); 7.8 (C15); 8.1.3 (C17); 8.4 (C12); 10.1 e 10.2, equações 10.8 a 10.11 (C05); 10.2.2 (C08); 10.7 (C10); 11.5 (C13); cap. 10 em geral (C02, C04, C09)
- Williams e Peng, *An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories* (1990) — C09
- Pascanu, Mikolov e Bengio, *On the difficulty of training recurrent neural networks* (2013) — C10 (seções 2 e 3), C11 (seção 3.2)
- Glorot e Bengio, *Understanding the difficulty of training deep feedforward neural networks* (2010), seção 4.2.1 e equação 16 — C12
- Duchi, Hazan e Singer, Adagrad (2011); Kingma e Ba, Adam (2014) — C14
- Stanford CS231n, notas *Neural Networks Part 3* ("Gradient checks") — C13
- Hinton, Vinyals e Dean, *Distilling the Knowledge in a Neural Network* (2015), seção 2 — C16
- Documentação do NumPy, `numpy.ufunc.at` — C17
