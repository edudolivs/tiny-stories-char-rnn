# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Projeto

Char-RNN (RNN simples, vanilla) escrita à mão em Python usando **apenas NumPy e a biblioteca padrão**. O modelo aprende a prever o próximo caractere de um texto em inglês e depois gera texto novo. Forward, backward (BPTT), otimizadores e amostragem são implementados do zero. LSTM está fora do escopo.

Plano completo (fonte de verdade para decisões): https://claude.ai/artifact/MxSr48DxtCGg55CidMQgny

Equipe: **Eduardo** e **Nicole**. A divisão de trabalho está em [Divisão do trabalho](#divisão-do-trabalho).

Estado: o repositório começou vazio. Os comandos e a estrutura abaixo descrevem o plano; atualize este arquivo se algo mudar na implementação.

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
python -m scripts.prepare_data tinystories --max-chars 3000000
python -m scripts.train --max-minutes 120
python -m scripts.generate --prime "once upon a time" --temperature 0.8 --length 500
python -m scripts.benchmark
python -m scripts.check_refs
```

`prepare_data` aceita `names`, `alice`, `frankenstein`, `sherlock`, `pride`, `shakespeare` e `tinystories` (validação do TinyStories; `--max-chars` recua até a última linha em branco para não partir uma história). Baixa para `data/raw/` (reaproveita o arquivo se já existir) e grava o texto limpo em `data/processed/`; a pasta `data/` fica fora do git. No Python do python.org para macOS, um `CERTIFICATE_VERIFY_FAILED` no download se resolve rodando `Install Certificates.command`, da pasta do Python em Aplicativos.

(Nomes de subcomandos/flags além de `--keep-digits`, `--max-chars`, `--max-minutes`, `--prime`, `--temperature` e `--length` ainda não estão definidos no plano; ajuste aqui quando forem implementados.)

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
scripts/        # prepare_data, train, generate, benchmark, check_refs
tests/          # gradcheck, formas das matrizes, encode/decode, equivalência Single×Batched
data/raw/       # textos baixados, sem alteração
data/processed/ # textos limpos
```

Ordem de leitura e de dependência: `text` → `batches` → `losses` → `rnn` → `optim` → `train` → `sampling`. **Cada módulo depende só dos anteriores**; não introduza imports na direção contrária.

### Pré-processamento (`prepare_data.py` + `text.py`)

Passos, nesta ordem: (1) remove cabeçalho/rodapé do Gutenberg (`*** START OF` / `*** END OF`); no TinyStories troca `<|endoftext|>` por linha em branco e corta em `--max-chars`; (2) normaliza Unicode (aspas curvas → `'` `"`, travessões → `-`, remove acentos); (3) minúsculas; (4) mantém só `a-z`, espaço, `\n` e `. , ; : ! ? ' " - ( )`, mais dígitos se `--keep-digits`; (5) junta espaços repetidos e limita a 2 quebras de linha seguidas; (6) imprime estatísticas (tamanho, vocabulário, frequência por caractere, contagem de cada caractere descartado). Meta: vocabulário ≈ 40 símbolos.

### Contratos entre módulos

Estes contratos permitem que Eduardo e Nicole trabalhem em paralelo. **Fechem-nos juntos na fase 0** antes de escrever código dependente; se mudarem, atualizem esta seção no mesmo commit.

- **Parâmetros** (dict compartilhado pelas duas classes, convenção de vetores-linha, `V` = vocabulário, `H` = tamanho oculto): `W_xh (V, H)`, `W_hh (H, H)`, `W_hy (H, V)`, `b_h (H,)`, `b_y (V,)`. Recorrência: `h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)`, `logits_t = h_t @ W_hy + b_y`. Gradientes usam as mesmas chaves.
- **Perda:** entropia cruzada **média por caractere** (é o que faz a perda inicial ≈ ln(V) ≈ 3,7 para V = 40); perplexidade = `exp(perda)`.
- **Modelo:** `forward(inputs, targets, h_prev) -> (loss, h_last, cache)`, `backward(cache) -> grads`, `step(char_idx, h) -> (logits, h_next)` para amostragem. `SingleRNN`: `inputs`/`targets` `(T,)`, `h` `(H,)`. `BatchedRNN`: `(B, T)` e `(B, H)`.
- **Vocabulário** (`charrnn/text.py`): `Vocabulary.from_text(text)` monta o vocabulário com o texto inteiro, antes da divisão treino/validação; `vocab.chars` é a lista ordenada de caracteres (é o que o checkpoint guarda; `Vocabulary(chars)` reconstrói); `vocab.size` = `V`; `vocab.encode(text) -> np.ndarray int64 (N,)`, que levanta `ValueError` com caractere desconhecido; `vocab.decode(indices) -> str`. `one_hot(indices, V)` devolve float64 com forma `indices.shape + (V,)`.
- **Lotes:** `iterate_batches(data, batch_size, seq_length)` gera `(inputs, targets)` inteiros `(B, T)`, com `targets` = `inputs` deslocado em 1 caractere, e lotes contíguos (a linha `b` do lote `k+1` continua a linha `b` do lote `k`) para o estado oculto ser levado adiante.
- **Otimizadores:** classes com `update(params, grads)` que alteram `params` no lugar; `clip_gradients(grads, clip)` limita cada componente (`np.clip`).
- **Checkpoint:** um `.npz` com parâmetros, vocabulário e configuração (hiperparâmetros), suficiente para `generate.py` funcionar sozinho.

### Hiperparâmetros iniciais

`hidden_size` 128 (256 no treino principal), `seq_length` 50, `batch_size` 32 (1 na versão sem lotes), `learning_rate` 0,1 Adagrad / 0,002 Adam, `clip` 5,0, `eval_every` 500, `sample_every` 1000 (200 caracteres), `max_minutes` 120, `seed` fixa.

### Datasets

Desenvolvimento: `names.txt` (makemore, ~230 mil caracteres, treina em minutos) e depois Alice (Gutenberg #11, ~145 mil, 10–20 min). Treino principal: TinyStories, primeiros 1–3 MB da validação. Alternativa ao principal: Tiny Shakespeare (~1,1 milhão; 65 → 39 símbolos com minúsculas). Intermediários: Frankenstein (#84), Sherlock Holmes (#1661), Orgulho e Preconceito (#1342).

## Fases e critérios de pronto

Cada fase só fecha quando o critério passa. Dentro de uma fase, os dois trabalham em paralelo; alguns módulos independentes (marcados com ⇢) podem começar antes da fase oficial.

| Fase | O que se constrói | Pronto quando |
|---|---|---|
| 0. Preparação | Estrutura, `prepare_data.py`, dois datasets | Texto limpo com ≤ ~40 símbolos e estatísticas coerentes |
| 1. Dados | `text.py`, `batches.py` | `decode(encode(t)) == t`; formas dos lotes corretas; alvo = entrada deslocada em 1 |
| 2. Forward e perda | `rnn.py` forward (as duas classes), `losses.py` | Perda inicial ≈ ln(V) |
| 3. Backward | BPTT nas duas classes + gradcheck | Erro relativo < 1e-5 em todos os parâmetros; Single e Batched (B=1) dão perda e gradientes iguais |
| 4. Loop de treino | `train.py`, `optim.py` (clipping, Adagrad, Adam), log CSV, validação, checkpoint do melhor, amostras, limite de tempo | Decora um texto minúsculo (perda ~0) e gera nomes plausíveis no names.txt |
| 5. Geração | `generate.py` (`--prime`, `--temperature`, `--length`) | Temperaturas 0,5 / 1,0 / 1,5 geram textos visivelmente diferentes |
| 6. Benchmark e experimentos | `benchmark.py`; tabela no README variando hidden (64/128/256), seq (25/50/100) e taxa de aprendizado | Curvas de treino/validação e amostras para cada experimento |
| 7. Acabamento | Revisão do CONCEITOS.md, `check_refs.py`, README com ordem de leitura | `check_refs` sem avisos e todos os testes passam |

## Divisão do trabalho

Regra geral: **cada pessoa é dona dos módulos que escreve e das seções `[Cxx]` desses módulos no CONCEITOS.md.** Mudanças num módulo do outro passam pela revisão de quem é responsável por ele.

| Fase | Eduardo | Nicole |
|---|---|---|
| 0 | Estrutura do repo (`charrnn/`, `scripts/`, `tests/`, `requirements.txt`, esqueletos de README e CONCEITOS.md); ⇢ `check_refs.py` | Funções de limpeza em `text.py` + `prepare_data.py` (passos 1–6); baixar names.txt e Alice (e testar TinyStories) |
| Juntos | Fechar os [contratos entre módulos](#contratos-entre-módulos) | ← |
| 1 | `batches.py` + testes (C03, C04), usando arrays sintéticos até o `text.py` ficar pronto | Vocabulário, `encode`/`decode` em `text.py` + testes (C01, C02) |
| 2 | `losses.py` (C06, C07); `SingleRNN` init + forward (C05, C12) | `BatchedRNN` forward (C17); ⇢ `optim.py`: SGD, Adagrad, Adam, clipping (C11, C14) |
| 3 | `SingleRNN.backward` (C08); teste de equivalência Single × Batched com B=1 | `BatchedRNN.backward`; utilitário e testes de gradcheck para as duas classes (C13); C10 |
| 4 | `train.py`: loop, BPTT truncado com estado levado entre lotes, validação periódica, log CSV, limite de tempo real (C09, C15) | ⇢ `checkpoint.py`; ⇢ `sampling.py` com temperatura (C16), usado pelo `train.py` para as amostras periódicas |
| 5 | Validar o critério de temperaturas no names.txt e no Alice | `generate.py` |
| 6 | Experimentos de `hidden_size` (64/128/256) | `benchmark.py`; experimentos de `seq_length` (25/50/100) e taxa de aprendizado |
| 7 | Revisar as seções de Nicole no CONCEITOS.md; rodar treino principal (TinyStories) | Revisar as seções de Eduardo no CONCEITOS.md; README (como rodar, resultados, ordem de leitura) |

Pontos de sincronização (um precisa do outro):

- **Fim da fase 0:** contratos fechados. Sem isso, `SingleRNN` e `BatchedRNN` divergem e o teste de equivalência quebra.
- **Fase 3:** o teste de equivalência (Eduardo) precisa das duas classes; o gradcheck (Nicole) precisa do `SingleRNN.backward`. Quem terminar antes escreve o teste contra a interface e espera o outro.
- **Fase 4:** `train.py` (Eduardo) integra `optim.py`, `checkpoint.py` e `sampling.py` (Nicole). Como os três começam cedo (⇢), devem estar prontos quando o loop começar.
- **Fase 6:** os experimentos dependem do `benchmark.py` para dimensionar cada treino dentro de 2 h (tempo ≈ caracteres × passadas / caracteres por segundo).

Fluxo de git: uma branch por tarefa (`eduardo/batches`, `nicole/optim` etc.) e PR para `main`; o outro revisa. Antes de abrir o PR, rode os testes e o `check_refs`.

## Referências citadas no CONCEITOS.md

- Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015) e o gist `min-char-rnn.py` — C01, C05, C16
- Goodfellow, Bengio e Courville, *Deep Learning*, cap. 10 — C05, C08, C09, C10
- Pascanu, Mikolov e Bengio, *On the difficulty of training recurrent neural networks* (2013) — C10, C11
- Glorot e Bengio (2010) — C12
- Duchi, Hazan e Singer, Adagrad (2011); Kingma e Ba, Adam (2014) — C14
- Stanford CS231n, notas sobre checagem de gradiente — C13
