# Relatório

Relatório final do projeto: a primeira parte prova que a implementação está correta; a segunda reúne os experimentos que validam cada decisão do plano (protocolo na seção "Experimentos e relatório" do [CLAUDE.md](CLAUDE.md)). Tabelas e curvas são geradas por `python -m scripts.report <ID>` em `relatorio/`; os runs ficam em `runs/<ID>-*/`.

Métrica principal: bits por caractere na validação (`bpc = perda / ln 2`).

## 1. Implementação validada

### Gradcheck por parâmetro

Erro relativo entre o gradiente analítico e o numérico, em cada parâmetro, nas duas classes (critério: < 1e-5).

| Parâmetro | `SingleRNN` | `BatchedRNN` |
|---|---|---|
| `W_xh` | (a preencher) | (a preencher) |
| `W_hh` | (a preencher) | (a preencher) |
| `W_hy` | (a preencher) | (a preencher) |
| `b_h` | (a preencher) | (a preencher) |
| `b_y` | (a preencher) | (a preencher) |

### Equivalência Single × Batched

Com lote de tamanho 1 e os mesmos pesos (mesma seed), `SingleRNN` e `BatchedRNN` dão a mesma perda, o mesmo estado final e os mesmos gradientes (`tests/test_equivalence.py`). Nos três casos testados (V/H/T = 5/4/7, 37/32/50 e 63/64/25, com `h_prev` diferente de zero e um caractere repetido na sequência):

| Grandeza | Maior diferença absoluta |
|---|---|
| perda | 0 |
| estado final `h_last` | 0 |
| gradientes (todos os parâmetros) | 1,5e-16 |

O teste confere tolerâncias (relativa de 1e-12 na perda e 1e-10 nos arrays); as diferenças da tabela foram medidas à parte, nos mesmos casos. A diferença nos gradientes é arredondamento: as somas sobre o tempo são feitas em outra ordem. Depois de 20 passos de treino com clipping e Adam, os pesos das duas classes continuam iguais (tolerância relativa de 1e-8).

### Perda inicial × ln(V)

Perda média por caractere com pesos recém-inicializados (pesos com seed 1, sequência aleatória de 200 caracteres com seed 2, como em `tests.test_rnn.TestForward.test_initial_loss_is_close_to_ln_v`), comparada com ln(V):

| V | H | Perda | ln V |
|---|---|---|---|
| 37 | 128 | 3,694 | 3,611 |
| 37 | 256 | 3,698 | 3,611 |
| 63 | 128 | 4,212 | 4,143 |
| 63 | 256 | 4,172 | 4,143 |

O excesso fica entre 0,03 e 0,09 nat. É o esperado: com logits de desvio σ ≈ 0,3 depois da inicialização Glorot, a perda esperada é ≈ ln V + σ²/2 (C07, C12). Os testes das duas classes aceitam diferença de até 0,15 nat em relação a ln(V).

### Decorar um texto minúsculo

A frase `the quick brown fox jumps over the lazy dog.` seguida de quebra de linha, repetida 8 vezes (360 caracteres: 324 de treino e 36 de validação), `SingleRNN` com H = 64, `seq_length` 25, Adam 0,01. Comando:

```bash
python -m scripts.train --data <arquivo> --batch-size 1 --hidden-size 64 --seq-length 25 --learning-rate 0.01 --eval-every 200 --eval-chars 100 --max-steps 1500 --run-name decorar-s1
```

| Passo | Treino (nats) | Validação (nats) |
|---|---|---|
| 200 | 0,190 | 0,229 |
| 400 | 0,002 | 0,233 |
| 800 | 0,000 | 0,240 |
| 1500 | 0,000 | 0,247 |

O modelo decora o treino (perda 0). A validação aqui não mede generalização: os 36 caracteres (` brown fox jumps over the lazy dog.` e a quebra de linha) são um trecho do próprio texto de treino. Quase toda a sua perda vem dos 4 primeiros caracteres, previstos com estado zero no meio da frase. Depois deles a perda é ≈ 0, e a pequena subida ao longo do treino vem de o modelo ficar mais confiante nesse começo sem contexto. O exemplo de overfitting (C15) fica para os runs reais. O teste `tests.test_train.TestMain.test_memorizes_a_tiny_text` exige perda de treino < 0,01 em 1000 passos.

### Testes passando

Saída de `python -m unittest discover -s tests -v` e de `python -m scripts.check_refs`: (a preencher).

## 2. Experimentos

Cada experimento muda uma variável a partir da configuração base (seção "Configuração base" do CLAUDE.md). A seção é escrita antes de rodar (decisão, hipótese, variável, configuração fixa, orçamento, seeds, máquina); o resultado traz a tabela (bpc final, caracteres vistos, passadas, caracteres/s), as curvas e as amostras.

### E01 — Orçamento de tempo

Responsável: Nicole.

- **Decisão que valida:** Orçamento: que tamanho de modelo cabe em 2 h.
- **Hipótese:** (a preencher)
- **Variável e valores:** `benchmark.py`: H 128 / 256 / 512 / 1024 × B 1 / 32 / 128, V 39 / 65; mais um run de 15 min para medir a perda de velocidade quando o Air esquenta.
- **Configuração fixa:** (a preencher)
- **Orçamento:** (a preencher)
- **Seeds:** (a preencher)
- **Máquina:** (a preencher)
- **Runs:** (a preencher)
- **Resultado:** (a preencher)
- **Conclusão:** (a preencher)

### E02 — Maiúsculas × minúsculas

Responsável: Nicole.

- **Decisão que valida:** Maiúsculas × minúsculas.
- **Hipótese:** (a preencher)
- **Variável e valores:** `--lowercase` sim / não, comparados pelo bpc com `--fold-case` e pelas amostras.
- **Configuração fixa:** (a preencher)
- **Orçamento:** (a preencher)
- **Seeds:** (a preencher)
- **Máquina:** (a preencher)
- **Runs:** (a preencher)
- **Resultado:** (a preencher)
- **Conclusão:** (a preencher)

### E03 — Tamanho do texto de treino

Responsável: Eduardo.

- **Decisão que valida:** Tamanho do texto de treino.
- **Hipótese:** (a preencher)
- **Variável e valores:** `--train-chars` 1M / 3M / 10M / tudo.
- **Configuração fixa:** (a preencher)
- **Orçamento:** (a preencher)
- **Seeds:** (a preencher)
- **Máquina:** (a preencher)
- **Runs:** (a preencher)
- **Resultado:** (a preencher)
- **Conclusão:** (a preencher)

### E04 — Tamanho da rede

Responsável: Eduardo.

- **Decisão que valida:** Tamanho da rede.
- **Hipótese:** (a preencher)
- **Variável e valores:** `--hidden-size` 128 / 256 / 512 / 1024.
- **Configuração fixa:** (a preencher)
- **Orçamento:** (a preencher)
- **Seeds:** (a preencher)
- **Máquina:** (a preencher)
- **Runs:** (a preencher)
- **Resultado:** (a preencher)
- **Conclusão:** (a preencher)

### E05 — Passos de BPTT

Responsável: Nicole.

- **Decisão que valida:** Passos de BPTT.
- **Hipótese:** (a preencher)
- **Variável e valores:** `--seq-length` 25 / 50 / 100.
- **Configuração fixa:** (a preencher)
- **Orçamento:** (a preencher)
- **Seeds:** (a preencher)
- **Máquina:** (a preencher)
- **Runs:** (a preencher)
- **Resultado:** (a preencher)
- **Conclusão:** (a preencher)

### E06 — Otimizador e taxa

Responsável: Nicole.

- **Decisão que valida:** Otimizador e taxa de aprendizado.
- **Hipótese:** (a preencher)
- **Variável e valores:** `--optimizer` e `--learning-rate`: Adagrad 0,05 / 0,1 / 0,2; Adam 0,001 / 0,002 / 0,005.
- **Configuração fixa:** (a preencher)
- **Orçamento:** (a preencher)
- **Seeds:** (a preencher)
- **Máquina:** (a preencher)
- **Runs:** (a preencher)
- **Resultado:** (a preencher)
- **Conclusão:** (a preencher)

### E07 — Lote

Responsável: Eduardo.

- **Decisão que valida:** Tamanho do lote.
- **Hipótese:** (a preencher)
- **Variável e valores:** `--batch-size` 32 / 128.
- **Configuração fixa:** (a preencher)
- **Orçamento:** (a preencher)
- **Seeds:** (a preencher)
- **Máquina:** (a preencher)
- **Runs:** (a preencher)
- **Resultado:** (a preencher)
- **Conclusão:** (a preencher)

### E08 — Temperatura na geração

Responsável: Eduardo.

- **Decisão que valida:** Temperatura na geração.
- **Hipótese:** (a preencher)
- **Variável e valores:** `generate --temperature` 0,5 / 0,8 / 1,0 / 1,5 no modelo do E09, com amostras lado a lado.
- **Configuração fixa:** (a preencher)
- **Orçamento:** (a preencher)
- **Seeds:** (a preencher)
- **Máquina:** (a preencher)
- **Runs:** (a preencher)
- **Resultado:** (a preencher)
- **Conclusão:** (a preencher)

## 3. Modelo final (E09)

Responsável: Eduardo e Nicole.

- **Configuração:** melhor combinação de E02–E07, 120 min (a preencher).
- **Curvas:** (a preencher)
- **bpc na validação inteira:** (a preencher)
- **Amostras em três temperaturas:** (a preencher)

## 4. Limitações

(a preencher) Pontos a discutir: uma máquina só, poucas seeds, orçamento curto nos experimentos.
