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

Com lote de tamanho 1, `SingleRNN` e `BatchedRNN` dão a mesma perda e os mesmos gradientes: (a preencher).

### Perda inicial × ln(V)

Perda média por caractere com pesos recém-inicializados, comparada com ln(V): (a preencher).

### Decorar um texto minúsculo

Perda ao treinar repetidamente num texto curto (deve chegar perto de 0): (a preencher).

### Testes passando

Saída de `python -m unittest discover -s tests -v` e de `python -m scripts.check_refs`: (a preencher).

## 2. Experimentos

Cada experimento muda uma variável a partir da configuração base (seção "Configuração base" do CLAUDE.md). A seção é escrita antes de rodar (decisão, hipótese, variável, configuração fixa, orçamento, seeds, máquina); o resultado traz a tabela (bpc final, caracteres vistos, passadas, caracteres/s), as curvas e as amostras.

### E01 — Orçamento de tempo

Responsável: Nicole.

- **Decisão que valida:** Orçamento: que tamanho de modelo cabe em 2 h.
- **Hipótese:** (a preencher)
- **Variável e valores:** `benchmark.py`: H 128 / 256 / 512 / 1024 × B 1 / 32 / 128, V 37 / 63; mais um run de 15 min para medir a perda de velocidade quando o Air esquenta.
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
