# Relatório

Relatório final do projeto: a primeira parte prova que a implementação está correta; a segunda reúne os experimentos que validam cada decisão do plano (protocolo na seção "Experimentos e relatório" do [CLAUDE.md](CLAUDE.md)). Tabelas e curvas são geradas por `python -m scripts.report <ID>` em `relatorio/`; os runs ficam em `runs/<ID>-*/`.

Métrica principal: bits por caractere na validação (`bpc = perda / ln 2`).

**Resumo.** O modelo final (E09: H 512, Adam 0,0005, lote 32, 50 passos de BPTT, TinyStories com maiúsculas, 2 h num MacBook Air M4) chega a **1,310 bpc** na validação inteira, contra 6,02 do chute uniforme. Os experimentos, de 20 min cada, mostraram que:
- a taxa do Adam era o que mais importava: 0,002 era instável, e 0,0005 ganhou 0,22 bpc (E06);
- manter as maiúsculas é melhor até na métrica que ignora a caixa (E02);
- mais texto de treino sempre ajudou (E03);
- H 512 é o melhor tamanho no tempo dado. A H 1024 aprende mais por caractere no começo, mas perdeu também com 2 h (E04, seção 3);
- 50 passos de BPTT e lote 32 ganham por pouco, mais por velocidade que por aprendizado (E05, E07);
- temperatura 0,8 dá o texto mais legível (E08).

## 1. Implementação validada

### Gradcheck por parâmetro

Erro relativo $\lVert a - n \rVert / (\lVert a \rVert + \lVert n \rVert)$ entre o gradiente analítico $a$ (backward) e o numérico $n$ (diferença centrada com $\varepsilon = 10^{-5}$), em cada parâmetro, nas duas classes (critério: < 1e-5; C13). Cada célula é o **pior** caso entre os testes de `tests/test_gradcheck.py`:

- `SingleRNN`: V = 5, H = 4, T = 7, com `h_prev` diferente de zero e caracteres repetidos, mais três seeds com V = 6, H = 5, T = 8;
- `BatchedRNN`: B = 3, V = 5, H = 4, T = 5, com o mesmo caractere em várias linhas e passos (o caso que exige `np.add.at`), mais B = 1, 2 e 6 com V = 6, H = 5, T = 7.

| Parâmetro | `SingleRNN` | `BatchedRNN` |
|---|---|---|
| `W_xh` | 7,6e-11 | 3,1e-10 |
| `W_hh` | 9,5e-11 | 2,6e-10 |
| `W_hy` | 6,6e-11 | 2,5e-10 |
| `b_h` | 1,3e-10 | 2,3e-10 |
| `b_y` | 8,3e-11 | 1,2e-10 |

Todos ficam pelo menos 4 ordens de grandeza abaixo do critério. O erro que sobra é o da diferença finita: $O(\varepsilon^2)$ do truncamento mais o arredondamento da perda dividido por $2\varepsilon$. Medido **componente a componente** ($|a_i - n_i| / (|a_i| + |n_i|)$), o pior caso é 2,2e-8 na `SingleRNN` e 7,5e-8 na `BatchedRNN`, sempre em componentes de gradiente muito pequeno, onde o arredondamento pesa mais; a maior diferença absoluta é 1,0e-10. Os testes também mostram que o gradcheck pega erros de verdade: um gradiente de `W_hh` transposto dá erro relativo de 0,46, e acumular `W_xh` com `+=` em vez de `np.add.at` dá 0,34 (`TestGradcheckCatchesBugs`).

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

### Nomes plausíveis no names.txt (critério da fase 4)

**A ordem do arquivo.** O `names.txt` não está embaralhado: os nomes vêm do mais frequente para o mais raro (`emma`, `olivia`, `ava`…) e, dentro de cada faixa de frequência, em ordem alfabética. São 1.285 quebras da ordem alfabética, uma por faixa. A validação é a cauda fixa de 10% (C03): 3.215 nomes, todos das faixas mais raras. A última faixa sozinha tem 1.925 nomes, de `aabir` a `zzyzx`. Medido à parte com um modelo de bigramas (suavização add-1) treinado no treino:

| Validação | Perda do bigrama (nats) |
|---|---|
| cauda fixa (a do projeto) | 2,577 |
| 10% sorteados (seed 1), mesmo tamanho | 2,454 |

Os nomes da cauda são ~0,12 nat mais difíceis que uma amostra sorteada. Fora isso, a cauda não é estranha: comprimento médio de 6,10 caracteres (6,13 no treino) e as 26 iniciais presentes. **Conclusão:** a divisão fica como está, porque o contrato pede a mesma validação contígua em todos os runs e o names.txt só serve ao desenvolvimento. A perda de validação no names deve ser lida como pessimista (nomes raros), e o critério da fase 4 é o das amostras. No TinyStories, que não é ordenado, o problema não deve existir (não foi medido).

**Lote 1 sente a ordem.** Com a `SingleRNN` (`--batch-size 1`), o modelo percorre o arquivo em ordem: nomes comuns no começo de cada passada, raros no fim. A validação acompanha a posição na passada. No run `dev-names-s1` (H = 128, Adam 0,002, 5 min, 47 passadas), da 3ª passada em diante:

| Posição na passada | Validação média (nats) | Treino médio (nats) |
|---|---|---|
| 0–10% (nomes comuns) | 2,465 | 2,266 |
| 50–60% | 2,538 | 2,154 |
| 80–90% (nomes raros, perto da validação) | 2,301 | 2,277 |

A validação melhora quando o modelo acabou de ver nomes parecidos com os dela e piora quando está longe dos nomes raros. Com lotes (B = 32, C04), cada linha cobre 1/32 do arquivo, então todo passo mistura nomes comuns e raros, e o efeito some: nos runs do T01, a validação não depende da posição na passada. Na mesma H = 128, a validação inteira (`evaluate.py`) é de 2,076 nats (2,995 bpc) no `dev-names-s1` e de 1,834 nats (2,646 bpc) no `T01-h128-s1`. Essa diferença não isola o efeito da ordem: entre os dois runs também mudam o ruído do gradiente (lote 1 × 32, com o mesmo Adam 0,002), os caracteres vistos até o melhor ponto (1,2 milhão × 10,6 milhões) e o `--eval-every` (500 × 100), que afeta a escolha do melhor checkpoint.

**Amostras.** Do `T01-h64-s1`, o run de menor perda (1,762 nats, 2,541 bpc), com `python -m scripts.generate runs/T01-h64-s1 --temperature 0.5 1.0 1.5 --length 120`, quebras de linha trocadas por espaço:

| τ | Amostra |
|---|---|
| 0,5 | rohiann saylen selen seylan silena selianda sellania sellis seneth sesa sena shara sharee shadem sharin shaiya shara |
| 1,0 | ruby brin khardell collyse chylani cemedgra cerrande ceiston agrice colite costyn cnedsa coli codie corrie cyle ctefen |
| 1,5 | qxez nohe sleven sihnaiysea symanieo sibise timparki vecrutha toukamiuaheah uspsoltan lalen lajean leison lezab liraekle |

Os nomes são plausíveis: pronunciáveis, com finais típicos (`-a`, `-ie`, `-ton`, `-ell`). A τ = 0,5, nomes seguidos começam com as mesmas letras (`sel…`, `sha…`). O modelo aprendeu a ordem alfabética do arquivo, porque o estado oculto passa de um nome para o seguinte (C09). Medido em 20 mil caracteres gerados por temperatura (seed 1):

| Run | τ | Nomes | Já existem no names.txt | Distintos | Comprimento médio |
|---|---|---|---|---|---|
| `T01-h64-s1` | 0,5 | 2.929 | 43% | 63% | 5,8 |
| `T01-h64-s1` | 1,0 | 2.817 | 16% | 98% | 6,1 |
| `T01-h64-s1` | 1,5 | 2.586 | 6% | 100% | 6,7 |
| `T01-h128-s1` | 1,0 | 2.885 | 20% | 97% | 5,9 |
| `dev-names-s1` (lote 1) | 1,0 | 2.739 | 10% | 99% | 6,3 |

Com τ = 1, a maior parte é nome novo; o comprimento médio fica perto dos 6,1 do arquivo. Critério da fase 4 cumprido. A pasta de cada run tem os cinco arquivos do contrato; os `best.npz` ficam fora do git.

### Temperaturas visivelmente diferentes (critério da fase 5)

No names.txt, a tabela da seção anterior já mostra a diferença: a τ = 0,5 o modelo repete nomes conhecidos (43% já existem, só 63% distintos); a τ = 1,5 quase tudo é novo e os nomes ficam mais longos e menos pronunciáveis (`qxez`, `toukamiuaheah`).

No Alice, o run `dev-alice-s1` usou H = 256, lote 16, Adam 0,002 e 10 min (V = 65, com maiúsculas):

```bash
python -m scripts.train --data data/processed/alice.txt --hidden-size 256 --batch-size 16 --eval-every 100 --sample-every 500 --max-minutes 10 --run-name dev-alice-s1
python -m scripts.generate runs/dev-alice-s1 --prime "Alice" --temperature 0.5 1.0 1.5 --length 300
```

Trechos de cada amostra (as amostras completas têm 300 caracteres, seed 1):

| τ | Amostra (começa depois do prime `Alice`) |
|---|---|
| 0,5 | `was it had not a greation, and then the sack, whing the Mouse was something to the jury sook it was and a lorg and a minute of the was and I dan't a time with out of the same a tine was, wore said to herself, "you had to dien the forto to day` |
| 1,0 | `was it lats remark!" / aug, "y she was angress, and began, ciclise sould, bank winl was gor ie mariog, but It last!" / "I the March hourefse-"` |
| 1,5 | `wat just / rell"? / "Ahikeshing what'sl oicklr went sook behtned / rould!'s / exil!" spididlas din" 'Sh of") tion!` |

(`/` = quebra de linha.) A τ = 0,5 o texto é quase todo de palavras do livro (`Mouse`, `jury`, `said to herself`, `March Hare`, `Duchess`), com frases que se repetem. A τ = 1,0 aparecem diálogos com aspas e pontuação no lugar certo, mas muitas palavras inventadas. A τ = 1,5 a pontuação vira ruído (`'s`, `")`) e as palavras se desfazem. Critério da fase 5 cumprido nos dois textos.

O run também é um exemplo real de overfitting (C15). O Alice tem só 129 mil caracteres de treino, e o run fez 787 passadas por eles:

| Passo | Passadas | Treino (nats) | Validação (nats) |
|---|---|---|---|
| 500 | 3,1 | 2,001 | 2,040 |
| 3.500 | 21,7 | 1,376 | **1,749** |
| 10.000 | 62 | 1,136 | 1,827 |
| 60.000 | 372 | 0,950 | 1,929 |
| 127.014 | 787 | 1,004 | 1,806 |

Até uns 60 mil passos, o treino cai e a validação sobe, o padrão do overfitting. Na segunda metade a tendência se inverte: o treino volta a subir (média de 0,94 nats entre os passos 60 mil e 70 mil, 1,03 entre 120 mil e 127 mil) e a validação melhora um pouco (1,92 → 1,82), sem voltar ao mínimo. O melhor checkpoint é o do passo 3.500, aos 16 s. A validação inteira com `evaluate.py --fold-case` dá 2,523 bpc com caixa e 2,472 bpc ignorando a caixa: 0,05 bpc da perda vem de errar entre maiúscula e minúscula.

### `report.py` num experimento de teste (T01)

Dois runs reais no names.txt (H = 64 e 128, lote 32, avaliação a cada 100 passos, 3 min cada), avaliados com `evaluate.py --fold-case` e resumidos com `python -m scripts.report T01`. A tabela e as duas curvas estão em [relatorio/T01.md](relatorio/T01.md).

| Run | bpc (validação inteira) | Passadas | Caracteres/s | Melhor passo |
|---|---|---|---|---|
| `T01-h64-s1` | 2,541 | 631 | 775 mil | 81.010 (o último) |
| `T01-h128-s1` | 2,646 | 375 | 456 mil | 6.600 |

O H = 128 vence nos primeiros passos, mas depois de uns 6.600 passos a validação para de melhorar (platô em ~1,86–1,87 nats, com o mínimo de 1,834 numa série ruidosa) enquanto o treino segue caindo (1,67 → 1,56): começo de overfitting. O H = 64 ainda melhorava quando o tempo acabou. Com 205 mil caracteres de treino, o modelo menor ganha no mesmo orçamento. Com o TinyStories inteiro (~17 milhões de caracteres), o E04 dirá se o modelo maior passa à frente. Os dois runs foram treinados em commits diferentes (o `report.py` avisa isso); nada do caminho de treino mudou entre eles (entraram o `generate.py`, o `evaluate.py` e a `load_model` do `charrnn/checkpoint.py`); refazer os dois treinos no commit atual (até o passo 6.600 do `T01-h128-s1` e 3.500 do `dev-alice-s1`) deu um `log.csv` idêntico.

### Testes passando

Em 12/12/2026, sobre a `main` com o `generate.py`, o `evaluate.py` e o `benchmark.py`:

```
$ python -m unittest discover -s tests
Ran 260 tests in 1.494s

OK (skipped=1)
$ python -m scripts.check_refs
OK: 17 conceitos, todos com marcador e seção
```

O teste pulado é `TestRealDatasets`, que só roda quando há textos em `data/processed/` (a pasta fica fora do git). Esta seção deve ser atualizada com a contagem final quando o projeto fechar.

## 2. Experimentos

Cada experimento muda uma variável a partir da configuração base (seção "Configuração base" do CLAUDE.md). A seção é escrita antes de rodar (decisão, hipótese, variável, configuração fixa, orçamento, seeds, máquina); o resultado traz a tabela (bpc final, caracteres vistos, passadas, caracteres/s), as curvas e as amostras.

### Configuração base e run compartilhado

A configuração base é a do CLAUDE.md e dos padrões do `train.py`: TinyStories com maiúsculas, H 512, `seq_length` 50, lote 32, Adam 0,002, clipping 5, avaliação a cada 500 passos nos primeiros 200 mil caracteres da validação, 20 min de tempo real, seed 1. Ela aparece em seis comparações (E02 com maiúsculas, E03 com o treino inteiro, E04 com H 512, E05 com 50 passos, E06 com Adam 0,002 e E07 com lote 32). Em vez de rodar seis vezes o mesmo treino, ela roda uma vez, como `E00-base-s1`, e entra em cada tabela com `report.py <ID> --extra runs/E00-base-s1`. Assim a noite tem 18 runs de 20 min em vez de 23.

```bash
python -m scripts.train --learning-rate 0.002 --run-name E00-base-s1
```

Depois do E06 o padrão do `train.py` passou a ser Adam 0,0005, a nova base. Por isso os comandos do E00 e do E01 passam `--learning-rate 0.002` explicitamente, e os dos outros experimentos passam `--learning-rate 0.0005` (como foram rodados, antes da troca do padrão).

Todos os runs de E00 a E07 rodam em sequência na mesma noite, cada um seguido de `python -m scripts.evaluate runs/<run> --fold-case`.

**Mudança de ordem depois do E01.** A ordem planejada era E00, E04, E03, E05, E06, E07 e E02. O run de 15 min do E01, que usa a configuração base, mostrou picos de instabilidade com Adam 0,002 (ver o resultado do E01). Com picos, a comparação dos outros experimentos dependeria de quando cada run tem um pico, e não da variável medida. Por isso o E06 (otimizador e taxa) roda logo depois do E00, e a configuração vencedora do E06 passa a ser a base dos experimentos seguintes (E04, E03, E05, E07 e E02). Se a vencedora for outra que não Adam 0,002, o run dela no E06 faz o papel do `E00-base-s1` nas tabelas desses experimentos. Isso não custa runs a mais. A vencedora foi Adam 0,0005 (um valor acrescentado ao E06, porque 0,001 venceu na ponta da grade); a partir daí a base é Adam 0,0005, e `E06-adam0.0005-s1` faz o papel de run base nas tabelas de E02, E03, E04, E05 e E07. Um último valor, Adam 0,00025, rodou no fim da noite para decidir a taxa do E09, e perdeu para 0,0005.

### E01 — Orçamento de tempo

Responsável: Eduardo.

- **Decisão que valida:** Orçamento: que tamanho de modelo cabe em 2 h.
- **Hipótese:** o custo por passo cresce com H² (a multiplicação `h @ W_hh` domina), então H 1024 deve ser ~4× mais lento que H 512 por caractere; lotes maiores aproveitam melhor a CPU até um ponto, e a `SingleRNN` (B = 1) fica uma ordem de grandeza abaixo; passar de V 39 para 65 custa pouco (~5%, como na medição preliminar). Com o Air quente, a velocidade cai alguns por cento nos primeiros minutos e depois se estabiliza.
- **Variável e valores:** `benchmark.py`: H 128 / 256 / 512 / 1024 × B 1 / 32 / 128, V 39 / 65; mais um run de 15 min para medir a perda de velocidade quando o Air esquenta.
- **Configuração fixa:** `seq_length` 50, clipping 5, Adam (os padrões do `train.py`); o benchmark mede forward + backward + atualização, e à parte o custo da avaliação periódica (500 passos, 200 mil caracteres), para projetar a velocidade efetiva de um treino. O run de 15 min usa a configuração base inteira no TinyStories com maiúsculas.
- **Orçamento:** benchmark com 6 s por configuração, em duas passadas (ordem direta e inversa, 3 s cada); run de 15 min.
- **Seeds:** 1.
- **Máquina:** MacBook Air M4 (10 núcleos, 16 GB), macOS 27.2, Python 3.13.7, NumPy 2.5.5, ligado na tomada.
- **Ordem:** o run de 15 min roda primeiro, com a máquina fria, e mede a queda de velocidade; o benchmark roda logo depois, com a máquina já quente, porque é a velocidade sustentada que vale para treinos de 20 min e de 2 h. Esse run também aquece a máquina antes da fila de experimentos, para nenhum run comparativo ter a vantagem de começar frio.
- **Runs:** `E01-heat-s1`; `relatorio/E01-benchmark.csv` (e `.json` com a máquina e o commit).

```bash
python -m scripts.prepare_data tinystories
python -m scripts.prepare_data tinystories --lowercase
python -m scripts.train --learning-rate 0.002 --max-minutes 15 --run-name E01-heat-s1
python -m scripts.benchmark --out relatorio/E01-benchmark.csv
```

- **Resultado:** velocidade de treino (forward + backward + Adam), em mil caracteres por segundo, com V = 65 e, entre parênteses, a velocidade efetiva, que desconta o tempo da avaliação periódica (500 passos, 200 mil caracteres). Todas as medidas são do `relatorio/E01-benchmark.csv`; a diferença entre as duas passadas ficou abaixo de 1% em quase todas as configurações (no máximo 9%, na `SingleRNN` com H 512).

| H | B = 1 (`SingleRNN`) | B = 32 | B = 128 | avaliação de 200 mil caracteres |
|---|---|---|---|---|
| 128 | 28,6 (22,7) | 405 (363) | 437 (424) | 0,23 s |
| 256 | 13,8 (11,5) | 213 (195) | 214 (209) | 0,36 s |
| 512 | 4,7 (4,1) | 84,8 (78,2) | 90,2 (88,2) | 0,79 s |
| 1024 | 1,19 (1,06) | 28,0 (25,6) | 34,2 (33,2) | 2,69 s |

Com V = 39 a velocidade sobe 9% em H 128, 4,5% em H 512 e 2,5% em H 1024 (B = 32): a camada de saída pesa menos quanto maior é H.

Caracteres vistos por orçamento, com a velocidade efetiva de B = 32 e os 17,2 milhões de caracteres de treino do TinyStories:

| H | em 20 min | passadas | em 2 h | passadas |
|---|---|---|---|---|
| 128 | 436 milhões | 25 | 2,6 bilhões | 152 |
| 256 | 234 milhões | 14 | 1,4 bilhão | 82 |
| 512 | 94 milhões | 5,5 | 563 milhões | 33 |
| 1024 | 31 milhões | 1,8 | 184 milhões | 11 |

O run de 15 min (`E01-heat-s1`, configuração base) treinou a 84,6 mil caracteres/s em média. A coluna `chars_per_s` do `log.csv` foi de 84,1 mil na primeira avaliação a 84,7 mil na última, sem queda: com um processo de treino só, o Air M4 não perdeu velocidade em 15 min. O benchmark, rodado logo depois com a máquina quente, deu 84,8 mil para a mesma configuração. Os 70,3 milhões de caracteres vistos em 900 s dão 78,1 mil por segundo de tempo real, igual à velocidade efetiva projetada pelo benchmark.

O mesmo run mostrou um problema que não era objeto do E01: com Adam 0,002, a perda tem picos. A validação (trecho de 200 mil caracteres) chegou a 1,108 nats (1,60 bpc) no passo 14.000 e depois subiu para 2,14 nats no passo 21.500, junto com a perda de treino (2,20). O run se recuperou devagar e teve outros saltos menores (passos 30.500 e 39.500), terminando em 1,143 nats, pior que o mínimo. Não é overfitting, porque treino e validação sobem juntos: é instabilidade do otimizador. Isso entra no E06 (ver lá).

- **Conclusão:**
  - Cabe H 512 com folga no orçamento: em 2 h são ~33 passadas pelo TinyStories.
  - H 1024 custa 3× o tempo por caractere de H 512 (com B = 32) e veria só ~1,8 passada em 20 min, o que já antecipa a desvantagem dele no E04 com orçamento curto.
  - B = 128 é 6% mais rápido que B = 32 em H 512 e 22% em H 1024; abaixo disso, quase não muda. A CPU já está ocupada com B = 32.
  - A `SingleRNN` é 18× mais lenta que B = 32 em H 512: serve para estudar o código, não para treinar no TinyStories.
  - A máquina não esquenta a ponto de perder velocidade, então a ordem dos runs na fila não favorece nenhum deles. Mesmo assim, a seed 2 da base roda no fim, como checagem.
  - O tempo da avaliação periódica é 8–9% do tempo em H 512 e H 1024 (B = 32), um custo aceitável para ter a curva de validação a cada 500 passos.

### E02 — Maiúsculas × minúsculas

Responsável: Eduardo.

- **Decisão que valida:** Maiúsculas × minúsculas.
- **Hipótese:** o modelo em minúsculas gasta toda a capacidade no conteúdo e não precisa prever a caixa, então deve ter bpc com caixa ignorada um pouco menor que o modelo com maiúsculas no mesmo tempo. A diferença deve ser pequena: no TinyStories a maiúscula quase sempre vem no início da frase e em nomes próprios, fácil de prever depois de `. `. As amostras com maiúsculas devem ficar mais legíveis.
- **Variável e valores:** `--lowercase` sim / não, comparados pelo bpc com `--fold-case` e pelas amostras.
- **Configuração fixa:** a [configuração base](#configuração-base-e-run-compartilhado): TinyStories com maiúsculas (V = 65, 17,2 milhões de caracteres de treino), H 512, `seq_length` 50, lote 32, Adam 0,0005 (a vencedora do E06; ver a mudança de ordem acima), clipping 5, avaliação a cada 500 passos em 200 mil caracteres, seed 1; só o arquivo de dados muda (`tinystories.txt` × `tinystories-lower.txt`, mesmo texto e mesma validação, os dois com 19.113.558 caracteres).
- **Orçamento:** 20 min de tempo real por run.
- **Seeds:** 1 e 2 nas duas variantes. A diferença entre as seeds da variante com maiúsculas (`E06-adam0.0005-s1` × `E02-caps-s2`, a configuração base com duas seeds) é a régua de empate de **todos** os experimentos.
- **Máquina:** a mesma do E01 (MacBook Air M4, na tomada), todos os runs em sequência numa única noite, sem outro processo pesado.
- **Runs:** `E06-adam0.0005-s1` (maiúsculas, seed 1), `E02-caps-s2`, `E02-lower-s1`, `E02-lower-s2`. Comparação pelo `full_val_bpc_folded` do `evaluate.py --fold-case` (no modelo em minúsculas ele é igual ao `full_val_bpc`). `E02-caps-s2` roda por último na noite, e a velocidade dele, comparada com a do `E06-adam0.0005-s1`, mostra se a máquina mudou de velocidade ao longo da fila.

```bash
python -m scripts.train --learning-rate 0.0005 --seed 2 --run-name E02-caps-s2
python -m scripts.train --learning-rate 0.0005 --data data/processed/tinystories-lower.txt --seed 1 --run-name E02-lower-s1
python -m scripts.train --learning-rate 0.0005 --data data/processed/tinystories-lower.txt --seed 2 --run-name E02-lower-s2
python -m scripts.evaluate runs/E06-adam0.0005-s1 runs/E02-* --fold-case
python -m scripts.report E02 --extra runs/E06-adam0.0005-s1
```

- **Resultado:** tabela completa e curvas em [relatorio/E02.md](relatorio/E02.md). Os runs do E02 vieram de um commit posterior ao do `E06-adam0.0005-s1`, mas entre os dois só mudou o `RELATORIO.md`.

| run | caixa | seed | V | bpc (validação inteira) | bpc com caixa ignorada | caracteres vistos | caracteres/s |
|---|---|---|---|---|---|---|---|
| `E06-adam0.0005-s1` | maiúsculas | 1 | 65 | 1,384 | 1,371 | 91,1 M | 82,1 k |
| `E02-caps-s2` | maiúsculas | 2 | 65 | 1,383 | 1,370 | 87,6 M | 79,0 k |
| `E02-lower-s1` | minúsculas | 1 | 39 | 1,392 | 1,392 | 92,9 M | 83,5 k |
| `E02-lower-s2` | minúsculas | 2 | 39 | 1,386 | 1,386 | 92,5 M | 83,2 k |

![E02: bpc de validação × caracteres vistos](relatorio/E02-val-chars.svg)

Observações:
- **Régua de empate.** Entre as duas seeds da mesma configuração, o bpc da validação inteira mudou 0,001 (maiúsculas: 1,3843 × 1,3832) e 0,006 (minúsculas: 1,3919 × 1,3863). Com só dois pares é uma régua grosseira, mas é a que existe: daqui em diante, uma diferença de até ~0,006 bpc na validação inteira conta como empate.
- **A hipótese errou o sentido.** Pela métrica comum (caixa ignorada, o mesmo alvo para os dois), o modelo com maiúsculas é melhor: 1,370 em média contra 1,389, uma diferença de 0,019 bpc, três vezes a régua. Ele ganha até sem ignorar a caixa (1,384 contra 1,389), ou seja, mesmo tendo que prever também a caixa. E ganha vendo menos caracteres (o V = 39 é ~4% mais rápido, como medido no E01).
- **Prever a caixa custa pouco:** no modelo com maiúsculas, ignorar a caixa baixa o bpc em só 0,014 bit por caractere. A maiúscula quase sempre é previsível (início de frase, nomes).
- Uma explicação possível, que este experimento não testa: a maiúscula funciona como uma marca de contexto (início de frase, nome próprio) que ajuda a prever as letras seguintes, e em minúsculas essa informação some do texto de entrada.
- As amostras com maiúsculas ficam mais fáceis de ler, com frases e nomes marcados ("Lily ran to the tepchap to them in. Tim felt a surprise."); em minúsculas, as frases se emendam ("they felt enjoyed daray. it was hum and sang with her").

- **Conclusão:** manter as maiúsculas (a base). Elas ganham na métrica comum por uma margem maior que a diferença entre seeds, e as amostras ficam mais legíveis.

### E03 — Tamanho do texto de treino

Responsável: Eduardo.

- **Decisão que valida:** Tamanho do texto de treino.
- **Hipótese:** em 20 min a H 512 vê ~100 milhões de caracteres. Com 1M ou 3M de treino isso são dezenas de passadas: a validação piora depois de um mínimo (overfitting, C15) e o melhor bpc fica pior. Com 10M e com tudo (17,2M) o modelo vê cada caractere poucas vezes e não chega a decorar; a diferença entre os dois deve ser pequena em 20 min, mas a favor do texto inteiro.
- **Variável e valores:** `--train-chars` 1M / 3M / 10M / tudo.
- **Configuração fixa:** a [configuração base](#configuração-base-e-run-compartilhado): TinyStories com maiúsculas (V = 65, 17,2 milhões de caracteres de treino), H 512, `seq_length` 50, lote 32, Adam 0,0005 (a vencedora do E06; ver a mudança de ordem acima), clipping 5, avaliação a cada 500 passos em 200 mil caracteres, seed 1; só `--train-chars` muda. A validação é a mesma em todos (a cauda fixa de 10%, separada antes do corte).
- **Orçamento:** 20 min de tempo real por run.
- **Seeds:** 1.
- **Máquina:** a mesma do E01 (MacBook Air M4, na tomada), todos os runs em sequência numa única noite, sem outro processo pesado.
- **Runs:** `E03-t1m-s1`, `E03-t3m-s1`, `E03-t10m-s1` e `E06-adam0.0005-s1` (treino inteiro).

```bash
python -m scripts.train --learning-rate 0.0005 --train-chars 1000000 --run-name E03-t1m-s1
python -m scripts.train --learning-rate 0.0005 --train-chars 3000000 --run-name E03-t3m-s1
python -m scripts.train --learning-rate 0.0005 --train-chars 10000000 --run-name E03-t10m-s1
python -m scripts.report E03 --extra runs/E06-adam0.0005-s1
```

- **Resultado:** tabela completa e curvas em [relatorio/E03.md](relatorio/E03.md). As perdas de treino e de validação no fim são as da última linha do `log.csv`, em nats (o treino é a média dos últimos 500 passos; a validação, o trecho de 200 mil caracteres).

| treino | passadas | melhor bpc (trecho) | passo do melhor | treino × validação no fim (nats) | bpc (validação inteira) |
|---|---|---|---|---|---|
| 1 M | 89 | 1,808 | 14.500 de 55.673 | 0,821 × 1,295 | 1,763 |
| 3 M | 30 | 1,527 | 48.500 de 55.500 | 0,898 × 1,069 | 1,500 |
| 10 M | 8,8 | 1,403 | 54.000 de 54.937 | 0,926 × 0,987 | 1,395 |
| tudo (17,2 M) | 5,3 | 1,367 | 56.000 de 56.943 | 0,922 × 0,948 | **1,384** |

![E03: bpc de validação × caracteres vistos](relatorio/E03-val-chars.svg)

Observações:
- **Overfitting com 1M, como previsto (C15).** A validação chega ao mínimo no passo 14.500 (~23 passadas) e depois sobe, enquanto a perda de treino continua caindo: no fim, 0,82 nats no treino e 1,30 na validação. O `best.npz` guarda o modelo do mínimo, mas mesmo ele fica 0,38 bpc atrás do treino inteiro. As amostras parecem boas ("Lily got on a slide, and thought it barked a big naugh to play basked"), porque o modelo aprendeu bem o pouco texto que viu; a validação mostra que ele não generaliza tão bem.
- **Com 3M, o começo do overfitting:** o mínimo vem perto do fim, mas a diferença entre treino e validação já é de 0,17 nats.
- **10M já perde para o texto inteiro.** A hipótese esperava diferença pequena, e ela é pequena na validação inteira (0,011 bpc), mas fica acima da régua do E02 (~0,006). Também não vem só da velocidade: o run de 10M rodou a 79 mil caracteres/s (contra 82 mil do base) e viu 3% menos caracteres, mas no mesmo intervalo de caracteres vistos (75–80 M) o trecho de validação dá 1,426 bpc contra 1,397 do texto inteiro. Com 8,8 passadas a diferença entre treino e validação (0,06 nats) já é o dobro da do texto inteiro (0,026).
- Os quatro runs veem praticamente os mesmos caracteres (88–91 milhões): o que muda é quantas vezes cada caractere é repetido.

- **Conclusão:** usar o texto de treino inteiro (a base). A ordem é monotônica, e no E09 o problema fica maior: em 2 h a H 512 dá ~33 passadas pelos 17,2 milhões de caracteres, mais que as 30 em que o run de 3M já mostra overfitting. Mais texto (por exemplo, o arquivo de treino do TinyStories, de ~1,9 GB, em vez do de validação) provavelmente melhoraria o modelo final, mas fica fora do escopo e do orçamento.

### E04 — Tamanho da rede

Responsável: Eduardo.

- **Decisão que valida:** Tamanho da rede.
- **Hipótese:** no mesmo tempo, a rede maior aprende mais por caractere, mas processa menos caracteres (o custo cresce com H²). Espero o melhor bpc em H 512: H 128 e H 256 param por falta de capacidade, e H 1024 vê ~4× menos caracteres e não converge em 20 min. Por caracteres vistos, a ordem deve ser monotônica (maior = melhor).
- **Variável e valores:** `--hidden-size` 128 / 256 / 512 / 1024.
- **Configuração fixa:** a [configuração base](#configuração-base-e-run-compartilhado): TinyStories com maiúsculas (V = 65, 17,2 milhões de caracteres de treino), H 512, `seq_length` 50, lote 32, Adam 0,0005 (a vencedora do E06; ver a mudança de ordem acima), clipping 5, avaliação a cada 500 passos em 200 mil caracteres, seed 1; só `--hidden-size` muda.
- **Orçamento:** 20 min de tempo real por run.
- **Seeds:** 1.
- **Máquina:** a mesma do E01 (MacBook Air M4, na tomada), todos os runs em sequência numa única noite, sem outro processo pesado.
- **Runs:** `E04-h128-s1`, `E04-h256-s1`, `E06-adam0.0005-s1` (H 512) e `E04-h1024-s1`.

```bash
python -m scripts.train --learning-rate 0.0005 --hidden-size 128 --run-name E04-h128-s1
python -m scripts.train --learning-rate 0.0005 --hidden-size 256 --run-name E04-h256-s1
python -m scripts.train --learning-rate 0.0005 --hidden-size 1024 --run-name E04-h1024-s1
python -m scripts.report E04 --extra runs/E06-adam0.0005-s1
```

- **Resultado:** tabela completa e curvas em [relatorio/E04.md](relatorio/E04.md). As quatro últimas colunas são o trecho de validação (em nats, a última avaliação antes da marca) quando cada run tinha visto o mesmo número de caracteres, para separar "aprende melhor" de "processa mais rápido".

| H | parâmetros | caracteres vistos | passadas | bpc (validação inteira) | trecho com 10 M | com 20 M | com 28 M | com 90 M |
|---|---|---|---|---|---|---|---|---|
| 128 | 33 k | 440 M | 25,6 | 1,593 | 1,480 | 1,329 | 1,296 | 1,163 |
| 256 | 99 k | 227 M | 13,2 | 1,421 | 1,345 | 1,182 | 1,154 | 1,022 |
| 512 | 329 k | 91,1 M | 5,3 | **1,384** | 1,233 | 1,091 | 1,062 | 0,947 |
| 1024 | 1,18 M | 28,8 M | 1,7 | 1,502 | 1,193 | 1,071 | 1,032 | — |

![E04: bpc de validação × caracteres vistos](relatorio/E04-val-chars.svg)

![E04: bpc de validação × tempo](relatorio/E04-val-time.svg)

Observações:
- **A hipótese acertou nos dois sentidos.** No mesmo tempo, H 512 é a melhor (1,384 bpc), à frente de H 256 (1,421), H 1024 (1,502) e H 128 (1,593). No mesmo número de caracteres, a ordem é monotônica: a rede maior sempre aprende mais com o mesmo texto (com 28 milhões de caracteres, 1,032 nats na H 1024 contra 1,062 na H 512).
- **H 1024 perde por velocidade, não por capacidade.** Ela treinou a 26 mil caracteres/s (a projeção do E01 era 25,6 mil) e viu só 28,8 milhões de caracteres, 1,7 passada; a curva ainda descia rápido quando o tempo acabou.
- **H 128 e H 256 têm velocidade de sobra e capacidade de menos.** H 128 viu 440 milhões de caracteres (25 passadas) e a curva estava quase plana: a diferença entre treino e validação no fim é pequena (1,08 × 1,10 nats), ou seja, ela não decora, só não tem como aprender mais. As amostras mostram isso: palavras quase certas sem frase ("One day, Sushing crayod and hoped on the ball. It was realy.").
- **A grade 2×2 não roda.** O CLAUDE.md previa uma grade H × treino só se E03 e E04 apontassem para os extremos maiores. O E03 aponta (texto inteiro), mas o E04 não (H 512, e não 1024).
- **Fica uma dúvida para o E09.** Em 2 h, a H 1024 veria ~180 milhões de caracteres (11 passadas) e a H 512, ~560 milhões (33 passadas). Pela tabela, quando a H 512 triplica os caracteres vistos (de 28 para 90 milhões), ganha 0,115 nats, quase quatro vezes a vantagem da H 1024 no mesmo número de caracteres (0,030). Isso pesa a favor da H 512, mas não decide: em 2 h, a H 512 entra na faixa de passadas em que o E03 mostrou overfitting, e a H 1024 não. Responder exigiria dois treinos de 2 h, fora do orçamento.

- **Conclusão:** manter H 512 (a base), que vence com 20 min e é a aposta mais segura para 2 h. A dúvida sobre 2 h foi testada depois, com um run de H 1024 de 120 min (`E09-h1024-s1`, ver a seção 3): a H 1024 perdeu também, por 0,069 bpc.

### E05 — Passos de BPTT

Responsável: Eduardo.

- **Decisão que valida:** Passos de BPTT.
- **Hipótese:** com o estado levado entre lotes (C09), o modelo enxerga contexto além de `seq_length` no forward; o que muda é até onde o gradiente volta. Histórias infantis têm dependências curtas (palavras, frases), então espero empate ou pequena vantagem de 50 e 100 sobre 25. Passos de 100 dão metade das atualizações por caractere, o que pode atrasar o treino em 20 min.
- **Variável e valores:** `--seq-length` 25 / 50 / 100.
- **Configuração fixa:** a [configuração base](#configuração-base-e-run-compartilhado): TinyStories com maiúsculas (V = 65, 17,2 milhões de caracteres de treino), H 512, `seq_length` 50, lote 32, Adam 0,0005 (a vencedora do E06; ver a mudança de ordem acima), clipping 5, avaliação a cada 500 passos em 200 mil caracteres, seed 1; só `--seq-length` muda (a avaliação não depende dele: usa sempre pedaços de 100 caracteres em 32 fluxos).
- **Orçamento:** 20 min de tempo real por run.
- **Seeds:** 1.
- **Máquina:** a mesma do E01 (MacBook Air M4, na tomada), todos os runs em sequência numa única noite, sem outro processo pesado.
- **Runs:** `E05-seq25-s1`, `E06-adam0.0005-s1` (50) e `E05-seq100-s1`.

```bash
python -m scripts.train --learning-rate 0.0005 --seq-length 25 --run-name E05-seq25-s1
python -m scripts.train --learning-rate 0.0005 --seq-length 100 --run-name E05-seq100-s1
python -m scripts.report E05 --extra runs/E06-adam0.0005-s1
```

- **Resultado:** tabela completa e curvas em [relatorio/E05.md](relatorio/E05.md). A coluna "trecho com 75–80 M" é a média das avaliações do trecho de validação feitas enquanto cada run estava entre 75 e 80 milhões de caracteres vistos, em bpc.

| `seq_length` | passos | caracteres vistos | caracteres/s | melhor bpc (trecho) | trecho com 75–80 M | bpc (validação inteira) |
|---|---|---|---|---|---|---|
| 25 | 99.580 | 79,7 M | 77,0 k | 1,377 | 1,402 | 1,400 |
| 50 | 56.943 | 91,1 M | 82,1 k | 1,367 | 1,397 | **1,384** |
| 100 | 29.437 | 94,2 M | 81,7 k | 1,376 | 1,409 | 1,394 |

![E05: bpc de validação × caracteres vistos](relatorio/E05-val-chars.svg)

Observações:
- **No tempo, 50 vence por pouco:** 0,016 bpc sobre 25 e 0,010 sobre 100, as duas acima da régua do E02 (~0,006), mas não muito.
- **Por caractere, 25 e 50 empatam.** Com os mesmos 75–80 milhões de caracteres vistos, 25 passos dão 1,402 bpc e 50 dão 1,397, menos que a diferença entre as seeds da base no mesmo intervalo (1,397 × 1,401). A desvantagem de 25 no fim vem da velocidade: o run processou 6% menos caracteres por segundo que o base e viu 11 milhões de caracteres a menos. Uma parte disso é custo fixo por passo (Python e atualização dos pesos, divididos por metade dos caracteres); outra parte é a deriva de velocidade da noite, porque os runs com 50 passos que rodaram na mesma faixa de horário (E03) ficaram em 79–80 mil caracteres/s, e não nos 82 mil do base (ver as limitações).
- **100 passos aprende um pouco menos por caractere** (1,409 no mesmo intervalo), o efeito esperado de fazer metade das atualizações. Ver mais longe com o gradiente não compensou no TinyStories, cujas dependências são curtas. O estado levado entre lotes (C09) já dá ao forward o contexto de antes da janela.
- Nas amostras dos três runs a estrutura das histórias aparece da mesma forma ("Once upon a time, there was a little boy named Twmey." no de 25 passos).

- **Conclusão:** manter 50 passos (a base). Contra 25, a vantagem é de velocidade, não de aprendizado; contra 100, os dois efeitos são pequenos.

### E06 — Otimizador e taxa

Responsável: Eduardo.

- **Decisão que valida:** Otimizador e taxa de aprendizado.
- **Hipótese:** Adam converge mais rápido e chega mais baixo que Adagrad em 20 min, porque a taxa efetiva do Adagrad só diminui com o tempo. No Adam, 0,005 deve ser instável ou pior no fim e 0,001 lento; 0,002 deve ficar no meio. No Adagrad, 0,1 (o valor do `min-char-rnn`) ou 0,2 deve ser o melhor.
- **Variável e valores:** `--optimizer` e `--learning-rate`: Adagrad 0,05 / 0,1 / 0,2; Adam 0,001 / 0,002 / 0,005. Depois dos primeiros resultados, acrescentados Adam 0,0005 e 0,00025, porque o melhor valor ficou na ponta da grade.
- **Configuração fixa:** a [configuração base](#configuração-base-e-run-compartilhado): TinyStories com maiúsculas (V = 65, 17,2 milhões de caracteres de treino), H 512, `seq_length` 50, lote 32, Adam 0,002, clipping 5, avaliação a cada 500 passos em 200 mil caracteres, seed 1; só `--optimizer` e `--learning-rate` mudam.
- **Orçamento:** 20 min de tempo real por run.
- **Seeds:** 1.
- **Máquina:** a mesma do E01 (MacBook Air M4, na tomada), todos os runs em sequência numa única noite, sem outro processo pesado.
- **Runs:** `E06-adagrad0.05-s1`, `E06-adagrad0.1-s1`, `E06-adagrad0.2-s1`, `E06-adam0.001-s1`, `E00-base-s1` (Adam 0,002) e `E06-adam0.005-s1`; depois `E06-adam0.0005-s1` e, no fim da noite, `E06-adam0.00025-s1`.

```bash
for lr in 0.05 0.1 0.2; do python -m scripts.train --optimizer adagrad --learning-rate $lr --run-name E06-adagrad$lr-s1; done
for lr in 0.001 0.005 0.0005 0.00025; do python -m scripts.train --optimizer adam --learning-rate $lr --run-name E06-adam$lr-s1; done
python -m scripts.report E06 --extra runs/E00-base-s1
```

- **Resultado:** tabela completa e curvas em [relatorio/E06.md](relatorio/E06.md) (gerada com `--extra runs/E00-base-s1`). Os runs do E06 vieram de um commit posterior ao do `E00-base-s1`, mas entre os dois só mudaram o `RELATORIO.md`, o `README.md` e o `CONCEITOS.md`, não o código.

| otimizador | taxa | melhor bpc (trecho) | bpc na validação inteira | caracteres vistos | caracteres/s |
|---|---|---|---|---|---|
| Adagrad | 0,05 | 2,021 | 2,008 | 94,8 M | 85,7 k |
| Adagrad | 0,1 | 2,507 | 2,533 | 94,7 M | 85,6 k |
| Adagrad | 0,2 | 2,507 | 4,377 | 95,3 M | 86,1 k |
| Adam | 0,0005 | 1,367 | **1,384** | 91,1 M | 82,1 k |
| Adam | 0,001 | 1,408 | 1,431 | 91,4 M | 82,4 k |
| Adam | 0,002 (base) | 1,595 | 1,603 | 92,8 M | 83,8 k |
| Adam | 0,005 | 1,980 | 2,016 | 92,6 M | 83,5 k |
| Adam | 0,00025 | 1,406 | 1,418 | 87,4 M | 78,9 k |

![E06: bpc de validação × caracteres vistos](relatorio/E06-val-chars.svg)

Observações:
- **A hipótese errou a taxa do Adam.** 0,002 não ficou no meio: cada redução da taxa melhorou o resultado, de 2,02 bpc (0,005) até 1,38 bpc (0,0005); só 0,00025 voltou a piorar (1,42), por lentidão. Com 0,005 o melhor ponto foi no passo 3.500 e depois a perda explodiu (o trecho de validação chegou a 19 nats); com 0,002 houve os picos já vistos no E01 (até 2,37 nats); com 0,001 sobraram oscilações pequenas; com 0,0005 a curva desce sem saltos até o fim.
- **Adagrad perde para todos os Adam com taxa ≤ 0,002**, e também aqui a menor taxa foi a melhor (0,05). Com 0,1 (o valor do `min-char-rnn`) e 0,2, os primeiros 500 passos têm perda de treino média de 4,9 e 15,2 nats, acima até do chute uniforme (ln 65 = 4,17): o primeiro passo de cada peso tem tamanho igual à taxa (C14), grande demais para esta rede. Depois a perda desce devagar e termina em ~1,77 nats, porque a soma dos quadrados guardada pelo Adagrad, inflada por esse começo, deixa os passos pequenos para sempre.
- **Adagrad 0,2 tem um modelo que falha em textos longos.** No trecho de validação ele dá 2,51 bpc, mas na validação inteira dá 4,38. O trecho é avaliado em 32 fluxos de ~6.250 caracteres; a validação inteira, em 32 fluxos de ~59.700, e o estado oculto vai sendo levado adiante. Medindo caractere a caractere, 3% dos alvos custam mais de 10 nats (o máximo foi 76 nats, uma probabilidade de ~e⁻⁷⁶): o modelo fica confiante demais e erra, de um jeito que só aparece depois de muitos passos sem zerar o estado. Nos outros runs, o bpc da validação inteira fica a menos de 0,04 do bpc do trecho.
- A velocidade é a mesma para todos (82–86 mil caracteres/s; Adagrad é ~4% mais rápido por fazer menos contas por peso), então as diferenças vêm do que cada passo aprende, não de quantos passos cabem.
- As amostras do Adam 0,0005 já formam frases com nomes, diálogo e pontuação ("One day, Timmy was feeling guilty with list. Tim and Sam had a girl who was still poimment."), enquanto as do Adagrad 0,05 ainda misturam pedaços de palavras ("oorilver pighted his and Jadby").

- **Conclusão:** Adam vence Adagrad, e a taxa da base (0,002) era alta demais para esta rede: Adam 0,0005 dá 1,38 bpc contra 1,60, uma diferença muito maior que a variação entre seeds (ver o E02). A base dos experimentos seguintes passou a ser Adam 0,0005. Adam 0,00025, rodado no fim da noite, ficou atrás (1,418 bpc) e não só por ter visto menos caracteres: com os mesmos 75–80 milhões de caracteres vistos, o trecho de validação dá 1,431 bpc contra 1,397 do 0,0005. A curva desce sem saltos, só mais devagar. A taxa do E09 é 0,0005.

### E07 — Lote

Responsável: Eduardo.

- **Decisão que valida:** Tamanho do lote.
- **Hipótese:** lote 128 processa mais caracteres por segundo (matrizes maiores aproveitam melhor a CPU), mas faz 4× menos atualizações por caractere com a mesma taxa. Em 20 min espero empate ou leve vantagem do lote 32 no bpc, e vantagem do 128 em caracteres vistos.
- **Variável e valores:** `--batch-size` 32 / 128.
- **Configuração fixa:** a [configuração base](#configuração-base-e-run-compartilhado): TinyStories com maiúsculas (V = 65, 17,2 milhões de caracteres de treino), H 512, `seq_length` 50, lote 32, Adam 0,0005 (a vencedora do E06; ver a mudança de ordem acima), clipping 5, avaliação a cada 500 passos em 200 mil caracteres, seed 1; só `--batch-size` muda (taxa de aprendizado igual, sem reescalar).
- **Orçamento:** 20 min de tempo real por run.
- **Seeds:** 1.
- **Máquina:** a mesma do E01 (MacBook Air M4, na tomada), todos os runs em sequência numa única noite, sem outro processo pesado.
- **Runs:** `E06-adam0.0005-s1` (32) e `E07-b128-s1`.

```bash
python -m scripts.train --learning-rate 0.0005 --batch-size 128 --run-name E07-b128-s1
python -m scripts.report E07 --extra runs/E06-adam0.0005-s1
```

- **Resultado:** tabela completa e curvas em [relatorio/E07.md](relatorio/E07.md).

| lote | passos | caracteres vistos | caracteres/s | melhor bpc (trecho) | trecho com 75–80 M | bpc (validação inteira) |
|---|---|---|---|---|---|---|
| 32 | 56.943 | 91,1 M | 82,1 k | 1,367 | 1,397 | **1,384** |
| 128 | 15.593 | 99,8 M | 85,0 k | 1,413 | 1,466 | 1,423 |

![E07: bpc de validação × caracteres vistos](relatorio/E07-val-chars.svg)

Observações:
- **Lote 128 processa só 4% mais caracteres por segundo** (o E01 previa 6%), mas faz 3,7× menos atualizações. Com a mesma taxa, cada atualização usa a média de mais exemplos, então o gradiente tem menos ruído, mas o passo não fica maior. O resultado é aprender menos por caractere (1,466 contra 1,397 bpc no mesmo intervalo) e terminar 0,039 bpc atrás, seis vezes a régua do E02.
- A hipótese esperava empate ou leve vantagem do 32; a vantagem foi clara. Com o lote 128, a taxa de aprendizado precisaria subir junto para comparar de igual para igual. Isso seria outro experimento, e o E06 já mostrou que taxas maiores deixam o Adam instável nesta rede.
- As amostras do lote 128 estão um degrau atrás ("the little mill rellect homes again. She runs to see what was stun.").

- **Conclusão:** manter o lote 32 (a base).

### E08 — Temperatura na geração

Responsável: Eduardo.

- **Decisão que valida:** Temperatura na geração.
- **Hipótese:** a temperatura divide os logits antes do softmax (C16). Com 0,5 a distribuição fica concentrada: o texto deve sair com quase nenhum erro de grafia, mas repetitivo, preso às frases mais comuns do TinyStories ("Once upon a time", "They were happy"). Com 1,0 a amostra segue o modelo como ele foi treinado, com algumas palavras inventadas. Com 1,5 as letras raras ganham peso e as palavras se desfazem. O melhor equilíbrio entre correção e variedade deve ficar entre 0,8 e 1,0.
- **Variável e valores:** `generate --temperature` 0,5 / 0,8 / 1,0 / 1,5 no modelo do E09, com amostras lado a lado.
- **Configuração fixa:** o `best.npz` do `E09-final-s1`; 400 caracteres por amostra; duas condições, sem `--prime` (começa depois de um `\n`) e com `--prime "Once upon a time"`.
- **Orçamento:** só geração (segundos); nenhum treino.
- **Seeds:** a seed 1 do `generate.py` nas quatro temperaturas, para a diferença entre as amostras vir só da temperatura (o mesmo sorteio uniforme passa por distribuições diferentes).
- **Máquina:** a mesma dos outros experimentos.
- **Runs:** `E09-final-s1` (nenhum run novo).

```bash
python -m scripts.generate runs/E09-final-s1 --temperature 0.5 0.8 1.0 1.5 --length 400 --seed 1
python -m scripts.generate runs/E09-final-s1 --temperature 0.5 0.8 1.0 1.5 --length 400 --seed 1 --prime "Once upon a time"
```

- **Resultado:** as amostras completas, com e sem `--prime`, estão em [relatorio/E08-sem-prime.txt](relatorio/E08-sem-prime.txt) e [relatorio/E08-prime.txt](relatorio/E08-prime.txt). Para ter um número além da leitura, gerei mais cinco amostras de 4.000 caracteres por temperatura (seeds 1 a 5, sem `--prime`), separei as palavras (sequências de letras, em minúsculas) e contei quantas existem no texto de treino e quantas são distintas:

| temperatura | palavras | existem no treino | distintas |
|---|---|---|---|
| 0,5 | 4.213 | 99,4% | 13,1% |
| 0,8 | 4.113 | 97,6% | 20,4% |
| 1,0 | 3.959 | 93,1% | 26,9% |
| 1,5 | 3.613 | 72,7% | 47,2% |

Começo das amostras com `--prime "Once upon a time"`, mesma seed nas quatro:

| temperatura | amostra |
|---|---|
| 0,5 | Once upon a time, there was a good friend. You are very noisy. You have to be careful. The bird was very happy. He was so happy and said, "I have a tree. It is not nice." The moral of the story is that we have to clean up the butterfly. |
| 0,8 | Once upon a time, there was a good friend. I will not find it." Anna thanked Benny found a big spider of other laugh. The favorite cake to help her. They said goodbye, but he was ready to help him. |
| 1,0 | Once upon a time, there was a gold chalous. How does not want to resist the day." But Lily and her friend, Jack and his mom was expensive. One day, they went inside and the dolls were dull. |
| 1,5 | Once upon a time, it look play" Tom said. He walking in the snow too, afthroo move orselves outside when he had an ided. He zipalos indingh big big work. |

Observações:
- **A hipótese se confirmou.** Com 0,5, quase toda palavra existe (99,4%), mas o texto gira em torno das mesmas frases: só 13% das palavras são distintas, e "was so happy", "The moral of the story is" e "You have to be careful" voltam várias vezes. Com 1,5, um quarto das palavras é inventado ("afthroo", "zipalos") e a pontuação se desfaz.
- **Entre 0,8 e 1,0 está o equilíbrio.** Com 0,8, 97,6% das palavras existem e a variedade é 1,5 vez a de 0,5; as frases têm sujeito e verbo, mas ainda não fazem sentido juntas. Com 1,0, a variedade sobe mais e aparecem ~7% de palavras inventadas ("favmiver"), o preço de amostrar a distribuição do modelo sem ajuste.
- A mesma seed faz as quatro amostras começarem parecidas ("there was a good friend" em 0,5 e 0,8) e se separarem depois do primeiro sorteio em que a temperatura muda a escolha.
- Em nenhuma temperatura a história tem enredo: o modelo vê no máximo o que o estado oculto guarda, e as frases só se ligam por nomes e palavras repetidas. É o limite de uma RNN simples por caractere com 329 mil parâmetros.

- **Conclusão:** a temperatura padrão do `generate.py` continua 1,0, a distribuição que o modelo aprendeu, que é a mais útil para estudar o modelo. Para ler, 0,8 dá o melhor texto: quase sem palavras inventadas e ainda variado.

## 3. Modelo final (E09)

Responsável: Eduardo.

- **Configuração:** a base, que venceu ou empatou em todos os experimentos: TinyStories com maiúsculas (E02), texto de treino inteiro, 17,2 milhões de caracteres (E03), H 512 (E04), 50 passos de BPTT (E05), Adam 0,0005 (E06), lote 32 (E07), clipping 5, seed 1. Só o tempo muda: 120 min em vez de 20.

```bash
python -m scripts.train --learning-rate 0.0005 --max-minutes 120 --run-name E09-final-s1
python -m scripts.evaluate runs/E09-final-s1 --fold-case
python -m scripts.report E09 --extra runs/E06-adam0.0005-s1
```

| run | tempo | melhor bpc (trecho) | bpc (validação inteira) | bpc com caixa ignorada | caracteres vistos | passadas | caracteres/s |
|---|---|---|---|---|---|---|---|
| `E06-adam0.0005-s1` (a mesma configuração) | 20 min | 1,367 | 1,384 | 1,371 | 91,1 M | 5,3 | 82,1 k |
| `E09-final-s1` | 120 min | 1,290 | **1,310** | 1,297 | 535 M | 31,1 | 80,3 k |

- **Curvas:** tabela e curvas em [relatorio/E09.md](relatorio/E09.md) (com o run de 20 min ao lado).

![E09: bpc de validação × caracteres vistos](relatorio/E09-val-chars.svg)

- **bpc na validação inteira:** **1,310** bits por caractere (perda 0,908 nats, perplexidade 2,48), medido pelo `evaluate.py` nos 1,9 milhão de caracteres da validação com o `best.npz`. Ignorando a caixa, 1,297. Para comparar: o chute uniforme custa log₂ 65 = 6,02 bpc, e o run de 20 min, 1,384. As seis vezes mais tempo baixaram o bpc em 0,075.
- **Como a curva andou:** o melhor trecho de validação veio no passo 219.000 (79 min, 20 passadas). Depois disso a mediana das avaliações ainda caiu um pouco: 0,933 nats entre os passos 100 mil e 200 mil, 0,917 depois. Mas as avaliações passaram a oscilar: em 47 avaliações depois do passo 100 mil a perda ficou mais de 0,05 nats acima do melhor valor até ali, com saltos de até 1,145 nats (passo 166.000). Na maioria desses saltos a perda de treino continua no lugar (0,88 no passo 166.000), então não é a instabilidade do Adam 0,002, em que treino e validação explodiam juntos. Também não é overfitting crescente: a diferença entre treino e validação fica em ~0,04–0,07 nats do meio ao fim. O mais provável é que, com taxa fixa, os pesos fiquem pulando em volta de um mínimo e algumas posições generalizem pior. Uma taxa que diminui com o tempo resolveria isso, mas não está no escopo. O `best.npz` guarda o melhor ponto, então o resultado não sofre com as oscilações.
- **Viés de escolha do checkpoint:** o melhor ponto foi escolhido pelo trecho de 200 mil caracteres, que é o começo da validação inteira, então o 1,310 tem um pequeno viés otimista. Esse trecho é ~10% da validação inteira, e a diferença entre o trecho e a validação inteira, 0,02 bpc, é da mesma ordem dos outros runs.
### Comparação: H 1024 com 2 h

O E04 deixou uma pergunta: com 2 h, a H 1024, que aprende mais por caractere, passaria a H 512? Para responder, rodei um segundo treino de 120 min, igual ao E09 em tudo menos H 1024. Ele rodou depois do E09, de manhã, na mesma máquina, na tomada; a velocidade (26,1 mil caracteres/s em média, de 23,9 a 27,8 mil) é a mesma do run de 20 min do E04 (26,2 mil).

```bash
python -m scripts.train --hidden-size 1024 --learning-rate 0.0005 --max-minutes 120 --run-name E09-h1024-s1
python -m scripts.evaluate runs/E09-h1024-s1 --fold-case
python -m scripts.report E09 --extra runs/E06-adam0.0005-s1
```

| run | H | parâmetros | caracteres vistos | passadas | melhor bpc (trecho) | passo do melhor | bpc (validação inteira) | bpc com caixa ignorada |
|---|---|---|---|---|---|---|---|---|
| `E09-final-s1` | 512 | 329 k | 535 M | 31,1 | 1,290 | 219.000 (79 min) | **1,310** | 1,297 |
| `E09-h1024-s1` | 1024 | 1,18 M | 172 M | 10,0 | 1,353 | 57.000 (62 min) | 1,379 | 1,365 |

Perda de treino (média) e mediana do trecho de validação, em nats, nos 10 milhões de caracteres antes de cada marca:

| caracteres vistos | H 512: treino | H 512: validação | H 1024: treino | H 1024: validação |
|---|---|---|---|---|
| 30 M | 1,038 | 1,063 | 1,008 | 1,040 |
| 60 M | 0,951 | 0,981 | 0,953 | 0,979 |
| 100 M | 0,912 | 0,959 | 0,928 | 0,971 |
| 140 M | 0,895 | 0,951 | 0,928 | 0,965 |
| 172 M | 0,903 | 0,946 | 0,965 | 1,006 |

Observações:
- **A H 512 vence com folga:** 1,310 contra 1,379 bpc, onze vezes a régua de empate. Com 2 h, a H 1024 fica no nível da H 512 com 20 min (1,384).
- **A vantagem da H 1024 por caractere some cedo.** Ela está à frente até ~60 milhões de caracteres, como no E04. Depois disso a H 512 passa à frente com os mesmos caracteres vistos, e a H 1024 nunca mais melhora: o melhor ponto foi aos 62 min (5,3 passadas), e o resto do treino só oscilou.
- **Não é overfitting.** A perda de treino da H 1024 para de cair em ~0,93 nats e no fim sobe para 0,965. Se ela estivesse decorando o texto, o treino continuaria caindo enquanto a validação sobe. Aqui os dois pioram juntos: é o otimizador que não consegue mais avançar. A validação teve 39 saltos de mais de 0,05 nats acima do melhor valor (de 216 avaliações). A causa mais provável é a taxa: 0,0005 foi escolhida no E06 para a H 512, e uma rede com `W_hh` quatro vezes maior tende a pedir passos menores.
- **O que a comparação responde e o que não responde.** Com a taxa da base, a escolha de H 512 para o E09 estava certa. Não fica respondido se a H 1024 com uma taxa menor (por exemplo 0,00025) ou com uma taxa que diminui com o tempo passaria a H 512. Seria um terceiro treino de 2 h.

- **Amostras em três temperaturas:** ver o E08 (0,5, 0,8, 1,0 e 1,5, com e sem `--prime`). Uma amostra periódica do treino, do passo do melhor checkpoint (temperatura 1,0): "Wroke was a happy dog, Daddy was no. Helly, Tom had a lot of fun. The cat that shined and showed if they looked at a nice potartaving and when she heard a loud noise".

## 4. Limitações

- **Uma máquina só.** Todos os números de velocidade e de orçamento valem para o MacBook Air M4 com o NumPy 2.5.5 do venv. Em outra máquina, a proporção entre os tamanhos de rede (E01, E04) pode mudar, e com ela a configuração que vence no mesmo tempo.
- **Poucas seeds.** Só a configuração base (com maiúsculas e em minúsculas) rodou com duas seeds. A régua de empate (~0,006 bpc na validação inteira) sai de dois pares de runs e é grosseira; os outros experimentos têm um run por valor. As diferenças que sustentam as conclusões (E02, E03, E04, E06, E07) ficam bem acima dela; a do E05 fica perto dela.
- **Orçamento curto.** Cada run teve 20 min, e o E09 tem 120. Uma conclusão tirada com 20 min pode não valer com 2 h. O caso mais claro era o E04: a H 1024 aprende mais por caractere que a H 512 e, com 20 min, só perde por ver menos texto. Esse caso foi medido depois com 2 h (seção 3), e a H 512 continuou vencendo. Não foi medido o E07, em que o lote 128 com uma taxa maior não foi testado.
- **Uma variável por vez.** Os experimentos mudam uma variável a partir da base e não medem interações. Uma rede maior ou um lote maior podem pedir outra taxa de aprendizado, mas a taxa foi escolhida só para H 512 com lote 32. A H 1024 com 2 h (seção 3) parou de melhorar no meio do treino, o que sugere justamente uma taxa alta demais para ela.
- **Base trocada no meio da noite.** A base original (Adam 0,002) era instável, como mostraram o E01 e o E06, e foi trocada por Adam 0,0005 antes dos outros experimentos (ver "Mudança de ordem depois do E01"). Os experimentos E02–E05 e E07 usam todos a base nova e saem comparáveis entre si. Mas a taxa foi escolhida antes deles, só com a rede base.
- **Run base compartilhado.** `E06-adam0.0005-s1` é a linha de base de cinco experimentos. Se ele tivesse tido um run atipicamente bom ou ruim, isso afetaria todas as comparações ao mesmo tempo. A seed 2 (`E02-caps-s2`, 1,383 contra 1,384 bpc) mostra que não foi o caso.
- **Deriva de velocidade.** O run de 15 min do E01 mostrou que um treino sozinho não esquenta o Air a ponto de perder velocidade. Mesmo assim, os runs H 512 com maiúsculas rodaram a 82–84 mil caracteres/s até perto da meia-noite e a 79–80 mil depois (E03, `E02-caps-s2`, Adam 0,00025), 3–4% mais devagar, sem causa identificada (temperatura do ambiente, processos do sistema). Isso dá ~3 milhões de caracteres a menos em 20 min, um efeito no bpc menor que a régua de empate (no fim da curva do base, o trecho oscila ±0,01 nats nesse intervalo). Onde a velocidade importa (E03, E05, E07), as tabelas também comparam o mesmo intervalo de caracteres vistos.
- **Validação como cauda fixa.** A validação é sempre o último 10% do arquivo, a mesma em todos os runs. Isso torna os runs comparáveis, mas os resultados valem para esse trecho do texto. Como as histórias do TinyStories não têm ordem temática, o trecho deve ser representativo, mas isso não foi verificado com outra divisão. Durante o treino, a validação é medida só nos primeiros 200 mil caracteres. A validação inteira, medida no fim com o `evaluate.py`, ficou a menos de 0,05 bpc do melhor valor do trecho em todos os runs (no máximo 0,044, no E03 com 1M), menos o Adagrad 0,2 (ver o E06).
- **Taxa fixa e um run final só.** O treino não reduz a taxa de aprendizado com o tempo. Em 2 h, isso apareceu como oscilações da validação na segunda metade do E09 (ver a seção 3). O E09 tem uma seed só, e o 1,310 bpc dele carrega a mesma incerteza de ~0,006 bpc medida entre seeds.
- **Pouco texto.** O "TinyStories" deste projeto é o arquivo de validação do dataset (~19 MB), não o de treino (~1,9 GB). O E03 mostra que mais texto ainda ajudava; com 2 h, o E09 dá ~33 passadas pelo mesmo texto.
