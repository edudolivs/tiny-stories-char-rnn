# Conceitos

Explicações dos trechos do código marcados com `[Cxx]`. Procure o identificador no código (por exemplo, `[C02]`) para achar o trecho correspondente.

## C01 — Modelagem de linguagem por caractere

**Intuição.** Um modelo de linguagem dá uma probabilidade para cada continuação possível de um texto. Aqui a unidade é o caractere: depois de ler `"once upon a tim"`, o modelo deve achar `e` muito provável e `q` quase impossível. Para gerar texto novo, sorteamos um caractere dessa distribuição, acrescentamos ao texto e repetimos.

**Fórmulas.** Pela regra da cadeia, a probabilidade de um texto inteiro é o produto das probabilidades de cada caractere dado o que veio antes:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})$$

A RNN resume o passado $x_1, \dots, x_{t-1}$ no estado oculto $h_{t-1}$ e devolve uma distribuição sobre os $V$ símbolos do vocabulário. Por isso o treino é um problema de classificação com $V$ classes repetido em cada posição: a entrada é o caractere $t$ e o alvo é o caractere $t+1$.

**Exemplo numérico.** Com o texto `hello`, a entrada e o alvo são o mesmo texto deslocado em uma posição:

| t | entrada | alvo |
|---|---|---|
| 1 | `h` | `e` |
| 2 | `e` | `l` |
| 3 | `l` | `l` |
| 4 | `l` | `o` |

Na posição 3, o modelo vê `l` e deve prever `l`; na posição 4, vê o mesmo `l` e deve prever `o`. Só o estado oculto (que lembra se já passou um `l` antes) permite acertar as duas.

Caractere ou palavra? Nos nossos textos limpos, com maiúsculas (o padrão) e com `--lowercase`:

| Dataset | Símbolos (caracteres) | Palavras distintas | Maiúsculas no texto |
|---|---|---|---|
| names | 27 / 27 | 29.494 / 29.494 (cada nome conta como palavra) | 0% (o arquivo já vem em minúsculas) |
| alice | 65 / 39 | 2.962 / 2.678 | 2,6% |
| tinystories (inteiro, 19 MB) | 65 / 39 | 13.966 / 12.218 | 2,8% |

Por caractere, a saída tem entre 27 e 65 classes em vez de milhares, e o modelo consegue escrever palavras que nunca viu. O preço é que as sequências ficam umas 5 vezes mais longas e o modelo precisa aprender a soletrar antes de aprender a formar frases.

**Armadilhas comuns.**
- Esquecer o deslocamento: se o alvo for o próprio caractere da entrada, a perda vai a zero e o modelo não aprende nada útil.
- Achar que a limpeza não muda o problema: o que a limpeza descarta, o modelo nunca vai gerar. Sem `--keep-digits` não há dígitos. Com `--lowercase` não há maiúsculas, e em troca cada letra tem mais exemplos e o vocabulário cai de 65 para 39 símbolos. Manter as maiúsculas (o padrão) custa pouco: elas são só 2,8% do TinyStories, e 82% delas estão no começo de uma frase ou linha, onde são fáceis de prever. O E02 mede se vale a pena.
- Comparar perdas de datasets diferentes sem olhar o vocabulário: um modelo que chuta uniformemente tem perda $\ln V$, que é 3,30 no names ($V = 27$), 3,66 no alice em minúsculas ($V = 39$) e 4,17 com maiúsculas ($V = 65$). Ver C07. Pela mesma razão, a variante com maiúsculas e a em minúsculas não se comparam pelo bpc de cada uma: o `evaluate.py --fold-case` junta as probabilidades de `a` e `A` para medir as duas no mesmo alvo (ver abaixo).

**Comparar as duas variantes sem a caixa (`--fold-case`).** O modelo com maiúsculas distribui a probabilidade entre `a` e `A`; o em minúsculas só tem `a`. Para medir os dois no mesmo alvo, o texto da validação em minúsculas, somamos as probabilidades de cada par e trocamos o alvo pela sua minúscula:

$$\ell_t^{\text{sem caixa}} = -\ln\big(P(\text{minúscula}(y_t)) + P(\text{maiúscula}(y_t))\big)$$

Símbolos sem par (pontuação, espaço, `\n`) ficam como estão. Exemplo: com $P(A) = 0{,}2$ e $P(a) = 0{,}5$, o alvo `A` custa $-\ln 0{,}2 = 1{,}61$ nats normalmente e $-\ln 0{,}7 = 0{,}36$ sem caixa. A perda sem caixa nunca é maior que a normal, porque a soma inclui a probabilidade do alvo original e $-\ln$ é decrescente. Num modelo só com minúsculas as duas são iguais. O modelo com maiúsculas continua vendo a caixa na entrada; o que muda é só o que se cobra na saída.

**Onde no código:** `charrnn/text.py` → classe `Vocabulary` (procure por `[C01]`). A limpeza que define os símbolos está em `clean_text` e `allowed_chars`, no mesmo arquivo; a variante em minúsculas sai do `scripts/prepare_data.py --lowercase`, que grava `<dataset>-lower.txt`. A comparação sem caixa está em `scripts/evaluate.py` → `case_folding` e `folded_loss_sum` (também `[C01]`).

**Para aprofundar:** Andrej Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015), e o gist `min-char-rnn.py`.

## C02 — Vocabulário, índices e one-hot

**Intuição.** A rede só faz contas com números. O vocabulário é a lista dos caracteres que aparecem no texto, em ordem fixa; a posição de cada caractere na lista é o seu índice. `encode` troca caracteres por índices, `decode` faz o caminho inverso. Para entrar nas contas da RNN, o índice vira um vetor one-hot: tamanho $V$, com 1 na posição do caractere e 0 no resto.

**Fórmulas.** Com vocabulário $c_0, c_1, \dots, c_{V-1}$, o caractere $c_i$ vira o vetor $x \in \mathbb{R}^V$ com $x_j = 1$ se $j = i$ e $x_j = 0$ caso contrário. Na convenção de vetores-linha do projeto, a entrada da recorrência é

$$x_t W_{xh} = (W_{xh})_{i,:}$$

isto é, multiplicar um one-hot por $W_{xh}$ (forma $(V, H)$) apenas seleciona a linha $i$ da matriz. Cada caractere tem a sua linha de $H$ números, que o treino ajusta.

**Exemplo numérico.** O vocabulário do alice, com maiúsculas, tem 65 símbolos. A ordem é a da tabela ASCII: `\n`, espaço, `! " ' ( ) , - . : ; ?` (índices 0 a 12), `A` a `Z` (13 a 38) e `a` a `z` (39 a 64). Então:

- `encode("hat")` = `[46, 39, 58]` (`h` é a 8ª letra minúscula: 39 + 7 = 46).
- `encode("Hat")` = `[20, 39, 58]`: para o modelo, `H` e `h` são símbolos tão diferentes quanto `h` e `q`.
- `decode([46, 39, 58])` = `"hat"`.

Na variante `alice-lower.txt` (39 símbolos, sem `A`–`Z`), as minúsculas ocupam os índices 13 a 38 e `encode("hat")` = `[20, 13, 32]`. O mesmo índice 20 é `H` num vocabulário e `h` no outro: um checkpoint só faz sentido com o vocabulário com que foi treinado.

Com um vocabulário de 4 símbolos e $H = 3$:

$$\text{one\_hot}(1) = [0, 1, 0, 0], \qquad W_{xh} = \begin{bmatrix} 0 & 1 & 2 \\ 3 & 4 & 5 \\ 6 & 7 & 8 \\ 9 & 10 & 11 \end{bmatrix}, \qquad [0, 1, 0, 0]\, W_{xh} = [3, 4, 5]$$

Num lote com forma $(B, T)$, `one_hot` devolve $(B, T, V)$: um vetor para cada caractere de cada sequência.

**Armadilhas comuns.**
- Ordem do vocabulário que muda entre execuções: iterar sobre um `set` de strings não dá sempre a mesma ordem (o hash de strings é aleatório a cada execução do Python). Por isso o vocabulário é `sorted`, e o checkpoint precisa guardar a lista de caracteres junto com os pesos; sem ela, os índices gerados não voltam para as letras certas.
- Caractere que não está no vocabulário: se o vocabulário for montado só com parte do texto, a validação ou o `--prime` da geração podem ter um caractere que não está nele. `encode` levanta `ValueError` com o caractere em vez de seguir em silêncio. Monte o vocabulário com o texto inteiro, antes de dividir treino e validação.
- Memória do one-hot: um lote de 32 × 50 com $V = 65$ ocupa 812 KiB em float64 (462 KiB com $V = 37$), quase todo de zeros. Funciona para o nosso tamanho, mas indexar `W_xh[indices]` dá o mesmo resultado sem montar os vetores.

**Onde no código:** `charrnn/text.py` → `Vocabulary.__init__`, `Vocabulary.encode`, `Vocabulary.decode` e `one_hot` (procure por `[C02]`).

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 6.2.2.3 (unidades softmax para distribuições sobre $V$ classes) e cap. 10; o gist `min-char-rnn.py` de Karpathy monta o mesmo vocabulário com `char_to_ix` e `ix_to_char`.

## C03 — Treino/validação e por que separar

**Intuição.** A perda no texto de treino mede o quanto o modelo se ajustou àquele texto, não o quanto ele aprendeu inglês. Uma rede grande o bastante decora o treino e leva a perda perto de zero, mas continua ruim em frases que nunca viu. Por isso guardamos um pedaço do texto que o treino nunca toca, a validação, e medimos a perda nele. É esse número que escolhe o melhor checkpoint e compara configurações (C15).

No projeto, a validação é a **cauda fixa** do texto: os últimos 10%, num bloco contíguo, separados **antes** de qualquer outro corte. O `train --train-chars N` corta só o treino, depois da divisão. Assim, dois runs no mesmo dataset com `--train-chars` 1M e 3M (experimento E03) são avaliados exatamente nos mesmos caracteres, e a diferença de perda vem do treino, não de uma validação diferente. Se o texto fosse cortado antes (por exemplo com `prepare_data --max-chars`), os últimos 10% seriam outro trecho e as perdas deixariam de ser comparáveis.

**Fórmulas.** Com o texto codificado $x_0, x_1, \dots, x_{N-1}$ e a fração $f$ (padrão 0,1):

$$N_{val} = \operatorname{round}(f \cdot N), \qquad \text{treino} = x_{0} \dots x_{N - N_{val} - 1}, \qquad \text{validação} = x_{N - N_{val}} \dots x_{N-1}$$

As duas partes juntas são o texto inteiro, sem repetir nem perder caracteres. O arredondamento evita surpresas de ponto flutuante: $0{,}29 \times 100$ dá $28{,}999\ldots$ no computador, e `int` daria 28 em vez de 29. (O `round` do Python arredonda empates para o par: com $f = 0{,}1$ e $N = 25$, $\operatorname{round}(2{,}5) = 2$.)

**Exemplo numérico.** Com o texto `"once upon a time there was a cat."` ($N = 33$) e $f = 0{,}1$: $N_{val} = \operatorname{round}(3{,}3) = 3$. O treino são os 30 primeiros caracteres, `"once upon a time there was a c"`, e a validação é `"at."`.

Em escala real, o alice processado tem ~143 mil caracteres: ~129 mil de treino e ~14,3 mil de validação. O arquivo de validação do TinyStories tem ~19 milhões: ~1,9 milhão ficam na validação, e por isso a avaliação periódica usa só os primeiros `--eval-chars` (200 mil) dela.

Um detalhe da fronteira: o último caractere do treino (`c`) teria como alvo o primeiro da validação (`a`). Esse par não é usado por nenhum dos dois lados. Perde-se um exemplo em dezenas de milhares, em troca de nenhum caractere da validação aparecer no treino, nem como alvo.

**Armadilhas comuns.**
- Vazamento ao embaralhar trechos sobrepostos: se o texto for cortado em janelas que se sobrepõem (`"once up"`, `"nce upo"`, `"ce upon"`…) e as janelas forem sorteadas entre treino e validação, quase todo caractere da validação também está numa janela de treino. A perda de validação fica otimista e para de detectar overfitting. Um bloco contíguo só tem uma fronteira, e ela não vaza (ver o detalhe acima).
- Cauda que não representa o texto: se o arquivo estiver ordenado (nomes em ordem alfabética ou por popularidade, capítulos que mudam de assunto), os últimos 10% podem ser diferentes do resto, e a perda de validação fica mais alta sem que o modelo esteja pior. Vale olhar o começo e o fim do arquivo antes de confiar no número.
- Vocabulário montado só com o treino: um caractere que só aparece na validação faz o `encode` falhar. Monte o vocabulário com o texto inteiro e só depois divida (C02).
- Usar a validação para decidir tudo e depois apresentar a perda dela como a perda "em texto novo": de tanto escolher hiperparâmetros por ela, a validação também é um pouco ajustada. Para um número realmente independente seria preciso um terceiro conjunto, de teste.

**Onde no código:** `charrnn/batches.py` → `train_val_split` (procure por `[C03]`).

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 5.3 (hiperparâmetros e conjuntos de validação).

## C04 — Sequências truncadas e lotes contíguos

**Intuição.** Não dá para fazer forward e backward no texto inteiro de uma vez: o BPTT (C08) guarda os estados de todos os passos, e o alice tem ~129 mil caracteres de treino. Então o texto é cortado em sequências de $T$ caracteres (`seq_length`) e cada sequência é um passo de treino. O gradiente só volta $T$ passos, mas o estado oculto pode ir mais longe: o estado final de uma sequência vira o estado inicial da seguinte (C09). Para isso funcionar, a sequência seguinte tem que **continuar** o texto exatamente de onde a anterior parou.

Com lotes de $B$ sequências, cada linha do lote precisa da sua própria continuação. A solução é dividir o texto em $B$ **fluxos** contíguos de mesmo tamanho, um por linha, e andar pelos fluxos em paralelo, $T$ colunas por vez. A linha $b$ do lote $k+1$ continua a linha $b$ do lote $k$, e o estado oculto `h[b]` passa de um lote para o outro.

**Fórmulas.** Com $N$ caracteres, lote $B$ e sequência $T$:

$$K = \left\lfloor \frac{N - 1}{B \cdot T} \right\rfloor \text{ lotes por passada}, \qquad L = K \cdot T \text{ caracteres por fluxo}$$

O $-1$ existe porque o último alvo precisa de um caractere depois da última entrada. No lote $k$, linha $b$, coluna $t$:

$$\text{inputs}[b, t] = x_{bL + kT + t}, \qquad \text{targets}[b, t] = x_{bL + kT + t + 1}$$

São usados os caracteres $x_0 \dots x_{BL}$; o resto do fim do texto ($N - 1 - BL$ caracteres, menos de $B \cdot T$) é descartado em toda passada.

**Exemplo numérico.** Texto `"a big cat."` ($N = 10$), $B = 2$, $T = 2$. Então $K = \lfloor 9/4 \rfloor = 2$ lotes e $L = 4$. Os fluxos de entrada são `x[0:4]` e `x[4:8]`; os de alvo, o mesmo deslocado em 1:

| linha | fluxo de entrada | fluxo de alvo |
|---|---|---|
| 0 | `a bi` | ` big` |
| 1 | `g ca` | ` cat` |

Os lotes pegam 2 colunas por vez:

| lote | inputs (linha 0, linha 1) | targets (linha 0, linha 1) |
|---|---|---|
| 0 | `a ` , `g ` | ` b` , ` c` |
| 1 | `bi` , `ca` | `ig` , `at` |

A linha 0 lê `a ` e depois `bi`, ou seja, `a bi` seguido; a linha 1 lê `g ` e depois `ca`. O `t` só aparece como alvo e o `.` é descartado.

Compare com o jeito ingênuo, que corta o texto em blocos de $B \cdot T$ e faz `reshape(B, T)` em cada um: o lote 0 seria (`a `, `bi`) e o lote 1 (`g `, `ca`). A linha 0 do lote 1 (`g `) não continua a linha 0 do lote 0 (`a `), e levar o estado oculto adiante passaria para a linha 0 a memória de um trecho que não é o anterior.

Em escala real, com o treino do alice (~129 mil caracteres), $B = 32$ e $T = 50$: cada fluxo tem 4 mil caracteres, uma passada tem $K = 80$ lotes, e sobram ~1 mil caracteres no fim (0,8%). Com o TinyStories inteiro (~17,2 milhões de treino), são ~10,75 mil lotes por passada.

**Armadilhas comuns.**
- Embaralhar os lotes: é comum em outras redes, mas aqui quebra a continuidade, e o estado levado adiante passa a ser ruído.
- Esquecer o caractere extra do alvo: montar `targets` com `x[1:]` sem descontar 1 de $N$ faz os dois arrays terem tamanhos diferentes ou o último alvo sair do texto.
- Levar o estado de uma passada para a seguinte: no fim de uma passada, a linha $b$ volta ao começo do fluxo $b$, que não continua o fim dele. O mais simples é zerar o estado no começo de cada passada, como o `min-char-rnn.py` faz ao voltar ao início do texto.
- Lote grande demais para o texto: com $B$ fluxos, cada um tem só $N/B$ caracteres. Com texto pequeno e $B \cdot T$ grande, há poucos lotes por passada e o resto descartado pesa mais. Se o texto não der nem um lote ($N < B \cdot T + 1$), `iterate_batches` levanta `ValueError` em vez de não gerar nada.
- Com `batch_size=1` (`SingleRNN`), os lotes ainda têm forma $(1, T)$: o chamador usa a linha 0, de forma $(T,)$.

**Onde no código:** `charrnn/batches.py` → `split_into_streams` (monta os fluxos) e `iterate_batches` (corta os lotes); procure por `[C04]`. `num_batches` dá $K$.

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, cap. 10; o gist `min-char-rnn.py` de Karpathy faz o mesmo com um fluxo só ($B = 1$): anda pelo texto de `seq_length` em `seq_length` e leva `hprev` de uma sequência para a seguinte.

## C05 — Equações da RNN (recorrência, tanh)

**Intuição.** Para prever o próximo caractere, o modelo precisa lembrar do que já leu. A RNN guarda essa memória num vetor de $H$ números, o estado oculto $h$. A cada caractere, ela mistura o caractere novo com o estado anterior, passa o resultado pela tanh e obtém o estado novo. A partir do estado novo, uma camada linear dá os logits do próximo caractere (que a softmax de C06 transforma em probabilidades). Os mesmos pesos são usados em todas as posições: a rede é uma única função aplicada de novo a cada caractere, alimentada pela própria saída.

**Fórmulas.** Na convenção de vetores-linha do projeto, com $x_t$ o one-hot do caractere $t$ (C02):

$$h_t = \tanh\!\left(x_t W_{xh} + h_{t-1} W_{hh} + b_h\right) \qquad\qquad z_t = h_t W_{hy} + b_y$$

| Símbolo | Forma | Papel |
|---|---|---|
| $x_t$ | $(V,)$ | caractere de entrada (one-hot) |
| $h_{t-1}, h_t$ | $(H,)$ | estado anterior e estado novo |
| $W_{xh}$ | $(V, H)$ | entrada → estado; $x_t W_{xh}$ é a linha do caractere |
| $W_{hh}$ | $(H, H)$ | estado anterior → estado novo (a recorrência) |
| $W_{hy}$ | $(H, V)$ | estado → logits |
| $b_h$, $b_y$ | $(H,)$, $(V,)$ | vieses |
| $z_t$ | $(V,)$ | logits do caractere $t+1$ |

Como $x_t$ é one-hot, $x_t W_{xh}$ é só a linha de $W_{xh}$ do caractere, e o código escreve `W_xh[char_idx]`. Com $V = 37$ e $H = 128$, são $37 \cdot 128 + 128 \cdot 128 + 128 \cdot 37 + 128 + 37 = 26.021$ parâmetros, e cerca de 63% deles (16.384) estão em $W_{hh}$.

A tanh espreme cada componente para o intervalo $(-1, 1)$. Sem ela, $h_t$ seria uma função linear de todo o passado e poderia crescer sem limite a cada passo; com ela, o estado fica limitado e a rede consegue representar relações não lineares. Perto de 0 a tanh é quase a identidade ($\tanh a \approx a$), e para $|a|$ grande ela satura em $\pm 1$.

**Exemplo numérico.** Vocabulário `a`, `b`, `c` ($V = 3$), $H = 2$, vieses zero e

$$W_{xh} = \begin{bmatrix} 0{,}5 & -0{,}3 \\ 0{,}1 & 0{,}2 \\ -0{,}4 & 0{,}6 \end{bmatrix}, \quad W_{hh} = \begin{bmatrix} 0{,}8 & -0{,}1 \\ 0{,}2 & 0{,}5 \end{bmatrix}, \quad W_{hy} = \begin{bmatrix} 1 & -1 & 0 \\ 0{,}5 & 0{,}5 & -1 \end{bmatrix}$$

Lendo `ab` a partir de $h_0 = [0;\ 0]$:

| $t$ | entrada | $x_t W_{xh}$ | $h_{t-1} W_{hh}$ | $h_t$ | probabilidades de `a`, `b`, `c` |
|---|---|---|---|---|---|
| 1 | `a` | $[0{,}5;\ -0{,}3]$ | $[0;\ 0]$ | $[0{,}462;\ -0{,}291]$ | $[0{,}42;\ 0{,}17;\ 0{,}41]$ |
| 2 | `b` | $[0{,}1;\ 0{,}2]$ | $[0{,}311;\ -0{,}192]$ | $[0{,}390;\ 0{,}008]$ | $[0{,}47;\ 0{,}22;\ 0{,}31]$ |

Se a sequência começasse direto em `b` (com $h_0 = 0$), o estado seria $[0{,}100;\ 0{,}197]$ e as probabilidades $[0{,}40;\ 0{,}33;\ 0{,}27]$. É o mesmo caractere de entrada com previsões diferentes: a diferença vem toda do `a` que passou antes, guardado em $h_1$ e trazido por $W_{hh}$.

**Armadilhas comuns.**
- Misturar as convenções: em textos que usam vetores-coluna, a recorrência é $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t)$ e as matrizes têm formas transpostas, $(H, V)$ etc. O gist de Karpathy usa vetores-coluna. Aqui tudo é vetor-linha, e é isso que permite empilhar um lote `(B, H)` sem mudar a fórmula (C17).
- Usar o estado errado para os logits: os logits do passo $t$ saem de $h_t$, o estado *depois* de ler $x_t$. Usar $h_{t-1}$ faz o modelo prever sem ver o caractere atual.
- Zerar o estado a cada sequência: no treino com sequências truncadas, o $h$ do fim de um lote é o $h_{\text{prev}}$ do lote seguinte, para a memória atravessar a fronteira (C09). `forward` recebe `h_prev` e devolve `h_last` por isso.
- Duplicar a fórmula: o `forward` chama `step` a cada caractere. Se cada um tivesse a sua cópia da recorrência, uma correção feita em só um deles faria o texto gerado vir de um modelo diferente do treinado.

**Onde no código:** `charrnn/rnn.py` → `SingleRNN.step`, chamado por `SingleRNN.forward` a cada caractere (procure por `[C05]`).

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seções 10.1 e 10.2 (grafos desdobrados e as equações 10.8 a 10.11, em vetores-coluna); Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015), e o gist `min-char-rnn.py`.

## C06 — Softmax estável (subtrair o máximo)

**Intuição.** A RNN devolve, para cada posição, um vetor de $V$ números quaisquer, os logits. A softmax os transforma numa distribuição de probabilidade: exponencia cada logit (tudo fica positivo) e divide pela soma (tudo soma 1). O logit maior ganha a maior probabilidade, mas os outros não zeram. O problema é a exponencial: `exp(1000)` não cabe num float64 e vira `inf`. Como a softmax só depende das *diferenças* entre os logits, subtraímos o maior deles antes de exponenciar. O resultado é o mesmo e a maior exponencial passa a ser `exp(0) = 1`.

**Fórmulas.** Para logits $z \in \mathbb{R}^V$:

$$\text{softmax}(z)_j = \frac{e^{z_j}}{\sum_{k=1}^{V} e^{z_k}}$$

Somar uma constante $c$ a todos os logits não muda nada, porque $e^{c}$ aparece em cima e embaixo:

$$\frac{e^{z_j + c}}{\sum_k e^{z_k + c}} = \frac{e^{c}\, e^{z_j}}{e^{c} \sum_k e^{z_k}} = \text{softmax}(z)_j$$

Com $c = -\max_k z_k$, todos os expoentes ficam $\le 0$ (nenhuma exponencial passa de 1) e pelo menos um é exatamente 0 (a soma no denominador é $\ge 1$, nunca zero).

**Exemplo numérico.** Logits $z = [2;\ 1;\ 0{,}1]$:

| | $z$ | $e^{z}$ | probabilidade |
|---|---|---|---|
| caractere 0 | 2 | 7,389 | 7,389 / 11,213 = 0,659 |
| caractere 1 | 1 | 2,718 | 0,242 |
| caractere 2 | 0,1 | 1,105 | 0,099 |
| soma | | 11,213 | 1 |

Agora some 1000 a todos: $z = [1002;\ 1001;\ 1000{,}1]$. A fórmula direta calcula `exp(1002) = inf` e devolve `inf / inf = nan`. Subtraindo o máximo (1002), os expoentes viram $[0;\ -1;\ -1{,}9]$, as exponenciais $[1;\ 0{,}368;\ 0{,}150]$, a soma 1,517 e as probabilidades voltam a ser $[0{,}659;\ 0{,}242;\ 0{,}099]$.

A função trabalha no último eixo: com logits `(T, V)` ou `(B, T, V)`, cada caractere de cada sequência tem a sua distribuição, e o máximo subtraído é o de cada linha (`keepdims=True`).

**Armadilhas comuns.**
- Achar que logits enormes não acontecem: em float64, `exp` estoura acima de ≈ 709,8 e dá zero abaixo de ≈ −745. Um modelo no começo do treino fica longe disso, mas uma taxa de aprendizado alta pode levar os logits até lá; aí a perda vira `nan` e o treino inteiro se perde.
- Estouro para baixo também quebra: se todos os logits forem muito negativos (por exemplo, −1000), todas as exponenciais viram 0 e a divisão dá `0/0 = nan`. Subtrair o máximo resolve os dois lados.
- Subtrair o máximo do array inteiro em vez do máximo de cada linha: a conta continua valendo (qualquer constante serve), mas uma linha com logits muito menores que o máximo global tem todas as exponenciais zeradas e volta ao `0/0` de cima. O máximo é por linha, no último eixo.
- Esquecer `keepdims=True`: sem ele, o máximo de `(T, V)` tem forma `(T,)` e o NumPy tenta alinhá-lo com o eixo de tamanho `V`. Dá erro de forma ou, pior, se `T == V`, subtrai o número errado de cada coluna sem avisar.

**Onde no código:** `charrnn/losses.py` → `softmax` (procure por `[C06]`).

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 4.1 (estouro para cima e para baixo, com a softmax como exemplo) e seção 6.2.2.3 (unidades softmax).

## C07 — Entropia cruzada, perda inicial ≈ ln(V), perplexidade

**Intuição.** Em cada posição, o modelo dá uma probabilidade para cada um dos $V$ caracteres. A perda olha só para a probabilidade que ele deu ao caractere que de fato veio a seguir e toma $-\log$ dela: perto de 0 se o modelo deu probabilidade perto de 1, grande se deu probabilidade perto de 0. A perda de uma sequência é a média dessas perdas por caractere.

Um modelo que ainda não aprendeu nada dá a mesma probabilidade $1/V$ a todos os caracteres. A perda dele é $-\ln(1/V) = \ln V$. É por isso que a perda logo no começo do treino deve estar perto de $\ln V$: se estiver muito acima, a inicialização está ruim; se estiver muito abaixo, há vazamento (por exemplo, o alvo entrou na entrada; ver C01).

**Fórmulas.** Com probabilidades $p_t = \text{softmax}(z_t)$ e alvos $y_t$, para $N$ caracteres ($N = T$ numa sequência, $N = B \cdot T$ num lote):

$$L = -\frac{1}{N} \sum_{t=1}^{N} \ln p_{t,\,y_t}$$

O $\ln$ é o natural, então a perda está em *nats*. Duas formas de ler o mesmo número:

$$\text{perplexidade} = e^{L} \qquad\qquad \text{bits por caractere} = \frac{L}{\ln 2} = -\frac{1}{N}\sum_t \log_2 p_{t,\,y_t}$$

A perplexidade é "entre quantos caracteres o modelo está em dúvida, em média": a do modelo uniforme é exatamente $V$. Os bits por caractere (bpc) são quantos bits, em média, um compressor que usasse o modelo gastaria por caractere. O bpc é a métrica principal do relatório.

Para o backward (C08), juntar softmax e entropia cruzada dá um gradiente simples em relação aos logits. Para um caractere, com $L_t = -\ln p_{t,y_t} = -z_{t,y_t} + \ln \sum_k e^{z_{t,k}}$:

$$\frac{\partial L_t}{\partial z_{t,j}} = p_{t,j} - \mathbb{1}[j = y_t]$$

ou seja, `probs - one_hot(alvo)`. Como $L$ é a média, cada linha ainda é dividida por $N$.

**Exemplo numérico.** Com as probabilidades do exemplo de C06, $p = [0{,}659;\ 0{,}242;\ 0{,}099]$:

- se o alvo é o caractere 0: perda $= -\ln 0{,}659 = 0{,}417$;
- se o alvo é o caractere 2: perda $= -\ln 0{,}099 = 2{,}317$;
- uma sequência com esses dois alvos: $L = (0{,}417 + 2{,}317)/2 = 1{,}367$, perplexidade $e^{1{,}367} = 3{,}92$, bpc $= 1{,}367 / 0{,}693 = 1{,}97$.

O gradiente em relação aos logits, para o alvo 0 sozinho, é $[0{,}659 - 1;\ 0{,}242;\ 0{,}099] = [-0{,}341;\ 0{,}242;\ 0{,}099]$: empurra o logit certo para cima e os outros para baixo, cada um na proporção da probabilidade que recebeu. As componentes somam 0.

Perda inicial nos nossos vocabulários:

| Vocabulário | $\ln V$ (perda) | perplexidade | bpc |
|---|---|---|---|
| tinystories em minúsculas, $V = 37$ | 3,61 | 37 | 5,21 |
| com maiúsculas, $V = 63$ | 4,14 | 63 | 5,98 |

Para comparação, um bpc de 1,5 equivale a perda 1,04 e perplexidade 2,83: o modelo hesita, em média, entre menos de 3 caracteres.

**Armadilhas comuns.**
- Somar em vez de tirar a média: com a soma, a perda de uma sequência de 50 caracteres começa em $50 \cdot \ln 37 = 180{,}5$, e o tamanho do gradiente (e portanto a taxa de aprendizado boa) muda quando se troca `seq_length` ou `batch_size`. O gist `min-char-rnn.py` usa a soma; o nosso contrato usa a média, e o `backward` divide por $N$ para combinar com ela.
- `log(0) = -inf`: se a softmax der probabilidade exatamente 0 ao alvo (o que, em float64, exige que o logit do alvo fique uns 745 abaixo do maior), a perda vira infinito. Na prática isso só acontece depois que o treino já divergiu; se acontecer, o problema está na taxa de aprendizado ou no clipping (C11), não na perda.
- Comparar bpc entre vocabulários diferentes: o modelo com $V = 63$ também precisa acertar maiúsculas e minúsculas, então seu bpc não se compara diretamente com o de $V = 37$. Ver a "Métrica principal" no CLAUDE.md (`--fold-case`).
- Tirar a média das perplexidades de vários lotes: a perplexidade é $e^{L}$ da perda média, não a média dos $e^{L}$ de cada lote. Como $e^{x}$ é convexa, a média das perplexidades é sempre maior ou igual à perplexidade da média.
- Misturar nats e bits: `np.log` é o natural. Um número de perda "1,0" de outro trabalho pode estar em bits (= 0,69 nat).

**Onde no código:** `charrnn/losses.py` → `cross_entropy`, `cross_entropy_grad_logits`, `perplexity` e `bits_per_char` (procure por `[C07]`).

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 3.13 (entropia e entropia cruzada), seção 6.2.2.3 (softmax combinada com log-verossimilhança); Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015), e o gist `min-char-rnn.py`, que calcula a mesma perda (somada) e o mesmo gradiente.

## C08 — Retropropagação no tempo (BPTT)

**Intuição.** Para treinar, precisamos saber quanto a perda muda quando mexemos em cada peso. Desdobrada no tempo, a RNN de $T$ passos é uma rede comum de $T$ camadas que compartilham os mesmos pesos. Retropropagação no tempo (BPTT) é a retropropagação normal nessa rede desdobrada: percorremos os passos de trás para frente e, como os pesos são os mesmos em todos os passos, somamos a contribuição de cada passo.

O ponto central é o estado oculto. $h_t$ influencia a perda por dois caminhos: pelos logits do passo $t$ (a previsão feita agora) e por $h_{t+1}$ (tudo que vem depois). Por isso o gradiente de $h_t$ tem duas parcelas, e a segunda só fica disponível depois que o passo $t+1$ foi processado. É esse o motivo de andar de trás para frente.

**Fórmulas.** Com a perda média $L = \frac{1}{T}\sum_t \ell_t$ e a pré-ativação $a_t = x_t W_{xh} + h_{t-1} W_{hh} + b_h$ (então $h_t = \tanh a_t$), usamos duas regras para vetores-linha: se $y = u W$, então

$$\frac{\partial L}{\partial u} = \frac{\partial L}{\partial y}\, W^{\top} \qquad \text{e} \qquad \frac{\partial L}{\partial W} = u^{\top} \frac{\partial L}{\partial y} \quad (\text{produto externo, forma de } W)$$

Escrevendo $\delta z_t = \partial L / \partial z_t$ e $\delta a_t = \partial L / \partial a_t$, de $t = T$ até $t = 1$:

1. Saída (C07), já com a divisão por $T$ da média: $\delta z_t = (p_t - \mathbf{1}_{y_t})/T$, com $\mathbf{1}_{y_t}$ o one-hot do alvo $y_t$.
2. Camada de saída: $\partial L/\partial W_{hy} \mathrel{+}= h_t^{\top} \delta z_t$ e $\partial L/\partial b_y \mathrel{+}= \delta z_t$.
3. Estado oculto, com as duas parcelas:
$$\frac{\partial L}{\partial h_t} = \underbrace{\delta z_t\, W_{hy}^{\top}}_{\text{previsão do passo } t} + \underbrace{\delta a_{t+1}\, W_{hh}^{\top}}_{\text{passos seguintes}}, \qquad \delta a_{T+1} = 0$$
4. Tanh: como $\tanh'(a) = 1 - \tanh^2(a)$, usamos o próprio $h_t$ guardado no forward: $\delta a_t = \frac{\partial L}{\partial h_t} \odot (1 - h_t^2)$.
5. Pesos da recorrência: $\partial L/\partial W_{hh} \mathrel{+}= h_{t-1}^{\top} \delta a_t$, $\partial L/\partial b_h \mathrel{+}= \delta a_t$ e, como $x_t$ é one-hot, $\partial L/\partial W_{xh} = x_t^{\top} \delta a_t$ só soma $\delta a_t$ na linha do caractere de entrada.
6. A parcela que vai para o passo anterior é $\delta a_t W_{hh}^{\top}$ (o `dh_from_next` do código).

Abrindo o passo 3, o gradiente que chega a $h_t$ vindo de $k$ passos à frente atravessa $k$ vezes o fator $\text{diag}(1 - h^2)\, W_{hh}^{\top}$. Se esse produto encolhe, a influência de caracteres distantes some; se cresce, explode (C10). O gradiente em relação a $h_0$ (o `h_prev`) não é calculado: no BPTT truncado, o lote anterior já foi atualizado e não recebe mais gradiente (C09).

**Exemplo numérico.** $V = 2$, $H = 1$ (tudo escalar), vieses zero, $W_{xh} = [0{,}5;\ -0{,}5]$, $W_{hh} = 0{,}9$, $W_{hy} = [1;\ -1]$. Entradas $[0, 1]$, alvos $[1, 0]$, $h_0 = 0$.

Forward: $h_1 = \tanh(0{,}5) = 0{,}462$, $h_2 = \tanh(-0{,}5 + 0{,}9 \cdot 0{,}462) = -0{,}084$; probabilidades $p_1 = [0{,}716;\ 0{,}284]$ e $p_2 = [0{,}458;\ 0{,}542]$; perda $L = (-\ln 0{,}284 - \ln 0{,}458)/2 = 1{,}020$.

Backward, com $T = 2$:

| passo | $\delta z_t = (p_t - \mathbf{1}_{y_t})/2$ | $\delta z_t W_{hy}^{\top}$ | vindo de $t+1$: $\delta a_{t+1} \cdot 0{,}9$ | $\partial L/\partial h_t$ | $\delta a_t = \frac{\partial L}{\partial h_t}(1 - h_t^2)$ |
|---|---|---|---|---|---|
| 2 | $[-0{,}271;\ 0{,}271]$ | $-0{,}542$ | 0 | $-0{,}542$ | $-0{,}538$ |
| 1 | $[0{,}358;\ -0{,}358]$ | $0{,}716$ | $-0{,}484$ | $0{,}232$ | $0{,}182$ |

No passo 1, a parcela que vem do futuro ($-0{,}484$) quase cancela a parcela local ($0{,}716$): o mesmo $h_1$ que ajudaria a previsão do passo 1 atrapalha a do passo 2. Os gradientes:

- $\partial L/\partial W_{hh} = h_0\, \delta a_1 + h_1\, \delta a_2 = 0 \cdot 0{,}182 + 0{,}462 \cdot (-0{,}538) = -0{,}249$;
- $\partial L/\partial W_{xh}$: linha 0 (entrada do passo 1) $= 0{,}182$, linha 1 (passo 2) $= -0{,}538$;
- $\partial L/\partial b_h = 0{,}182 - 0{,}538 = -0{,}356$.

Diferenças finitas centradas em $W_{hh}$ (com $\varepsilon = 10^{-6}$) dão $-0{,}24863584$, igual ao analítico em todas as 8 casas.

**Armadilhas comuns.**
- Esquecer a parcela do passo seguinte: o código roda e a perda até cai, porque cada passo ainda aprende a prever a partir do caractere atual, mas a rede nunca aprende a usar a memória. Só o gradcheck (C13) pega esse erro com certeza.
- Inverter o produto externo de $W_{hh}$: `np.outer(dpre_activation, h_prev)` tem a mesma forma $(H, H)$ que `np.outer(h_prev, dpre_activation)`, então nenhum erro de forma aparece, mas o gradiente sai transposto. Com $W_{xh}$ e $W_{hy}$ a forma errada denuncia; com a matriz quadrada, não.
- Usar a pré-ativação na derivada da tanh: $1 - h_t^2$ usa a *saída* $h_t$. Escrever $1 - a_t^2$ dá um número parecido perto de 0 e errado longe dele.
- Atribuir em vez de somar: os pesos são compartilhados entre os passos, então cada passo *soma* a sua contribuição (`+=`). Na versão com lotes, `grads["W_xh"][inputs] += d` com índices repetidos soma só uma vez por índice; é preciso `np.add.at`.
- Dividir por $T$ duas vezes, ou nenhuma: a divisão já está em $\delta z_t$ (`cross_entropy_grad_logits`). Daí para trás, tudo herda o $1/T$.
- Fazer clipping dentro do `backward`: o gradcheck compara o gradiente verdadeiro, e o clipping de propósito o muda. O clipping fica no otimizador (C11).

**Onde no código:** `charrnn/rnn.py` → `SingleRNN.backward` (procure por `[C08]`); a primeira etapa, $\delta z_t$, está em `charrnn/losses.py` → `cross_entropy_grad_logits`.

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 10.2.2 (gradiente numa RNN, em vetores-coluna); Karpathy, gist `min-char-rnn.py` (função `lossFun`, o mesmo laço de trás para frente com `dhnext`).

## C09 — BPTT truncado e estado oculto levado entre lotes

**Intuição.** O treino vê o texto em sequências de $T$ caracteres (C04), e o backward (C08) só volta esses $T$ passos. Mas o **forward** não precisa esquecer tudo na fronteira: o estado oculto do fim de um lote vira o estado inicial do lote seguinte, porque a linha $b$ do lote seguinte continua o texto da linha $b$ deste. Assim a memória atravessa a fronteira para frente, mesmo que o gradiente não atravesse para trás. É isso que "BPTT truncado" quer dizer: a recorrência roda pelo fluxo inteiro (C04), mas o gradiente só é calculado numa janela de $T$ passos.

**Fórmulas.** Com $h^{(k)}_T$ o último estado do lote $k$:

$$h^{(k+1)}_0 = h^{(k)}_T, \qquad \frac{\partial L^{(k+1)}}{\partial h^{(k)}_T} \text{ não é calculado}$$

O estado entra no lote seguinte como uma constante: o lote $k$ já teve seus pesos atualizados, e o gradiente da perda do lote $k+1$ não volta para ele. Então:

- **memória no forward:** vai até o começo do fluxo (até $L$ caracteres por passada, C04); um caractere de 300 posições atrás ainda pode influenciar $h$;
- **aprendizado de dependências:** só até $T$ passos; o modelo não recebe sinal para aprender a guardar algo por mais de $T$ caracteres de propósito, só aproveita o que já guarda por acaso.

No começo de cada passada o estado volta a zero: a linha $b$ recomeça no início do fluxo $b$, que não continua o fim dele (C04).

**Exemplo numérico.** Texto minúsculo (a frase `the quick brown fox jumps over the lazy dog.` repetida 8 vezes, 324 caracteres de treino), `SingleRNN` com $H = 64$, Adam 0,01, 25 mil caracteres vistos:

| Estado entre lotes | $T = 5$ | $T = 25$ |
|---|---|---|
| levado adiante | 0,0000 | 0,0003 |
| zerado a cada lote | 0,0750 | 0,0158 |

(perda de treino final, em nats: a média dos últimos 200 passos, que é a coluna `train_loss` do log com avaliação a cada 200 passos). Com $T = 5$ e o estado zerado, cada sequência começa sem contexto: depois de `"the "`, o modelo não sabe se é o primeiro `the` (seguido de `quick`) ou o segundo (seguido de `lazy`), e a perda não chega a zero. Levando o estado, o contexto anterior resolve a dúvida, e o texto é decorado. Com $T$ maior o efeito diminui, porque menos caracteres ficam perto do começo de uma sequência.

**Armadilhas comuns.**
- Zerar o estado a cada lote: o treino funciona, mas cada sequência começa sem memória, e o modelo aprende só o que cabe em $T$ caracteres (tabela acima).
- Levar o estado para a passada seguinte: o fim do fluxo $b$ não continua no começo dele. Zere no começo de cada passada.
- Levar o estado entre lotes embaralhados: sem lotes contíguos (C04), o estado levado adiante é de outro trecho do texto e vira ruído.
- Avaliar sem levar o estado: a validação também corre em pedaços (de 100 caracteres, em até 32 fluxos paralelos), e cada pedaço começa com o estado do anterior no mesmo fluxo. Zerar entre pedaços daria uma perda de validação pior que a real, e incomparável com o treino.
- $T$ grande demais: o gradiente volta mais passos e pode explodir ou sumir (C10); cada passo custa mais memória e tempo. O E05 compara $T$ = 25, 50 e 100.

**Onde no código:** `scripts/train.py` → `train_loop` (procure por `[C09]`): o estado volta a zero no começo de cada passada e `hidden = last_hidden` leva o estado de um lote para o seguinte. `evaluate_loss` faz o mesmo na validação, em até 32 fluxos contíguos (`iterate_eval_chunks`) avaliados em paralelo em pedaços de 100 caracteres (como os lotes do treino, C04), cada fluxo começando com o estado zerado.

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, cap. 10; Williams e Peng, *An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories* (1990), a origem do BPTT truncado; o gist `min-char-rnn.py` de Karpathy, que leva `hprev` de uma sequência para a seguinte e o zera ao voltar ao início do texto.

## C10 — Gradientes que explodem ou desaparecem

**Intuição.** No backward (C08), o gradiente que sai da perda do passo $t$ e volta até um estado $k$ passos antes atravessa $k$ vezes a mesma operação: multiplica pela derivada da tanh e por $W_{hh}^{\top}$. É como multiplicar um número por $0{,}5$ ou por $2$ cinquenta vezes seguidas: dá $10^{-15}$ ou $10^{15}$, quase nunca algo perto de 1. Se o produto encolhe, o gradiente **desaparece**: caracteres distantes não recebem sinal, e a rede não aprende a lembrar deles. Se cresce, o gradiente **explode**: um passo do otimizador joga os pesos longe e a perda salta ou vira `nan`.

**Fórmulas.** Com $h_t = \tanh(a_t)$ e $a_t = x_t W_{xh} + h_{t-1} W_{hh} + b_h$, um passo para trás é

$$\frac{\partial L}{\partial h_t}\, \text{diag}(1 - h_t^2)\, W_{hh}^{\top}$$

que é a parcela que o passo $t$ soma em $\partial L / \partial h_{t-1}$ (a outra vem da saída do próprio passo $t-1$). De $k$ passos de distância, o gradiente que sai de $h_t$ chega a $h_{t-k}$ multiplicado por

$$\text{diag}(1 - h_t^2)\, W_{hh}^{\top}\ \cdot\ \text{diag}(1 - h_{t-1}^2)\, W_{hh}^{\top}\ \cdots\ \text{diag}(1 - h_{t-k+1}^2)\, W_{hh}^{\top}$$

($k$ fatores, do passo mais recente para o mais antigo, da esquerda para a direita, na convenção de vetores-linha).

Como $0 < 1 - h^2 \le 1$, a tanh só encolhe. Quem decide é $W_{hh}$: se o raio espectral $\rho$ (maior autovalor em módulo) é menor que 1, a norma do produto cai como $\rho^k$ (desaparece com certeza); se é maior que 1, ela *pode* crescer como $\rho^k$ (Pascanu et al., 2013: $\rho > 1$ é necessário para explodir, mas não suficiente, porque a tanh saturada também encolhe).

**Exemplo numérico.** $V = 37$, $H = 128$, $W_{hh}$ de Glorot (seed 1) multiplicada por um fator $c$, 100 caracteres aleatórios a partir de $h_0 = 0$. Partindo de um gradiente de norma 1 em $h_{100}$, a norma depois de voltar $k$ passos:

| $c$ | raio de $W_{hh}$ | $\lvert h \rvert > 0{,}99$ | $k = 1$ | $k = 10$ | $k = 25$ | $k = 50$ | $k = 100$ |
|---|---|---|---|---|---|---|---|
| 0,5 | 0,51 | 0% | 0,49 | $9{,}0 \cdot 10^{-4}$ | $1{,}8 \cdot 10^{-8}$ | $6{,}5 \cdot 10^{-16}$ | $10^{-30}$ |
| 1 (Glorot) | 1,03 | 0% | 0,93 | 0,53 | 0,13 | 0,029 | 0,0026 |
| 2 | 2,05 | 6% | 1,3 | 6,0 | 81 | $9{,}2 \cdot 10^{3}$ | $7{,}5 \cdot 10^{7}$ |
| 4 | 4,11 | 45% | 1,4 | 50 | $4{,}6 \cdot 10^{4}$ | $8{,}6 \cdot 10^{8}$ | $10^{18}$ |

Com Glorot (C12) o gradiente ainda desaparece, mas devagar: chega a ~3% em 50 passos, o `seq_length` da base. Com $c = 4$, quase metade das unidades está saturada e mesmo assim o gradiente explode. É por isso que a inicialização mira raio ≈ 1, que o otimizador corta os picos (C11) e que o E05 mede se vale voltar 25, 50 ou 100 passos.

**Armadilhas comuns.**
- Achar que o clipping resolve o desaparecimento: o clipping (C11) só corta o que é grande demais; não aumenta o que é pequeno demais. A RNN simples continua sem aprender dependências longas, e é esse o problema que a LSTM resolve (fora do escopo).
- Confundir explosão com taxa de aprendizado alta: as duas dão perda que salta ou `nan`. Uma forma de separar é olhar a norma do gradiente antes do clipping; se ela varia em ordens de grandeza de um passo para outro, o problema é explosão.
- Medir só no começo do treino: o raio de $W_{hh}$ muda durante o treino. Uma rede que começa estável pode passar a explodir depois de alguns milhares de passos.
- Aumentar `seq_length` esperando memória mais longa: com o gradiente caindo a ~3% em 50 passos, os passos extras contribuem pouco para o aprendizado e custam tempo (C09).

**Onde no código:** `charrnn/rnn.py` → `BatchedRNN.backward` (procure por `[C10]`): a linha que multiplica o gradiente por $W_{hh}^{\top}$ a cada passo para trás. O remédio para a explosão está em `charrnn/optim.py` → `clip_gradients` (C11).

**Para aprofundar:** Pascanu, Mikolov e Bengio, *On the difficulty of training recurrent neural networks* (2013), seções 2 e 3; Goodfellow, Bengio e Courville, *Deep Learning*, seção 10.7 (o desafio das dependências de longo prazo).

## C11 — Clipping de gradiente

**Intuição.** Na RNN, o gradiente atravessa a mesma matriz `W_hh` uma vez por passo de tempo. Às vezes isso multiplica o gradiente até ele ficar enorme (ver C10), e um único passo gigante joga os pesos longe de tudo o que já foi aprendido: a perda dá um salto e pode virar `nan`. O clipping põe um teto: nenhum componente do gradiente passa de `clip` em valor absoluto. Gradientes normais não mudam; só os picos são cortados.

**Fórmulas.** Clipping por componente, que é o que o projeto usa (contrato `clip_gradients(grads, clip)`):

$$g_i \leftarrow \min(\max(g_i, -c), c)$$

A alternativa de Pascanu et al. (2013) é o clipping pela norma, que reduz o vetor inteiro quando ele passa do limite, mantendo a direção:

$$g \leftarrow g \cdot \frac{c}{\lVert g \rVert} \quad \text{se } \lVert g \rVert > c$$

**Exemplo numérico.** Com $g = [12;\ -0{,}5;\ 3]$ e $c = 5$:

| | Resultado | Direção |
|---|---|---|
| Por componente | $[5;\ -0{,}5;\ 3]$ | gira 17,1° em relação a $g$ |
| Pela norma ($\lVert g \rVert = 12{,}379$) | $[4{,}847;\ -0{,}202;\ 1{,}212]$ | a mesma de $g$ |

O clipping por componente é mais simples e é o que o `min-char-rnn.py` de Karpathy usa, mas muda a direção do passo quando um componente é cortado e os outros não.

Por que ele ainda importa com Adagrad e Adam, que já ignoram a escala do gradiente (C14)? Porque um pico entra na memória deles. No Adagrad com taxa 0,1, um passo com $g = 1$ anda 0,1. Se antes houve um único pico de $g = 1000$, a soma dos quadrados já começa em $10^6$ e o mesmo passo com $g = 1$ anda só 0,0001, e assim fica para o resto do treino. Com clipping em 5, o pico conta como 25 e o passo seguinte anda $0{,}1 / \sqrt{26} \approx 0{,}0196$.

**Armadilhas comuns.**
- Fazer clipping antes do gradcheck: a checagem numérica (C13) compara o gradiente exato com diferenças finitas; um gradiente cortado nunca vai bater. O clipping entra no `train.py`, entre `backward` e `update`, nunca dentro do `backward`.
- Achar que o clipping corrige um backward errado: ele esconde gradientes absurdos, inclusive os causados por bug. Se o clipping é ativado em quase todo passo, desconfie do backward ou da taxa de aprendizado.
- `clip` pequeno demais: se quase todo componente bate no teto, o gradiente vira praticamente só o sinal ($\pm c$) e o treino perde informação.
- Esquecer que é no lugar: `clip_gradients` altera os arrays de `grads`; se precisar do gradiente original (por exemplo, para registrar a norma antes do corte), calcule antes de chamar.

**Onde no código:** `charrnn/optim.py` → `clip_gradients` (procure por `[C11]`).

**Para aprofundar:** Pascanu, Mikolov e Bengio, *On the difficulty of training recurrent neural networks* (2013), seção 3.2; o gist `min-char-rnn.py` de Karpathy (`np.clip(dparam, -5, 5, out=dparam)`).

## C12 — Inicialização dos pesos (Xavier/Glorot)

**Intuição.** Antes do treino, os pesos precisam ser aleatórios (se todos fossem iguais, todas as unidades ocultas calculariam a mesma coisa e receberiam o mesmo gradiente para sempre) e do tamanho certo. Pesos grandes demais saturam a tanh: o estado fica cheio de $\pm 1$, a derivada $1 - h^2$ vira quase 0 e o gradiente não passa. Pesos pequenos demais encolhem o sinal a cada multiplicação, e a memória do passado some em poucos passos. A inicialização de Glorot escolhe a escala de cada matriz a partir das suas dimensões, para que a variância do sinal fique aproximadamente igual na ida (forward) e na volta (backward).

**Fórmulas.** Para uma matriz de forma $(n_{\text{entrada}}, n_{\text{saída}})$, o projeto usa a versão **uniforme** de Glorot e Bengio (2010):

$$W_{ij} \sim \mathcal{U}(-a, a), \qquad a = \sqrt{\frac{6}{n_{\text{entrada}} + n_{\text{saída}}}}, \qquad \text{Var}(W_{ij}) = \frac{a^2}{3} = \frac{2}{n_{\text{entrada}} + n_{\text{saída}}}$$

O raciocínio: numa camada linear $y = u W$ com entradas independentes de variância $v$, cada saída tem variância $n_{\text{entrada}} \cdot \text{Var}(W) \cdot v$. Para manter $v$ na ida, seria preciso $\text{Var}(W) = 1/n_{\text{entrada}}$; para manter a variância do gradiente na volta, $1/n_{\text{saída}}$. Glorot fica com a média harmônica dos dois, $2/(n_{\text{entrada}} + n_{\text{saída}})$. A versão normal, $\mathcal{N}(0,\ 2/(n_{\text{entrada}} + n_{\text{saída}}))$, tem a mesma variância; escolhemos a uniforme por ser a do artigo e por não ter valores extremos.

Os vieses começam em zero: a aleatoriedade dos pesos já quebra a simetria entre as unidades.

**Exemplo numérico.** Com $V = 37$ e $H = 128$:

| Matriz | Forma | $a$ | desvio $\sqrt{2/(n_e + n_s)}$ |
|---|---|---|---|
| $W_{xh}$ | $(37, 128)$ | 0,191 | 0,110 |
| $W_{hh}$ | $(128, 128)$ | 0,153 | 0,088 |
| $W_{hy}$ | $(128, 37)$ | 0,191 | 0,110 |

Na matriz quadrada $W_{hh}$, a variância é $1/H$, e então os autovalores ficam espalhados num disco de raio ≈ 1 (lei circular de matrizes aleatórias). Medido no $W_{hh}$ de `init_params(37, H, default_rng(1))`: o maior autovalor em módulo vale 1,027 para $H = 128$, 1,011 para $H = 256$ e 1,033 para $H = 512$. Um raio perto de 1 é o equilíbrio entre memória que some e memória que explode (C10).

Comparação de três escalas para $V = 37$, $H = 128$, rodando 500 caracteres aleatórios a partir de $h_0 = 0$ (seed 1):

| Inicialização dos pesos | perda inicial | desvio de $h$ | $\lvert h \rvert > 0{,}99$ | raio de $W_{hh}$ |
|---|---|---|---|---|
| $0{,}01 \cdot \mathcal{N}(0, 1)$, como em `min-char-rnn.py` | 3,611 | 0,010 | 0% | ≈ 0,11 |
| Glorot uniforme (nossa) | 3,662 | 0,264 | 0% | ≈ 1,03 |
| $\mathcal{N}(0, 1)$ | 22,9 | 0,963 | 81% | ≈ 11 |

Com $0{,}01$, a perda inicial é $\ln 37 = 3{,}611$ quase exata, mas o estado é minúsculo e $W_{hh}$ encolhe o passado ~9 vezes a cada passo. Com $\mathcal{N}(0, 1)$, a tanh satura e a rede começa muito confiante e errada. Glorot fica no meio: estado com desvio ≈ 0,26, nada saturado.

A perda inicial com Glorot fica um pouco acima de $\ln V$, e dá para prever quanto. Se os logits têm média ≈ 0 e desvio pequeno $\sigma$, uma expansão de segunda ordem de $\ln \sum_k e^{z_k}$ dá

$$\mathbb{E}[\ell] \approx \ln V + \frac{\sigma^2}{2} \cdot \frac{V - 1}{V}$$

Média de 20 seeds com $V = 37$, $H = 128$: $\sigma = 0{,}342$, excesso previsto 0,057, excesso medido 0,059 (perda 3,670 contra $\ln 37 = 3{,}611$). Com $V = 63$, $H = 256$: previsto 0,046, medido 0,042. O teste da fase 2 aceita uma diferença de até 0,15 nat (ver `tests/test_rnn.py`).

**Armadilhas comuns.**
- Usar a mesma escala para todas as matrizes: $W_{xh}$ e $W_{hh}$ têm dimensões diferentes, então têm limites diferentes (0,191 e 0,153 acima). Uma escala fixa como 0,01 esquece isso e encolhe tudo.
- Esquecer que a entrada é one-hot: Glorot supõe entradas densas, mas $x_t W_{xh}$ é uma única linha de $W_{xh}$, com desvio 0,110. No primeiro passo, $h_1 = \tanh(W_{xh}[x_1])$ tem desvio ≈ 0,11; o estado só chega a ≈ 0,26 porque $W_{hh}$, com raio ≈ 1, vai acumulando os caracteres anteriores.
- Seed diferente em cada classe: a `SingleRNN` e a `BatchedRNN` usam a mesma `init_params` com `np.random.default_rng(seed)`; com a mesma seed, começam com pesos idênticos, e é isso que o teste de equivalência Single × Batched compara. Sortear as matrizes em outra ordem muda todos os pesos.
- Inicializar $b_y$ com as frequências dos caracteres (o logaritmo da frequência de cada um) é uma alternativa válida, que faz a perda inicial cair para a entropia das frequências em vez de $\ln V$. Mas aí o critério "perda inicial ≈ ln(V)" da fase 2 deixa de valer.

**Onde no código:** `charrnn/rnn.py` → `glorot_uniform` e `init_params` (procure por `[C12]`).

**Para aprofundar:** Xavier Glorot e Yoshua Bengio, *Understanding the difficulty of training deep feedforward neural networks* (AISTATS 2010), seção 4.2.1 e a equação 16 ("inicialização normalizada"); Goodfellow, Bengio e Courville, *Deep Learning*, seção 8.4 (estratégias de inicialização).

## C13 — Checagem numérica de gradiente

**Intuição.** O backward (C08) é a parte mais fácil de errar e a mais difícil de perceber: um gradiente errado quase sempre ainda roda, e a perda às vezes até cai. A checagem numérica compara o gradiente analítico com a definição de derivada: mexe um peso um pouquinho para cima e para baixo, roda o forward e vê quanto a perda mudou. Se os dois concordam em todos os pesos, o backward está certo. É uma prova que não depende de nenhuma outra biblioteca.

**Fórmulas.** Diferença **centrada**, para cada componente $w$ de cada parâmetro:

$$\frac{\partial L}{\partial w} \approx \frac{L(w + \varepsilon) - L(w - \varepsilon)}{2\varepsilon}$$

Pela série de Taylor, o erro é $O(\varepsilon^2)$; na diferença para um lado só, $(L(w + \varepsilon) - L(w))/\varepsilon$, é $O(\varepsilon)$. Mas $\varepsilon$ pequeno demais também é ruim: $L(w + \varepsilon)$ e $L(w - \varepsilon)$ ficam tão parecidos que a subtração perde dígitos de ponto flutuante (o erro de arredondamento cresce como $10^{-16}/\varepsilon$). Em float64, $\varepsilon \approx 10^{-5}$ equilibra os dois.

Para comparar, usamos o erro relativo de cada parâmetro inteiro:

$$\text{erro} = \frac{\lVert g_{\text{analítico}} - g_{\text{numérico}} \rVert}{\lVert g_{\text{analítico}} \rVert + \lVert g_{\text{numérico}} \rVert}$$

O erro absoluto não serve: $10^{-6}$ é ótimo para um gradiente de tamanho 1 e péssimo para um de tamanho $10^{-6}$. O critério do projeto é erro < $10^{-5}$ em todos os parâmetros, nas duas classes.

**Exemplo numérico.** No exemplo da C08 (tudo escalar), o gradiente analítico de $W_{hh}$ é $-0{,}24863584$:

| $\varepsilon$ | centrada | um lado só |
|---|---|---|
| $10^{-1}$ | $-0{,}248409$ | $-0{,}244153$ |
| $10^{-3}$ | $-0{,}24863582$ | $-0{,}24859319$ |
| $10^{-5}$ | $-0{,}2486358433$ | $-0{,}2486354170$ |

Na `BatchedRNN` com $V = 5$, $H = 4$, $B = 2$, $T = 4$, o erro relativo em $W_{hh}$ conforme $\varepsilon$:

| $\varepsilon$ | $10^{-2}$ | $10^{-4}$ | $10^{-5}$ | $10^{-7}$ | $10^{-9}$ |
|---|---|---|---|---|---|
| centrada | $1{,}8 \cdot 10^{-5}$ | $1{,}8 \cdot 10^{-9}$ | $7{,}3 \cdot 10^{-11}$ | $1{,}0 \cdot 10^{-8}$ | $7{,}8 \cdot 10^{-7}$ |
| um lado só | $3{,}7 \cdot 10^{-3}$ | $3{,}7 \cdot 10^{-5}$ | $3{,}7 \cdot 10^{-6}$ | $4{,}1 \cdot 10^{-8}$ | $2{,}2 \cdot 10^{-6}$ |

O mínimo fica em $\varepsilon = 10^{-5}$ para a centrada; abaixo disso, o arredondamento domina. Com $\varepsilon = 10^{-5}$, os testes dão erros entre $4 \cdot 10^{-11}$ e $1{,}3 \cdot 10^{-10}$ em todos os parâmetros das duas classes, cinco ordens de grandeza abaixo do critério.

A checagem também precisa reprovar o que está errado. Dois erros que rodam sem erro de forma:

| backward com o erro | erro em $W_{hh}$ | erro em $W_{xh}$ |
|---|---|---|
| gradiente de $W_{hh}$ transposto (C08) | 0,46 | $9 \cdot 10^{-11}$ |
| `+=` no lugar de `np.add.at` com caractere repetido (C17) | $7 \cdot 10^{-11}$ | 0,34 |

O gradcheck aponta qual parâmetro está errado, e os outros continuam passando.

**Armadilhas comuns.**
- Checar com a rede grande: o custo é dois forwards por peso. Com $V = 65$ e $H = 512$ são ~330 mil pesos e ~660 mil forwards. Use $V$, $H$ e $T$ de um dígito; um erro de conta aparece em qualquer tamanho.
- Usar float32: o arredondamento sobe para ~$10^{-7}$ e nenhum $\varepsilon$ chega a $10^{-5}$ com folga. Tudo no projeto é float64.
- Deixar o peso alterado: perturbar e não restaurar contamina a checagem dos pesos seguintes. `numerical_gradient` volta cada peso ao valor original.
- Testar só com entradas sem repetição: o erro do `+=` com índices repetidos (C17) só aparece quando o mesmo caractere entra duas vezes no lote. Os testes repetem caracteres de propósito.
- Checar com clipping, dropout ou qualquer coisa que não seja a perda pura: o gradcheck compara a derivada da função que o forward calcula. Por isso o `backward` não faz clipping (C11).
- Unidades saturadas ($\lvert h \rvert \approx 1$): perto dos cantos da tanh a função muda de curvatura rápido e o erro sobe sem ser um bug. Pesos de Glorot (C12) e $h_{\text{prev}}$ em $[-0{,}5;\ 0{,}5]$ evitam isso.

**Onde no código:** `tests/test_gradcheck.py` → `numerical_gradient`, `relative_error` e `gradcheck` (procure por `[C13]`); as classes `TestSingleRNN` e `TestBatchedRNN` aplicam o critério, e `TestGradcheckCatchesBugs` mostra a checagem reprovando os dois erros.

**Para aprofundar:** Stanford CS231n, notas *Neural Networks Part 3*, seção "Gradient checks"; Goodfellow, Bengio e Courville, *Deep Learning*, seção 11.5 (estratégias de depuração).

## C14 — Otimizadores: SGD → Adagrad → Adam

**Intuição.** O backward diz para que lado cada peso deve ir; o otimizador decide o tamanho do passo.

- **SGD** dá o mesmo passo relativo para todos: taxa × gradiente. Gradiente 10 vezes maior, passo 10 vezes maior.
- **Adagrad** dá a cada número dos pesos a sua própria taxa, que encolhe conforme ele acumula gradiente. Isso ajuda nas linhas de `W_xh` dos caracteres raros (`q`, `;`, `(`): elas recebem gradiente poucas vezes e continuam com passos grandes, enquanto as linhas de `e` e do espaço, atualizadas o tempo todo, passam a dar passos pequenos.
- **Adam** junta duas ideias: uma média móvel do gradiente (momento, que suaviza a direção entre passos) e uma média móvel de $g^2$ (que, como no Adagrad, ajusta a escala), mas com memória que esquece o passado, então a taxa não encolhe para sempre.

**Fórmulas.** Para cada parâmetro $\theta$ com gradiente $g$, taxa $\eta$ e $\epsilon = 10^{-8}$ (só evita divisão por zero), com operações componente a componente:

SGD:
$$\theta \leftarrow \theta - \eta\, g$$

Adagrad:
$$G \leftarrow G + g^2, \qquad \theta \leftarrow \theta - \eta\, \frac{g}{\sqrt{G} + \epsilon}$$

Adam, no passo $t$ (começando em 1), com $\beta_1 = 0{,}9$ e $\beta_2 = 0{,}999$:
$$m \leftarrow \beta_1 m + (1 - \beta_1)\, g, \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2$$
$$\hat m = \frac{m}{1 - \beta_1^t}, \qquad \hat v = \frac{v}{1 - \beta_2^t}, \qquad \theta \leftarrow \theta - \eta\, \frac{\hat m}{\sqrt{\hat v} + \epsilon}$$

$m$ e $v$ começam em zero, então nos primeiros passos as duas médias ficam pequenas demais, e por fatores diferentes: no passo 1, $m = 0{,}1\,g$ e $\sqrt{v} = \sqrt{0{,}001}\,|g| \approx 0{,}032\,|g|$. Sem a correção de viés, o primeiro passo teria tamanho $0{,}1 / 0{,}032 \approx 3{,}2\,\eta$ em vez de $\eta$. Com gradiente constante, esse excesso chega a $6{,}5\,\eta$ no passo 10 e só some depois de alguns milhares de passos. Dividir cada média pelo seu fator ($1 - \beta_1^t$ e $1 - \beta_2^t$) corrige as duas.

**Exemplo numérico.** Tamanho dos 4 primeiros passos de um único peso, com gradiente constante, nas taxas do plano (0,1 para SGD e Adagrad, 0,002 para Adam):

| Gradiente | Otimizador | Passo 1 | Passo 2 | Passo 3 | Passo 4 |
|---|---|---|---|---|---|
| $g = 1$ | SGD | 0,1 | 0,1 | 0,1 | 0,1 |
| | Adagrad | 0,1 | 0,0707 | 0,0577 | 0,05 |
| | Adam | 0,002 | 0,002 | 0,002 | 0,002 |
| $g = 10$ | SGD | 1,0 | 1,0 | 1,0 | 1,0 |
| | Adagrad | 0,1 | 0,0707 | 0,0577 | 0,05 |
| | Adam | 0,002 | 0,002 | 0,002 | 0,002 |

Três coisas aparecem na tabela:
- só o SGD depende da escala do gradiente;
- no Adagrad, o passo $t$ é $\eta / \sqrt{t}$ quando o gradiente é constante: encolhe sempre;
- no Adam, com gradiente constante, $\hat m = g$ e $\hat v = g^2$, então todo passo tem tamanho $\eta$.

Um caso com gradiente que muda de sinal (o teste `TestAdam.test_two_steps_by_hand`): com $\eta = 0{,}002$, $g_1 = 2$ e $g_2 = -1$, o peso vai de 0 para $-0{,}002$ e depois para $-0{,}0025327$. O segundo gradiente aponta para o outro lado, mas o momento ainda carrega o primeiro, e o peso continua andando no mesmo sentido, só que mais devagar.

**Armadilhas comuns.**
- Usar a mesma taxa para todos: 0,1 é razoável no Adagrad e desastroso no Adam, cujo passo já tem tamanho próximo de $\eta$ em cada componente. As taxas iniciais do plano são 0,1 (Adagrad) e 0,002 (Adam).
- Adagrad que para de aprender: $G$ só cresce, então em treinos longos os passos ficam minúsculos e a perda estaciona. Não é bug; é o motivo de o Adam usar médias que esquecem.
- Esquecer a correção de viés no Adam: os primeiros passos saem de 3 a 6 vezes maiores que $\eta$, justamente quando os pesos ainda são aleatórios e os gradientes são grandes.
- Criar um otimizador novo no meio do treino: o estado ($G$ no Adagrad; $m$, $v$ e o contador de passos no Adam) recomeça do zero. O otimizador deve ser criado uma vez, antes do loop. O checkpoint do plano guarda só os pesos, então retomar um treino de um checkpoint também recomeça esse estado.
- Trocar o array em vez de alterá-lo: `params[name] = params[name] - passo` cria um array novo, e quem guardou referência ao antigo não vê a mudança. O código usa `param -= ...`, que altera no lugar.

**Onde no código:** `charrnn/optim.py` → `SGD.update`, `Adagrad.update` e `Adam.update` (procure por `[C14]`).

**Para aprofundar:** Duchi, Hazan e Singer, *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization* (2011); Kingma e Ba, *Adam: A Method for Stochastic Optimization* (2014), algoritmo 1 e seção 3 (correção de viés).

## C15 — Overfitting e curva de validação

**Intuição.** A perda de treino mede o quanto o modelo se ajustou ao texto que ele viu; a de validação, o quanto ele acerta num texto que nunca viu (C03). No começo as duas caem juntas. Se o modelo tem capacidade de sobra para o texto, a de treino continua caindo enquanto a de validação para e começa a subir: ele passou a decorar detalhes do treino que não valem para outro texto. Isso é overfitting. Por isso o `train.py` guarda o modelo do ponto de **menor perda de validação**, não o do fim do treino, e os experimentos comparam configurações pela validação.

**Fórmulas.** A distância entre as duas curvas é a lacuna de generalização:

$$\text{lacuna} = L_{\text{val}} - L_{\text{treino}}$$

O melhor checkpoint é o do passo

$$s^\star = \arg\min_s L_{\text{val}}(s)$$

entre as avaliações feitas a cada `eval_every` passos. Isso é a ideia da parada antecipada (*early stopping*): em vez de parar o treino, ele continua até o limite de tempo, mas o modelo guardado é o de $s^\star$.

**Exemplo numérico.** No texto minúsculo da C09 (324 caracteres de treino, 36 de validação), com $H = 64$, $T = 25$, Adam 0,01 e avaliação a cada 200 passos:

| Passo | Treino (nats) | Validação (nats) |
|---|---|---|
| 200 | 0,190 | 0,229 |
| 400 | 0,002 | 0,233 |
| 800 | 0,000 | 0,240 |
| 1500 | 0,000 | 0,247 |

A coluna de treino é a `train_loss` do log, a média dos passos desde a linha anterior: o 0,190 do passo 200 inclui os primeiros passos, de perda alta (é a armadilha da coluna `train_loss` descrita abaixo).

O modelo decora o treino por volta do passo 100 (com avaliação a cada 50 passos, a perda de treino média dos passos 51–100 já é 0,011), e a validação piora a partir daí: o melhor checkpoint desta tabela é o do passo 200, com 0,229 nats (0,330 bpc); avaliando a cada 50 passos, seria o do passo 100, com 0,225 nats (armadilha "Avaliar com pouca frequência", abaixo). Aqui a validação é só o fim do mesmo texto repetido, por isso fica tão baixa; num texto de verdade a lacuna é maior. Com o TinyStories inteiro (~17 milhões de caracteres de treino) e ~35 passadas pelo treino em 2 h (Configuração base), o overfitting deve ser pequeno; com `--train-chars` pequeno no E03, ele deve aparecer.

**Armadilhas comuns.**
- Escolher o modelo pela perda de treino: ela quase sempre continua caindo e premia o modelo que mais decorou.
- Comparar a perda de treino de um run com a de validação de outro: as duas medem coisas diferentes. Compare validação com validação, no mesmo texto (por isso a validação é fixa, C03).
- Ler a coluna `train_loss` do log como se fosse do fim da janela: ela é a média dos passos desde a linha anterior, com o modelo mudando no caminho; a `val_loss` é medida no fim da janela. No começo do treino, isso deixa a de treino acima da de validação sem ser um erro.
- Ruído do trecho de avaliação: a validação periódica usa só os primeiros `eval_chars` caracteres (200 mil na base). Diferenças muito pequenas entre duas avaliações podem ser ruído desse trecho; a validação inteira roda uma vez no fim, com o `evaluate.py`.
- Avaliar com pouca frequência: se `eval_every` for grande, o melhor ponto pode cair entre duas avaliações e o checkpoint guardado ser pior que o melhor modelo que existiu.

**Onde no código:** `scripts/train.py` → `train_loop`, função interna `log_evaluation` (procure por `[C15]`), que mede a validação, escreve o log e chama o gancho que salva `best.npz` quando a perda de validação melhora.

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 5.2 (capacidade, overfitting e underfitting) e seção 7.8 (parada antecipada).

## C16 — Amostragem com temperatura

**Intuição.** Depois de treinado, o modelo dá, a cada passo, uma distribuição de probabilidade para o próximo caractere. Para gerar texto, sorteamos um caractere dessa distribuição, damos esse caractere de volta como entrada e repetimos. A temperatura é um botão que deforma a distribuição antes do sorteio. Com temperatura baixa, o caractere mais provável fica ainda mais provável, e o texto sai seguro e repetitivo. Com temperatura alta, as probabilidades se aproximam umas das outras, e o texto sai variado e cheio de erros. Com temperatura 1, o sorteio segue exatamente o que o modelo aprendeu.

**Fórmulas.** Com os logits $z$ do passo e a temperatura $\tau > 0$:

$$p_i(\tau) = \frac{e^{z_i/\tau}}{\sum_k e^{z_k/\tau}}$$

- $\tau = 1$: a softmax normal, a distribuição do modelo.
- $\tau \to 0$: toda a probabilidade vai para o maior logit (o argmax).
- $\tau \to \infty$: todos os logits viram 0, e a distribuição fica uniforme.

Dividir por $\tau$ não muda a ordem dos caracteres, só o quanto o primeiro se destaca. Em termos das probabilidades, $p_i(\tau) \propto p_i^{1/\tau}$. Com $\tau = 0{,}5$, por exemplo, cada probabilidade é elevada ao quadrado e depois tudo é normalizado.

O texto anterior (o `prime`) passa pelo modelo como no treino, um caractere por vez: ele só serve para montar o estado oculto. O primeiro sorteio usa os logits do último caractere do prime. Sem prime, a geração começa depois de um `\n`, como no começo de uma história.

**Exemplo numérico.** Logits $z = [2;\ 1;\ 0]$:

| $\tau$ | $p$ | entropia (bits) |
|---|---|---|
| 0,25 | $[0{,}982;\ 0{,}018;\ 0{,}000]$ | 0,13 |
| 0,5 | $[0{,}867;\ 0{,}117;\ 0{,}016]$ | 0,64 |
| 1 | $[0{,}665;\ 0{,}245;\ 0{,}090]$ | 1,20 |
| 2 | $[0{,}506;\ 0{,}307;\ 0{,}186]$ | 1,47 |
| 10 | $[0{,}367;\ 0{,}332;\ 0{,}301]$ | 1,58 (o máximo é $\log_2 3 = 1{,}58$) |

Com um modelo de verdade: uma `SingleRNN` com $H = 128$ treinada 20 mil passos no names.txt (1 milhão de caracteres, ~30 s), gerando 5 mil caracteres com a seed 1:

| $\tau$ | nomes gerados | já existem no treino | distintos | comprimento médio |
|---|---|---|---|---|
| 0,5 | 772 | 58% | 55% | 5,5 |
| 1,0 | 734 | 12% | 100% | 5,8 |
| 1,5 | 661 | 2% | 100% | 6,5 |

Com $\tau = 0{,}5$ o modelo repete nomes que já viu (`koni`, `kenshe`, `kellin`), e quase metade dos nomes gerados se repete. Com $\tau = 1{,}5$ surgem nomes que ninguém daria (`keisekytikc`, `raxop`). $\tau = 1$ fica no meio: nomes novos e plausíveis (`kamytie`, `kheran`). O E08 faz a mesma comparação no modelo final.

**Armadilhas comuns.**
- Pegar sempre o mais provável (argmax, ou $\tau \to 0$): o texto cai num laço, porque o mesmo contexto leva sempre ao mesmo próximo caractere. Sortear é o que dá variedade.
- Dividir as **probabilidades** por $\tau$ em vez dos logits: dividir todas por um mesmo número e normalizar de novo não muda nada.
- Usar $\tau = 0$: dá divisão por zero. A função recusa $\tau \le 0$.
- Esquecer o estado oculto entre os passos: cada caractere precisa do $h$ que saiu do anterior, como no treino. Zerar $h$ a cada passo gera texto que só depende do último caractere.
- Ler a qualidade do modelo pelas amostras com $\tau < 1$: elas parecem melhores do que o modelo é, porque escondem as escolhas pouco prováveis. Para comparar modelos, use o bpc na validação (C07); as amostras com $\tau = 1$ são as que mostram o modelo como ele é.
- Sortear sem seed: o mesmo modelo dá um texto diferente a cada vez, e nenhuma amostra do relatório pode ser reproduzida. O `train.py` usa a seed do run mais o passo.

**Onde no código:** `charrnn/sampling.py` → `apply_temperature` e `sample` (procure por `[C16]`).

**Para aprofundar:** Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015), seção sobre temperatura; Karpathy, gist `min-char-rnn.py` (função `sample`, sem temperatura); Hinton, Vinyals e Dean, *Distilling the Knowledge in a Neural Network* (2015), seção 2, onde a mesma softmax com temperatura aparece com outra finalidade.

## C17 — Mini-batches: o que muda nas formas das matrizes

**Intuição.** A `SingleRNN` processa uma sequência por vez: a cada passo, um vetor $h$ de forma $(H,)$ vezes a matriz $W_{hh}$. Com lotes, $B$ sequências independentes andam juntas: os $B$ estados viram as linhas de uma matriz $(B, H)$, e o mesmo produto $(B, H) \cdot (H, H)$ faz os $B$ passos de uma vez. As fórmulas não mudam (é a convenção de vetores-linha que permite isso: cada linha é um exemplo). O que muda é a velocidade: um produto de matrizes grande aproveita muito melhor a CPU que $B$ produtos pequenos.

**Fórmulas.** As mesmas da C05 e da C08, com uma linha por sequência do lote:

| Grandeza | `SingleRNN` | `BatchedRNN` |
|---|---|---|
| entradas, alvos | $(T,)$ | $(B, T)$ |
| $x_t W_{xh}$ (linha de $W_{xh}$ pelo índice) | $(H,)$ | $(B, H)$ |
| $h_t$ | $(H,)$ | $(B, H)$ |
| logits, probabilidades | $(T, V)$ | $(B, T, V)$ |
| perda | média de $T$ termos | média de $B \cdot T$ termos |
| $\delta z = (p - y)/N$ | $N = T$ | $N = B \cdot T$ |

Os pesos e os gradientes têm a mesma forma nas duas classes. A soma sobre o tempo que a `SingleRNN` faz com `+=` a cada passo vira, na `BatchedRNN`, uma soma sobre o lote **e** o tempo, que é um produto de matrizes com as $B \cdot T$ linhas empilhadas:

$$\frac{\partial L}{\partial W_{hy}} = \sum_{b,t} h_{b,t}^{\top}\, \delta z_{b,t} = H_{\text{emp}}^{\top}\, \delta Z_{\text{emp}}, \qquad H_{\text{emp}}\ (B T, H),\ \ \delta Z_{\text{emp}}\ (B T, V)$$

e o mesmo para $W_{hh}$ (com os $h_{t-1}$) e para os vieses (soma das linhas). Como a perda é a média sobre $B \cdot T$ caracteres, o gradiente do lote é a **média** dos gradientes de cada linha, e não a soma: dobrar $B$ não dobra o passo do otimizador.

Só o laço no tempo continua: $h_t$ depende de $h_{t-1}$. A camada de saída não depende do passo anterior, então a `BatchedRNN` calcula os logits de todos os passos num produto só, $(B, T, H) \cdot (H, V)$, depois do laço.

**Exemplo numérico.** Base do projeto: $B = 32$, $T = 50$, $V = 65$, $H = 512$. Por passo de treino, o forward faz 50 produtos $(32, 512) \cdot (512, 512)$ e um $(1600, 512) \cdot (512, 65)$; o backward, os mesmos ao contrário, mais os produtos $(512, 1600) \cdot (1600, 512)$ de $W_{hh}$ e $(512, 1600) \cdot (1600, 65)$ de $W_{hy}$.

Velocidade de forward + backward, medida no MacBook Air M4 (caracteres por segundo, $V = 65$, $T = 50$, 3 s por configuração):

| $H$ | `SingleRNN` | `BatchedRNN` $B = 1$ | $B = 32$ | $B = 128$ |
|---|---|---|---|---|
| 128 | 31 mil | 96 mil | 415 mil | 410 mil |
| 512 | 5,4 mil | 36 mil | 84 mil | 85 mil |

Já com $B = 1$ a `BatchedRNN` é 3 a 7 vezes mais rápida que a `SingleRNN`, porque faz a camada de saída e os gradientes de $W_{hh}$ e $W_{hy}$ em produtos grandes em vez de um produto externo por passo. Com $B = 32$ o ganho chega a 13–16 vezes. De 32 para 128 quase não muda: a CPU já está ocupada. Essas medidas são preliminares; o E01 as refaz com mais tempo e o E07 vê se o lote maior aprende melhor por caractere.

**Armadilhas comuns.**
- `grads["W_xh"][inputs] += d` com índices repetidos: o NumPy faz a leitura, a soma e a escrita de uma vez, e um índice que aparece duas vezes recebe só uma das contribuições. No lote, o mesmo caractere aparece muitas vezes (espaço, `e`). É preciso `np.add.at(grads["W_xh"], inputs.reshape(-1), d)`, que soma de verdade. Só o gradcheck (C13) pega esse erro.
- Somar em vez de tirar a média: dividir por $T$ e esquecer o $B$ deixa o gradiente $B$ vezes maior, e a taxa de aprendizado da base deixa de servir.
- Misturar os eixos: $(B, T)$ e $(T, B)$ dão o mesmo número de elementos, e um `reshape` errado embaralha as sequências sem erro de forma. Aqui o lote é sempre o primeiro eixo, como em `iterate_batches`.
- Esperar que as linhas conversem: cada linha é uma sequência independente, com seu próprio estado. Elas só se juntam na perda média e nos gradientes. Um lote não é uma sequência mais longa.
- Esquecer o estado na troca de tamanho do lote: o estado levado adiante (C09) tem forma $(B, H)$, com o $B$ do treino. A validação usa outro número de linhas ($S$ fluxos, até 32, em pedaços de 100 caracteres; ver `iterate_eval_chunks`), então o avaliador cria o seu próprio estado $(S, H)$ em vez de reaproveitar o do treino.

**Onde no código:** `charrnn/rnn.py` → `BatchedRNN.step`, `BatchedRNN.forward` e `BatchedRNN.backward` (procure por `[C17]`). Os testes `tests/test_batched_rnn.py` conferem que cada linha do lote é uma `SingleRNN` e que o gradiente do lote é a média das linhas.

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 8.1.3 (algoritmos com mini-batches); documentação do NumPy sobre `numpy.ufunc.at` (por que a indexação com `+=` não acumula índices repetidos).
