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

Caractere ou palavra? Nos nossos textos limpos:

| Dataset | Símbolos (caracteres) | Palavras distintas |
|---|---|---|
| names | 27 | 29.494 (cada nome conta como palavra) |
| alice | 39 | 2.678 |
| tinystories (3 MB) | 37 | 7.174 |

Por caractere, a saída tem cerca de 40 classes em vez de milhares, e o modelo consegue escrever palavras que nunca viu. O preço é que as sequências ficam umas 5 vezes mais longas e o modelo precisa aprender a soletrar antes de aprender a formar frases.

**Armadilhas comuns.**
- Esquecer o deslocamento: se o alvo for o próprio caractere da entrada, a perda vai a zero e o modelo não aprende nada útil.
- Achar que a limpeza não muda o problema: ao passar tudo para minúsculas e descartar símbolos raros, o modelo nunca vai gerar maiúsculas nem dígitos (a menos que se use `--keep-digits`). Em troca, cada classe tem mais exemplos.
- Comparar perdas de datasets diferentes sem olhar o vocabulário: um modelo que chuta uniformemente tem perda $\ln V$, que é 3,30 no names ($V = 27$) e 3,66 no alice ($V = 39$). Ver C07.

**Onde no código:** `charrnn/text.py` → classe `Vocabulary` (procure por `[C01]`). A limpeza que define os símbolos está em `clean_text`, no mesmo arquivo.

**Para aprofundar:** Andrej Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015), e o gist `min-char-rnn.py`.

## C02 — Vocabulário, índices e one-hot

**Intuição.** A rede só faz contas com números. O vocabulário é a lista dos caracteres que aparecem no texto, em ordem fixa; a posição de cada caractere na lista é o seu índice. `encode` troca caracteres por índices, `decode` faz o caminho inverso. Para entrar nas contas da RNN, o índice vira um vetor one-hot: tamanho $V$, com 1 na posição do caractere e 0 no resto.

**Fórmulas.** Com vocabulário $c_0, c_1, \dots, c_{V-1}$, o caractere $c_i$ vira o vetor $x \in \mathbb{R}^V$ com $x_j = 1$ se $j = i$ e $x_j = 0$ caso contrário. Na convenção de vetores-linha do projeto, a entrada da recorrência é

$$x_t W_{xh} = (W_{xh})_{i,:}$$

isto é, multiplicar um one-hot por $W_{xh}$ (forma $(V, H)$) apenas seleciona a linha $i$ da matriz. Cada caractere tem a sua linha de $H$ números, que o treino ajusta.

**Exemplo numérico.** O vocabulário do alice tem 39 símbolos, em ordem: `\n`, espaço, `! " ' ( ) , - . : ; ?` (índices 0 a 12) e depois `a` a `z` (índices 13 a 38). Então:

- `encode("hat")` = `[20, 13, 32]` (`h` é a 8ª letra: 13 + 7 = 20).
- `decode([20, 13, 32])` = `"hat"`.

Com um vocabulário de 4 símbolos e $H = 3$:

$$\text{one\_hot}(1) = [0, 1, 0, 0], \qquad W_{xh} = \begin{bmatrix} 0 & 1 & 2 \\ 3 & 4 & 5 \\ 6 & 7 & 8 \\ 9 & 10 & 11 \end{bmatrix}, \qquad [0, 1, 0, 0]\, W_{xh} = [3, 4, 5]$$

Num lote com forma $(B, T)$, `one_hot` devolve $(B, T, V)$: um vetor para cada caractere de cada sequência.

**Armadilhas comuns.**
- Ordem do vocabulário que muda entre execuções: iterar sobre um `set` de strings não dá sempre a mesma ordem (o hash de strings é aleatório a cada execução do Python). Por isso o vocabulário é `sorted`, e o checkpoint precisa guardar a lista de caracteres junto com os pesos; sem ela, os índices gerados não voltam para as letras certas.
- Caractere que não está no vocabulário: se o vocabulário for montado só com parte do texto, a validação ou o `--prime` da geração podem ter um caractere que não está nele. `encode` levanta `ValueError` com o caractere em vez de seguir em silêncio. Monte o vocabulário com o texto inteiro, antes de dividir treino e validação.
- Memória do one-hot: um lote de 32 × 50 com $V = 37$ ocupa 462 KiB em float64, quase todo de zeros. Funciona para o nosso tamanho, mas indexar `W_xh[indices]` dá o mesmo resultado sem montar os vetores.

**Onde no código:** `charrnn/text.py` → `Vocabulary.__init__`, `Vocabulary.encode`, `Vocabulary.decode` e `one_hot` (procure por `[C02]`).

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 6.2.2.3 (unidades softmax para distribuições sobre $V$ classes) e cap. 10; o gist `min-char-rnn.py` de Karpathy monta o mesmo vocabulário com `char_to_ix` e `ix_to_char`.

## C03 — Treino/validação e por que separar

**Intuição.** A perda no texto de treino mede o quanto o modelo se ajustou àquele texto, não o quanto ele aprendeu inglês. Uma rede grande o bastante decora o treino e leva a perda perto de zero, mas continua ruim em frases que nunca viu. Por isso guardamos um pedaço do texto que o treino nunca toca, a validação, e medimos a perda nele. É esse número que escolhe o melhor checkpoint e compara configurações (C15).

No projeto, a validação é a **cauda fixa** do texto: os últimos 10%, num bloco contíguo, separados **antes** de qualquer outro corte. O `train --train-chars N` corta só o treino, depois da divisão. Assim, dois runs no mesmo dataset com `--train-chars` 1M e 3M (experimento E03) são avaliados exatamente nos mesmos caracteres, e a diferença de perda vem do treino, não de uma validação diferente. Se o texto fosse cortado antes (por exemplo com `prepare_data --max-chars`), os últimos 10% seriam outro trecho e as perdas deixariam de ser comparáveis.

**Fórmulas.** Com o texto codificado $x_0, x_1, \dots, x_{N-1}$ e a fração $f$ (padrão 0,1):

$$N_{val} = \operatorname{round}(f \cdot N), \qquad \text{treino} = x_{0} \dots x_{N - N_{val} - 1}, \qquad \text{validação} = x_{N - N_{val}} \dots x_{N-1}$$

As duas partes juntas são o texto inteiro, sem repetir nem perder caracteres. O arredondamento evita surpresas de ponto flutuante: $0{,}29 \times 100$ dá $28{,}999\ldots$ no computador, e `int` daria 28 em vez de 29.

**Exemplo numérico.** Com o texto `"once upon a time there was a cat."` ($N = 33$) e $f = 0{,}1$: $N_{val} = \operatorname{round}(3{,}3) = 3$. O treino são os 30 primeiros caracteres, `"once upon a time there was a c"`, e a validação é `"at."`.

Em escala real, o alice tem ~145 mil caracteres: ~130,5 mil de treino e ~14,5 mil de validação. O arquivo de validação do TinyStories tem ~19 milhões: ~1,9 milhão ficam na validação, e por isso a avaliação periódica usa só os primeiros `--eval-chars` (200 mil) dela.

Um detalhe da fronteira: o último caractere do treino (`c`) teria como alvo o primeiro da validação (`a`). Esse par não é usado por nenhum dos dois lados. Perde-se um exemplo em dezenas de milhares, em troca de nenhum caractere da validação aparecer no treino, nem como alvo.

**Armadilhas comuns.**
- Vazamento ao embaralhar trechos sobrepostos: se o texto for cortado em janelas que se sobrepõem (`"once up"`, `"nce upo"`, `"ce upon"`…) e as janelas forem sorteadas entre treino e validação, quase todo caractere da validação também está numa janela de treino. A perda de validação fica otimista e para de detectar overfitting. Um bloco contíguo só tem uma fronteira, e ela não vaza (ver o detalhe acima).
- Cauda que não representa o texto: se o arquivo estiver ordenado (nomes em ordem alfabética ou por popularidade, capítulos que mudam de assunto), os últimos 10% podem ser diferentes do resto, e a perda de validação fica mais alta sem que o modelo esteja pior. Vale olhar o começo e o fim do arquivo antes de confiar no número.
- Vocabulário montado só com o treino: um caractere que só aparece na validação faz o `encode` falhar. Monte o vocabulário com o texto inteiro e só depois divida (C02).
- Usar a validação para decidir tudo e depois apresentar a perda dela como a perda "em texto novo": de tanto escolher hiperparâmetros por ela, a validação também é um pouco ajustada. Para um número realmente independente seria preciso um terceiro conjunto, de teste.

**Onde no código:** `charrnn/batches.py` → `train_val_split` (procure por `[C03]`).

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, seção 5.3 (hiperparâmetros e conjuntos de validação).

## C04 — Sequências truncadas e lotes contíguos

**Intuição.** Não dá para fazer forward e backward no texto inteiro de uma vez: o BPTT (C08) guarda os estados de todos os passos, e o alice tem ~130 mil caracteres de treino. Então o texto é cortado em sequências de $T$ caracteres (`seq_length`) e cada sequência é um passo de treino. O gradiente só volta $T$ passos, mas o estado oculto pode ir mais longe: o estado final de uma sequência vira o estado inicial da seguinte (C09). Para isso funcionar, a sequência seguinte tem que **continuar** o texto exatamente de onde a anterior parou.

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

Em escala real, com o treino do alice (~130,5 mil caracteres), $B = 32$ e $T = 50$: cada fluxo tem ~4 mil caracteres, uma passada tem $K = 81$ lotes, e sobram ~900 caracteres no fim (0,7%). Com o TinyStories inteiro (~17 milhões de treino), são ~10,7 mil lotes por passada.

**Armadilhas comuns.**
- Embaralhar os lotes: é comum em outras redes, mas aqui quebra a continuidade, e o estado levado adiante passa a ser ruído.
- Esquecer o caractere extra do alvo: montar `targets` com `x[1:]` sem descontar 1 de $N$ faz os dois arrays terem tamanhos diferentes ou o último alvo sair do texto.
- Levar o estado de uma passada para a seguinte: no fim de uma passada, a linha $b$ volta ao começo do fluxo $b$, que não continua o fim dele. O mais simples é zerar o estado no começo de cada passada, como o `min-char-rnn.py` faz ao voltar ao início do texto.
- Lote grande demais para o texto: com $B$ fluxos, cada um tem só $N/B$ caracteres. Com texto pequeno e $B \cdot T$ grande, há poucos lotes por passada e o resto descartado pesa mais. Se o texto não der nem um lote ($N < B \cdot T + 1$), `iterate_batches` levanta `ValueError` em vez de não gerar nada.
- Com `batch_size=1` (`SingleRNN`), os lotes ainda têm forma $(1, T)$: o chamador usa a linha 0, de forma $(T,)$.

**Onde no código:** `charrnn/batches.py` → `split_into_streams` (monta os fluxos) e `iterate_batches` (corta os lotes); procure por `[C04]`. `num_batches` dá $K$.

**Para aprofundar:** Goodfellow, Bengio e Courville, *Deep Learning*, cap. 10; o gist `min-char-rnn.py` de Karpathy faz o mesmo com um fluxo só ($B = 1$): anda pelo texto de `seq_length` em `seq_length` e leva `hprev` de uma sequência para a seguinte.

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
