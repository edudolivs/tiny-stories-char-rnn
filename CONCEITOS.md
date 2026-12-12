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
