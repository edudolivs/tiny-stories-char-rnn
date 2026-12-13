# Roteiro da apresentação: Char-RNN do zero

Roteiro para apresentar o [apresentacao.html](apresentacao.html) (18 slides) na disciplina de Inteligência Artificial (UFPB/CI, 2026.2, Prof. Lucídio Cabral), Projeto II, tema **Redes Neurais**.

O enunciado pede de 15 a 20 minutos com três coisas: **descrição clara do problema** (slides 2 e 3), **exemplos ilustrados de execução** (slides 2, 15 e 16, que usam o modelo de verdade) e **comparação dos resultados com vantagens e limitações** (slides 9 a 14 e 17).

Para cada slide, o roteiro traz:

- **O que aparece:** o que está na tela e o que é interativo.
- **O assunto:** a explicação completa do conceito, para quem apresenta estudar antes. Não é para ler em voz alta.
- **No código:** onde o conceito está implementado. Os marcadores `[Cxx]` ligam o código à seção de mesmo nome no [CONCEITOS.md](CONCEITOS.md).
- **Fala de exemplo:** uma versão possível do que dizer, no tempo indicado.
- **Se perguntarem:** perguntas prováveis com a resposta curta.

## Antes de apresentar

- **Internet:** as fontes vêm do Google Fonts. Sem internet, a apresentação funciona, mas com fontes substitutas.
- **Navegação:** setas, espaço ou roda do mouse. Para pular para um slide, acrescente `#número` no endereço (por exemplo, `apresentacao.html#10`).
- **Cuidado com a tecla E:** ela liga o modo de edição. Se apertar sem querer, aperte E de novo.
- **Slides interativos:** no 2, clique nos prefixos; no 15, nas temperaturas; no 16, passe o mouse ou clique nas letras. Treine esses cliques antes.
- **Modelo final no repositório:** se sobrar tempo ou alguém pedir, dá para gerar texto ao vivo:

```bash
python -m scripts.generate runs/E09-final-s1 --prime "Once upon a time" --temperature 0.8 --length 300
```

## Tempo e divisão das falas

A divisão abaixo é uma sugestão. Segue a regra do projeto, em que cada pessoa apresenta os módulos que escreveu (seção "Divisão do trabalho" do [CLAUDE.md](CLAUDE.md)): a Nicole escreveu vocabulário, otimizadores, gradcheck e amostragem; o Eduardo, a `SingleRNN`, a perda, o loop de treino e os experimentos.

| # | Slide | Tempo | Quem |
|---|---|---|---|
| 1 | Capa | 0:30 | Eduardo |
| 2 | O problema: prever a próxima letra | 1:15 | Nicole |
| 3 | O projeto: tudo à mão, numa CPU | 0:45 | Nicole |
| 4 | Da aula ao projeto | 1:15 | Nicole |
| 5 | O modelo: a RNN por dentro | 1:30 | Eduardo |
| 6 | Como medir: perda e bits por caractere | 1:00 | Eduardo |
| 7 | Treino: BPTT, clipping e Adam | 1:15 | Eduardo |
| 8 | Validação: o gradcheck | 1:15 | Nicole |
| 9 | Experimentos: o protocolo | 0:45 | Eduardo |
| 10 | E06: otimizador e taxa | 1:15 | Eduardo |
| 11 | E04: tamanho da rede | 1:00 | Eduardo |
| 12 | E03: tamanho do texto | 0:50 | Eduardo |
| 13 | E02, E05, E07 | 1:00 | Eduardo |
| 14 | E09: modelo final | 1:00 | Eduardo |
| 15 | Demonstração: temperatura | 1:30 | Nicole |
| 16 | Demonstração: o que a rede esperava | 1:00 | Nicole |
| 17 | Vantagens e limitações | 1:00 | Nicole |
| 18 | Conclusão | 0:45 | Eduardo |
| | **Total** | **~19 min** | |

Se o tempo apertar, encurte os slides 3, 9 e 13: o conteúdo deles aparece também em outros slides.

---

## Slide 1 — Capa

**O que aparece.** A frase "Once upon a time, there was a little girl named Lily." surge letra por letra. Embaixo de cada letra, uma barra mostra a probabilidade que o **modelo final** deu a ela: amarela quando era esperada (≥ 50%), vermelha quando foi surpresa. O título: "Uma rede que aprendeu a contar histórias, uma letra de cada vez."

**O assunto.** A fita resume o projeto inteiro. O modelo lê o texto letra por letra e, a cada passo, dá uma distribuição de probabilidade para a próxima letra. O começo tem barras vermelhas: o "O" inicial recebe só 4% (o modelo esperava uma quebra de linha), e depois de "Once " ele apostava em `t` (64%), não em `u` (25%). Quando a frase entra num padrão conhecido do TinyStories ("there was a little"), as barras ficam quase todas perto de 100%. Nessa frase, a média é 0,29 bit por letra, bem abaixo da média do modelo na validação (1,31), porque é a abertura mais comum do dataset.

**No código.** As probabilidades saem de `SingleRNN.step` ([charrnn/rnn.py:51](charrnn/rnn.py:51)) seguida da `softmax` ([charrnn/losses.py:15](charrnn/losses.py:15)), com os pesos de `runs/E09-final-s1/best.npz`, carregados por `load_model` ([charrnn/checkpoint.py:71](charrnn/checkpoint.py:71)).

**Fala de exemplo (30 s).**
> Boa tarde. Nosso projeto é uma rede neural recorrente que aprendeu a escrever histórias infantis em inglês, uma letra de cada vez. A fita que está aparecendo é o nosso modelo final de verdade lendo esta frase: embaixo de cada letra está a probabilidade que ele deu a ela antes de vê-la. Amarelo é o que ele esperava; vermelho, o que o surpreendeu. Vejam que ele hesita no começo e, quando a frase vira "there was a little girl named Lily", quase não erra mais. Ao longo da apresentação vamos mostrar como ele chega a isso. Eu sou o Eduardo, esta é a Nicole.

---

## Slide 2 — O problema: prever a próxima letra

**O que aparece.** Um prefixo com cursor piscando ("Once ") e, ao lado, as 6 letras mais prováveis segundo o modelo final, com as porcentagens. Os botões trocam o prefixo: "Once ", "…a little ", "…girl named ", "…loved to play ".

**O assunto.** Isto é **modelagem de linguagem por caractere** (C01). Um modelo de linguagem dá uma probabilidade a cada continuação possível de um texto. Pela regra da cadeia, a probabilidade do texto inteiro é o produto das probabilidades de cada caractere dado o que veio antes:

$$P(x_1, \dots, x_T) = \prod_t P(x_t \mid x_1, \dots, x_{t-1})$$

Então basta aprender uma coisa: **dado o passado, qual a distribuição do próximo caractere**. O treino vira uma classificação com V classes (V = 65 símbolos) repetida em cada posição: a entrada é o caractere t e o alvo é o caractere t+1, o mesmo texto deslocado em uma posição.

Para **gerar** texto, sorteamos uma letra dessa distribuição, acrescentamos ao texto e perguntamos de novo. Sortear, em vez de pegar sempre a mais provável, é o que evita repetição (C16).

Por que caractere e não palavra? Por caractere, a saída tem 65 classes em vez de ~14 mil palavras distintas, e o modelo pode inventar palavras. O preço: as sequências ficam ~5 vezes mais longas, e o modelo precisa aprender a soletrar antes de aprender a formar frases (C01).

Números reais que aparecem nos botões (modelo E09):

| prefixo | mais prováveis |
|---|---|
| `Once ` | t 63,6%, u 25,3%, f 4,8%, w 4,3% |
| `…a little ` | g 56,3%, b 35,1% (girl, boy) |
| `…girl named ` | L 84,5% (Lily), J 3,5%, S 2,6% |
| `…loved to play ` | w 43,2% (with), o 34,6% (outside), i 11,7% (in) |

**No código.** O vocabulário e a conversão texto ↔ índices estão em `Vocabulary` ([charrnn/text.py:189](charrnn/text.py:189), marcadores `[C01]` e `[C02]`). O sorteio está em `sample` ([charrnn/sampling.py:32](charrnn/sampling.py:32), `[C16]`). Teoria: CONCEITOS.md, C01 e C02.

**Fala de exemplo (1 min 15 s).**
> O problema que a rede resolve é simples de enunciar: dado o texto até aqui, qual é a próxima letra? Não é uma resposta só, é uma distribuição de probabilidade sobre os 65 símbolos possíveis. Depois de "Once ", o nosso modelo dá 64% para o "t" e 25% para o "u". [clicar em "…girl named "] Depois de "a little girl named", ele dá 85% para o "L", porque no TinyStories quase toda menina se chama Lily. [clicar em "…loved to play "] E aqui a dúvida é real: "with", "outside" ou "in". Esse é o único problema que o modelo aprende. Para gerar texto, a gente sorteia uma letra dessa distribuição, coloca no fim do texto e pergunta de novo. Uma frase inteira sai de repetir esse sorteio centenas de vezes.

**Se perguntarem.**
- *Por que não por palavra?* Vocabulário de 65 em vez de milhares, e o modelo consegue escrever palavras novas. O custo é ter de aprender a soletrar.
- *De onde vêm esses números?* Do modelo final rodando de verdade; não são ilustrativos.

---

## Slide 3 — O projeto: tudo à mão, numa CPU

**O que aparece.** Três cartões: NumPy e mais nada; 19 MB de histórias infantis; 2 h de treino sem GPU. No rodapé, a ordem dos módulos do pacote.

**O assunto.** As regras do projeto (CLAUDE.md):

- **Só NumPy e a biblioteca padrão.** Forward, retropropagação no tempo, otimizadores (SGD, Adagrad, Adam) e amostragem são escritos do zero. Os testes usam `unittest`. Nenhum PyTorch ou TensorFlow: o backward é provado por checagem numérica (slide 8), e não comparando com outra biblioteca.
- **Dados:** o "TinyStories" do projeto é o **arquivo de validação** do dataset TinyStories, com ~19 MB, 21.990 histórias e 19,1 milhões de caracteres depois da limpeza. Não é o arquivo de treino de ~1,9 GB. Os últimos 10% viram a nossa validação (1,9 milhão de caracteres) e o resto, o treino (17,2 milhões). O texto limpo tem 65 símbolos: letras maiúsculas e minúsculas, espaço, quebra de linha e `. , ; : ! ? ' " - ( )`.
- **Hardware:** MacBook Air M4, só CPU. Orçamento de 2 h para o modelo final e de 20 min para cada experimento.
- **Duas versões da RNN:** `SingleRNN`, uma sequência por vez, mais fácil de ler, e `BatchedRNN`, com lotes, ~18× mais rápida em H 512. Um teste garante que as duas dão os mesmos gradientes.

O rodapé mostra a ordem de dependência: `text → batches → losses → rnn → optim → sampling → checkpoint → train`. Cada módulo só usa os anteriores, então dá para ler o código nessa ordem.

**No código.** O pacote fica em `charrnn/` e os scripts em `scripts/`. A limpeza do texto está em `clean_text` ([charrnn/text.py:164](charrnn/text.py:164)); a divisão treino/validação, em `train_val_split` ([charrnn/batches.py:26](charrnn/batches.py:26), `[C03]`). A ordem sugerida de leitura está no [README.md](README.md).

**Fala de exemplo (45 s).**
> As regras do projeto: tudo escrito à mão em Python com NumPy, sem nenhuma biblioteca de deep learning. O forward, a retropropagação, o otimizador e a geração de texto são nossos. O texto de treino é o TinyStories, um conjunto de histórias infantis curtas e simples feito justamente para modelos pequenos: são 19 MB e 22 mil histórias. E tudo roda na CPU de um MacBook Air: cada experimento teve 20 minutos e o modelo final, 2 horas. O código está organizado numa ordem em que cada módulo só depende dos anteriores.

---

## Slide 4 — Da aula ao projeto

**O que aparece.** Três diagramas: o perceptron (soma ponderada e ativação), o MLP (camadas e backprop) e a RNN (um neurônio com um laço para si mesmo).

**O assunto.** A ponte com a aula "Introdução às Redes Neurais":

1. **Perceptron (Rosenblatt, 1959):** soma ponderada das entradas, mais um viés, passada por uma função de ativação. Só resolve problemas linearmente separáveis.
2. **MLP com backpropagation:** empilhar camadas resolve o não linear, e o backprop calcula o gradiente do erro camada por camada, de trás para frente.
3. **Rede recorrente:** a aula classifica as redes em *feedforward*, sem laços, e *recorrentes*, em que "as conexões apresentam loops" e que são "mais utilizadas em sistemas dinâmicos". Texto é um sistema dinâmico: a próxima letra depende de tudo o que veio antes.

A RNN é uma camada oculta com um laço: o estado oculto do passo anterior, $h_{t-1}$, entra junto com a letra atual no cálculo do novo estado $h_t$. Os neurônios continuam sendo os da aula (soma ponderada mais ativação, aqui a tanh); o que muda é que uma das entradas é a própria saída da camada no passo anterior. Desenrolada no tempo, a RNN vira um MLP com uma camada por letra, todas com os **mesmos pesos** (slide 5). Por isso o treino é o mesmo backprop da aula, aplicado à rede desenrolada (slide 7).

**No código.** O laço aparece em `h @ p["W_hh"]` dentro de `SingleRNN.step` ([charrnn/rnn.py:51](charrnn/rnn.py:51), `[C05]`).

**Fala de exemplo (1 min 15 s).**
> Para ligar com a aula: o perceptron faz uma soma ponderada das entradas e passa por uma ativação. Uma camada só resolve apenas problemas linearmente separáveis; empilhando camadas temos o MLP, treinado com backpropagation. Mas o MLP é feedforward: ele vê uma entrada de tamanho fixo e esquece tudo depois. Para texto, isso não serve, porque a próxima letra depende de quantas letras vieram antes. A aula mostrou a outra família, as redes recorrentes, em que as conexões formam um laço. É o que usamos: a camada oculta recebe a letra atual e também o seu próprio estado do passo anterior. Esse estado é a memória da rede. E o treino continua sendo backpropagation: só que aplicado à rede desenrolada no tempo, como vamos ver.

**Se perguntarem.**
- *Por que não LSTM?* Ficou fora do escopo de propósito: o objetivo era entender a RNN simples a fundo. A falta de memória longa dela aparece nos resultados (slides 15 e 17).

---

## Slide 5 — O modelo: a RNN por dentro

**O que aparece.** As duas equações e a rede desenrolada em 4 passos: lendo "L", "i", "l", "y", ela prevê "i", "l", "y", ".". No rodapé: V = 65, H = 512, 329 mil parâmetros.

**O assunto.** As equações (C05), com vetores-linha:

$$h_t = \tanh(x_t W_{xh} + h_{t-1} W_{hh} + b_h) \qquad p_t = \mathrm{softmax}(h_t W_{hy} + b_y)$$

| símbolo | forma | papel |
|---|---|---|
| $x_t$ | (V,) | letra atual, em one-hot |
| $h_t$ | (H,) | estado oculto: a memória |
| $W_{xh}$ | (V, H) | letra → estado |
| $W_{hh}$ | (H, H) | estado anterior → estado novo (o laço) |
| $W_{hy}$ | (H, V) | estado → logits da próxima letra |

- **One-hot (C02):** a letra vira um vetor de 65 posições com um único 1. Multiplicar um one-hot por $W_{xh}$ só seleciona uma linha da matriz, então o código escreve `W_xh[char_idx]`, que é a mesma conta sem montar o vetor.
- **tanh:** mantém o estado entre −1 e 1. Sem ela, o estado poderia crescer sem limite a cada passo, e a rede seria linear.
- **Pesos compartilhados:** os mesmos $W$ em todos os passos. A rede é uma única função aplicada de novo a cada letra.
- **Por que a memória importa:** no exemplo `hello`, as posições 3 e 4 recebem o mesmo `l` e devem prever coisas diferentes (`l` e `o`). Só o estado oculto, que lembra se já passou um `l`, permite acertar as duas (C01).

**Contagem de parâmetros** com V = 65 e H = 512: 65·512 + 512·512 + 512·65 + 512 + 65 = **329.281**. Quase 80% deles estão em $W_{hh}$ (262.144).

**Inicialização (C12):** pesos aleatórios de Glorot uniforme, com limite $\sqrt{6/(n_{in} + n_{out})}$, e vieses zerados. Com isso, o maior autovalor de $W_{hh}$ fica perto de 1 (1,033 em H = 512): o equilíbrio entre uma memória que some e uma que explode.

**No código.**
- `SingleRNN.step` ([charrnn/rnn.py:51](charrnn/rnn.py:51)): a recorrência, `[C05]`.
- `SingleRNN.forward` ([charrnn/rnn.py:59](charrnn/rnn.py:59)): chama `step` a cada letra e guarda os estados para o backward.
- `glorot_uniform` e `init_params` ([charrnn/rnn.py:17](charrnn/rnn.py:17), [charrnn/rnn.py:23](charrnn/rnn.py:23)): `[C12]`.
- A versão com lotes, `BatchedRNN.step` ([charrnn/rnn.py:130](charrnn/rnn.py:130)), faz o mesmo com matrizes (B, H) (`[C17]`).

Teoria: CONCEITOS.md, C02, C05, C12 e C17.

**Fala de exemplo (1 min 30 s).**
> Estas são as duas equações do modelo inteiro. A primeira calcula o estado oculto h: ela pega a letra atual, multiplicada por W_xh, soma o estado anterior multiplicado por W_hh e passa tudo pela tangente hiperbólica. Esse h é um vetor de 512 números, e é a memória da rede. A segunda equação transforma o estado em probabilidades para a próxima letra, com uma camada linear e uma softmax. No desenho, a rede lê "L", "i", "l", "y" e, a cada passo, tenta prever a letra seguinte. As setas vermelhas mostram o estado passando de um passo para o outro pela matriz W_hh, e os pesos são os mesmos em todo passo. A letra entra como um vetor one-hot, então multiplicar pela matriz é só escolher uma linha dela. No total são 329 mil parâmetros, e quase 80% deles estão em W_hh, a matriz da memória.

**Se perguntarem.**
- *Por que tanh e não ReLU?* A tanh é limitada: com o laço, uma ReLU deixaria o estado crescer sem limite. É também a escolha clássica da RNN simples.
- *Como os pesos começam?* Com Glorot uniforme; a perda inicial fica ≈ ln V, e isso é testado (slide 6).

---

## Slide 6 — Como medir: perda e bits por caractere

**O que aparece.** Uma régua de 0 a 6,5 bits por caractere com três marcas: 6,02 (chute uniforme), 1,384 (20 min de treino) e 1,310 (modelo final). Embaixo, três explicações: bpc, perplexidade e o teste de sanidade.

**O assunto.** A perda é a **entropia cruzada média por caractere** (C07):

$$L = -\frac{1}{N} \sum_t \ln p_{t,\,y_t}$$

Só importa a probabilidade que o modelo deu à letra que de fato veio. Se deu perto de 1, a perda é perto de 0; se deu perto de 0, a perda é grande. Quanto mais "surpresa", maior a perda.

Duas formas de ler o mesmo número:

- **Bits por caractere** (bpc) $= L / \ln 2$: quantos bits um compressor baseado no modelo gastaria, em média, por letra. É a métrica principal do relatório.
- **Perplexidade** $= e^L$: "entre quantas letras o modelo está em dúvida, em média". O modelo final tem perda de 0,908 nat, ou seja, 1,310 bpc e perplexidade **2,48**.

**O chute uniforme como referência:** um modelo que não aprendeu nada dá 1/V a cada símbolo, com perda $\ln V$. Com V = 65, isso dá 4,17 nats, ou seja, **log₂ 65 = 6,02 bpc** (a marca da direita na régua). Daí vem o teste de sanidade da fase 2: com pesos aleatórios, a perda inicial deve ficar perto de ln V. Medido com V = 63: 4,17–4,21 nats contra ln V = 4,14; o excesso pequeno é previsto pela teoria (C12).

**Por que um gradiente simples:** combinadas, softmax e entropia cruzada dão um gradiente em relação aos logits igual a `probs − one_hot(alvo)`, dividido por N. É o ponto de partida do backward.

**A softmax estável (C06):** antes de exponenciar, o código subtrai o maior logit. O resultado é o mesmo, porque a softmax só depende das diferenças entre os logits, e `exp` nunca estoura.

**No código.**
- `softmax` ([charrnn/losses.py:15](charrnn/losses.py:15)): `[C06]`.
- `cross_entropy`, `cross_entropy_grad_logits`, `perplexity` e `bits_per_char` ([charrnn/losses.py:23](charrnn/losses.py:23) a [charrnn/losses.py:50](charrnn/losses.py:50)): `[C07]`.
- Teste da perda inicial: `test_initial_loss_is_close_to_ln_v` ([tests/test_rnn.py:63](tests/test_rnn.py:63)).

**Fala de exemplo (1 min).**
> Como medir se o modelo é bom? A perda é a entropia cruzada: para cada letra, olhamos a probabilidade que o modelo deu à letra certa e tomamos o menos logaritmo. É uma medida de surpresa. Expressa em bits, é quantos bits por letra seriam necessários para comprimir o texto usando o modelo. Um modelo que chuta tudo igual entre os 65 símbolos gasta 6 bits por letra; esse é o ponto de partida. Com 20 minutos de treino chegamos a 1,38; o modelo final, com 2 horas, chega a 1,31. Outra forma de ver: perplexidade 2,48, ou seja, o modelo hesita em média entre duas ou três letras. E usamos o chute uniforme como teste: com pesos aleatórios, a perda inicial tem que dar ln de V. Deu, dentro da tolerância.

**Se perguntarem.**
- *Por que o bpc com maiúsculas não se compara com o de minúsculas?* O modelo com maiúsculas também precisa acertar a caixa. Por isso o `evaluate.py --fold-case` soma P(a) + P(A) (C01; usado no E02, slide 13).

---

## Slide 7 — Treino: BPTT, clipping e Adam

**O que aparece.** Uma cadeia de estados h₁ … h₅₀: o forward vai para a direita (setas creme) e o gradiente volta para a esquerda (setas vermelhas). Cada passo tem a sua perda. Uma linha tracejada sai de h₅₀ para o lote seguinte. Embaixo: BPTT truncado, clipping ±5 e Adam.

**O assunto.**

**Retropropagação no tempo (BPTT, C08).** Desenrolada em T passos, a RNN é uma rede comum de T camadas que compartilham pesos. O BPTT é o backprop da aula nessa rede: percorre os passos de trás para frente e, como os pesos são os mesmos em todo passo, **soma** a contribuição de cada um. O ponto central é que $h_t$ afeta a perda por dois caminhos, pela previsão do próprio passo t e por $h_{t+1}$ (tudo o que vem depois):

$$\frac{\partial L}{\partial h_t} = \underbrace{\delta z_t\, W_{hy}^{\top}}_{\text{previsão do passo } t} + \underbrace{\delta a_{t+1}\, W_{hh}^{\top}}_{\text{passos seguintes}}$$

A segunda parcela só existe depois que o passo t+1 foi processado; é por isso que se anda de trás para frente. A derivada da tanh usa o próprio estado guardado no forward: $1 - h_t^2$.

**BPTT truncado (C09).** Não dá para fazer o backward no texto inteiro de uma vez. O texto é cortado em sequências de **T = 50** letras, e o gradiente só volta essas 50. Mas o **estado** continua: o $h$ do fim de um lote vira o $h$ inicial do lote seguinte, porque a linha b do próximo lote continua exatamente o texto da linha b deste (lotes contíguos, C04). A memória atravessa a fronteira no forward; o gradiente, não.

**Gradientes que explodem ou somem (C10) e clipping (C11).** Voltando k passos, o gradiente é multiplicado k vezes por $\mathrm{diag}(1 - h^2)\, W_{hh}^{\top}$. Como multiplicar um número por 0,5 ou por 2 cinquenta vezes seguidas, o resultado tende a sumir ou a explodir. Com a inicialização de Glorot, o gradiente cai para ~3% em 50 passos: some devagar. Contra a explosão, o **clipping** limita cada componente do gradiente a [−5, 5] antes da atualização. O clipping não resolve o desaparecimento; esse é o limite da RNN simples, que a LSTM resolveria.

**Adam (C14).** O otimizador decide o tamanho do passo. Ele guarda médias móveis do gradiente (momento) e do gradiente ao quadrado (escala), com correção de viés no começo, e o passo de cada peso fica perto da taxa η. A taxa final foi **0,0005** (escolhida no E06, slide 10).

**Lotes (C17):** 32 sequências em paralelo. As fórmulas são as mesmas, com uma linha por sequência: (B, H) em vez de (H,). O ganho é velocidade.

**No código.**
- `SingleRNN.backward` ([charrnn/rnn.py:79](charrnn/rnn.py:79)): o laço de trás para frente; a linha com `[C08]` soma a parcela que vem do passo seguinte.
- `BatchedRNN.backward` ([charrnn/rnn.py:170](charrnn/rnn.py:170)): `[C10]` na multiplicação por $W_{hh}^{\top}$ e `[C17]` no `np.add.at`.
- `iterate_batches` ([charrnn/batches.py:79](charrnn/batches.py:79)): lotes contíguos, `[C04]`.
- O loop de treino em `train_loop` ([scripts/train.py:290](scripts/train.py:290)): o estado volta a zero no começo de cada passada, `[C09]` na linha 327, e é levado de um lote para o outro na linha 339. A sequência backward → `clip_gradients` → `optimizer.update` está nas linhas [scripts/train.py:337](scripts/train.py:337) e 338.
- `clip_gradients` ([charrnn/optim.py:13](charrnn/optim.py:13), `[C11]`) e `Adam.update` ([charrnn/optim.py:74](charrnn/optim.py:74), `[C14]`).

Teoria: CONCEITOS.md, C04, C08, C09, C10, C11, C14 e C17.

**Fala de exemplo (1 min 15 s).**
> Para treinar, usamos o mesmo backpropagation da aula, aplicado à rede desenrolada no tempo; o nome é BPTT. O forward vai da esquerda para a direita, calculando os estados e a perda de cada letra. O gradiente volta da direita para a esquerda, e cada estado recebe duas contribuições: a do erro da sua própria previsão e a de tudo que veio depois dele. Como os pesos são os mesmos em todos os passos, os gradientes de cada passo se somam. Não dá para voltar pelo texto inteiro, então cortamos em janelas de 50 letras; mas o estado do fim de uma janela continua na seguinte, então a memória não é zerada a cada lote. Um problema conhecido: o gradiente passa pela mesma matriz 50 vezes e pode explodir. Por isso cortamos cada componente em ±5. E o passo de atualização é dado pelo Adam.

**Se perguntarem.**
- *Por que 50 passos?* Foi testado no E05 (25, 50 e 100); 50 ganhou por pouco, mais por velocidade do que por aprendizado (slide 13).
- *Clipping por norma ou por componente?* Por componente, como no `min-char-rnn.py` do Karpathy. O clipping pela norma preserva a direção; o projeto usa o mais simples (C11).

---

## Slide 8 — Validação: como saber que o backward está certo?

**O que aparece.** Uma régua em escala logarítmica de 1e−16 a 1. Os erros dos 5 parâmetros nas duas classes ficam em torno de 1e−10; o critério (< 1e−5) aparece como uma linha vermelha; os dois bugs plantados ficam em 0,46 e 0,34. Embaixo: 1,5e−16 (diferença entre Single e Batched), 262 testes passando e 0,46 (W_hh transposto).

**O assunto.** O backward é a parte mais fácil de errar e a mais difícil de perceber: um gradiente errado quase sempre ainda roda, e a perda às vezes até cai. A **checagem numérica de gradiente** (C13) compara o gradiente analítico com a definição de derivada:

$$\frac{\partial L}{\partial w} \approx \frac{L(w + \varepsilon) - L(w - \varepsilon)}{2\varepsilon}, \qquad \varepsilon = 10^{-5}$$

- **Diferença centrada:** o erro é O(ε²); a diferença para um lado só erra O(ε). Um ε pequeno demais também atrapalha, porque o arredondamento cresce como $10^{-16}/\varepsilon$; 1e−5 equilibra os dois.
- **Erro relativo** $\lVert a - n \rVert / (\lVert a \rVert + \lVert n \rVert)$, por parâmetro: não depende da escala do gradiente.
- **Rede pequena:** V, H e T de um dígito. Cada peso custa dois forwards, e um erro de conta aparece em qualquer tamanho.

**Resultados** (RELATORIO.md, seção 1):

| parâmetro | `SingleRNN` | `BatchedRNN` |
|---|---|---|
| `W_xh` | 7,6e−11 | 3,1e−10 |
| `W_hh` | 9,5e−11 | 2,6e−10 |
| `W_hy` | 6,6e−11 | 2,5e−10 |
| `b_h` | 1,3e−10 | 2,3e−10 |
| `b_y` | 8,3e−11 | 1,2e−10 |

Todos ficam pelo menos 4 ordens de grandeza abaixo do critério.

**O teste também reprova o que está errado.** Dois bugs plantados, que rodam sem nenhum erro de forma:

- **gradiente de W_hh transposto** (erro relativo 0,46): `np.outer(h_prev, d)` e `np.outer(d, h_prev)` têm a mesma forma (H, H);
- **`+=` no lugar de `np.add.at`** (0,34): com o mesmo caractere repetido no lote, `+=` soma uma vez só (C17).

**Equivalência Single × Batched:** com lote 1 e a mesma seed, as duas classes dão a mesma perda e o mesmo estado final, e os gradientes diferem no máximo 1,5e−16, puro arredondamento. Depois de 20 passos de treino com Adam, os pesos continuam iguais.

**Testes:** `python -m unittest discover -s tests` roda **262 testes, todos passando** (conferido em 13/12/2026, com os textos de `data/processed/` presentes; sem eles, um é pulado).

**No código.**
- `numerical_gradient` e `relative_error` ([tests/test_gradcheck.py:17](tests/test_gradcheck.py:17), [tests/test_gradcheck.py:35](tests/test_gradcheck.py:35)): `[C13]`.
- `TestSingleRNN` e `TestBatchedRNN` ([tests/test_gradcheck.py:85](tests/test_gradcheck.py:85), [tests/test_gradcheck.py:104](tests/test_gradcheck.py:104)): aplicam o critério.
- `TestGradcheckCatchesBugs` ([tests/test_gradcheck.py:154](tests/test_gradcheck.py:154)): os bugs plantados.
- Equivalência: [tests/test_equivalence.py:42](tests/test_equivalence.py:42).

**Fala de exemplo (1 min 15 s).**
> Como escrevemos o backward à mão, precisávamos provar que ele está certo sem comparar com nenhuma biblioteca. O método é a checagem numérica de gradiente: para cada peso, mexemos um pouquinho para cima e para baixo, rodamos o forward e vemos quanto a perda mudou. Isso é a definição de derivada. Depois comparamos com o gradiente que o nosso backward calculou. O critério era um erro relativo menor que 10 elevado a menos 5; todos os parâmetros, nas duas versões da rede, ficaram em torno de 10 elevado a menos 10. E, para garantir que o teste não passa qualquer coisa, plantamos dois bugs que não dão erro de execução, como transpor o gradiente de W_hh, e o teste reprova os dois com erro de 0,46 e 0,34. As duas versões da rede também dão gradientes iguais até a 16ª casa decimal. Hoje são 262 testes, todos passando.

**Se perguntarem.**
- *Por que não testar na rede grande?* Seriam ~660 mil forwards. O erro de conta aparece igual numa rede pequena.
- *Por que diferença centrada?* Erro O(ε²) contra O(ε).

---

## Slide 9 — Experimentos: uma variável por vez

**O que aparece.** Três números: 20 min por run, 20 runs numa noite, régua de empate de 0,006 bpc. Embaixo, a lista E01–E09.

**O assunto.** Cada escolha do modelo virou uma **variável de experimento**, com uma flag no `train.py`, um valor base e um experimento que a valida. O protocolo (CLAUDE.md, "Experimentos e relatório"):

1. A seção do experimento é escrita **antes** de rodar: decisão, hipótese, valores e configuração fixa.
2. Só a variável do experimento muda; o resto fica na configuração base.
3. Todos os runs têm o mesmo orçamento de **tempo real** (20 min) e rodam na mesma máquina, ligada na tomada, numa sequência só durante a noite. Os caracteres vistos também são registrados, para separar "aprende melhor" de "processa mais rápido".
4. A comparação final é pelo bpc na **validação inteira** (1,9 milhão de caracteres), medido pelo `evaluate.py` no melhor checkpoint de cada run.
5. **Régua de empate:** a configuração base rodou com duas seeds, e a diferença entre elas (até ~0,006 bpc) é o ruído. Uma diferença menor que isso é empate.

**Um detalhe da história:** a base original usava Adam 0,002. O run de aquecimento do E01 mostrou picos de instabilidade com essa taxa, então o E06 (otimizador e taxa) rodou primeiro, e a vencedora, Adam 0,0005, virou a base dos outros experimentos. O run base `E06-adam0.0005-s1` roda uma vez só e entra nas tabelas de E02, E03, E04, E05 e E07. Ao todo foram 20 runs de 20 min, mais um de 15 min (E01) e dois de 2 h (E09 e a comparação com H 1024).

**No código.** As flags estão em `parse_args` ([scripts/train.py:47](scripts/train.py:47)). Cada run grava `runs/<nome>/`, com `config.json`, `log.csv`, `samples.txt`, `summary.json` e `best.npz`. As tabelas e as curvas SVG saem de `scripts/report.py`, em `relatorio/`. A avaliação na validação inteira é `evaluate_full` ([scripts/evaluate.py:100](scripts/evaluate.py:100)).

**Fala de exemplo (45 s).**
> Cada decisão do projeto, como tamanho da rede, taxa de aprendizado, tamanho do lote e quantidade de texto, virou um experimento. A regra é mudar uma variável por vez a partir de uma configuração base, todos os runs com os mesmos 20 minutos e na mesma máquina, numa noite. Para saber o que é diferença de verdade, rodamos a base com duas sementes aleatórias: elas diferiram em até 0,006 bit por letra. Qualquer diferença menor que isso, a gente chama de empate. Vamos mostrar os resultados mais interessantes.

---

## Slide 10 — E06: a taxa de aprendizado era o que mais importava

**O que aparece.** À esquerda, barras com o bpc de 8 configurações (menor é melhor). À direita, curvas de validação: Adam 0,002, com picos, e Adam 0,0005, que desce lisa.

**O assunto.**

| otimizador | taxa | bpc (validação inteira) |
|---|---|---|
| Adam | **0,0005** | **1,384** |
| Adam | 0,00025 | 1,418 |
| Adam | 0,001 | 1,431 |
| Adam | 0,002 (base original) | 1,603 |
| Adagrad | 0,05 | 2,008 |
| Adam | 0,005 | 2,016 |
| Adagrad | 0,1 | 2,533 |
| Adagrad | 0,2 | 4,377 |

- **A hipótese errou a taxa do Adam.** Esperávamos 0,002 no meio da grade; na verdade, cada redução melhorou, até 0,0005. Com 0,00025 o treino ficou lento demais. Com 0,005 a perda explodiu (a validação chegou a 19 nats). Com 0,002 houve picos em que **treino e validação sobem juntos**, sinal de instabilidade do otimizador e não de overfitting. De 0,002 para 0,0005, o ganho foi de **0,22 bpc**, o maior de todos os experimentos.
- **Adagrad perdeu para todos os Adam com taxa ≤ 0,002.** Com 0,1 (o valor do `min-char-rnn.py`) e 0,2, os primeiros passos são grandes demais: o primeiro passo de cada peso tem o tamanho da taxa, e a perda média dos primeiros 500 passos chega a 4,9 e 15,2 nats, acima do chute uniforme (4,17). Depois, a soma de quadrados inflada por esse começo deixa os passos pequenos para sempre (C14).
- **Curiosidade:** o Adagrad 0,2 dá 2,51 bpc no trecho de validação e 4,38 na validação inteira. Em textos longos sem zerar o estado, ele fica confiante demais e erra feio: 3% dos alvos custam mais de 10 nats.
- A velocidade é a mesma para todos (82–86 mil letras/s); a diferença está no que cada passo aprende.

**No código.** `SGD`, `Adagrad` e `Adam` estão em [charrnn/optim.py:29](charrnn/optim.py:29), com as fórmulas marcadas `[C14]` (a correção de viés do Adam fica em [charrnn/optim.py:77](charrnn/optim.py:77)). A escolha do otimizador é `make_optimizer` ([scripts/train.py:144](scripts/train.py:144)). Resultados: [relatorio/E06.md](relatorio/E06.md).

**Fala de exemplo (1 min 15 s).**
> O resultado mais importante dos experimentos: a taxa de aprendizado. Testamos Adagrad e Adam com várias taxas. A nossa base usava Adam com 0,002, um valor comum, e ela era instável nesta rede: o gráfico da direita mostra a curva vermelha com picos em que o erro de treino e o de validação sobem juntos, o otimizador pulando para longe. Baixando a taxa para 0,0005, a curva amarela desce lisa e o resultado melhora 0,22 bit por letra, o maior ganho do projeto. O Adagrad, que é o otimizador do código de referência do Karpathy, perdeu: os primeiros passos dele são grandes demais e depois ele fica com passos pequenos para sempre. A partir daqui, todos os experimentos usam Adam 0,0005.

**Se perguntarem.**
- *Por que não reduzir a taxa durante o treino?* Ficou fora do escopo; o E09 mostra que teria ajudado (slide 14).

---

## Slide 11 — E04: rede maior aprende mais por letra, mas lê menos letras

**O que aparece.** Quatro colunas (H 128, 256, 512 e 1024), cada uma com o bpc, o número de parâmetros, as letras vistas em 20 min e a velocidade. A H 512 está destacada.

**O assunto.**

| H | parâmetros | bpc | letras vistas | velocidade |
|---|---|---|---|---|
| 128 | 33 mil | 1,593 | 440 M | 405 mil/s |
| 256 | 99 mil | 1,421 | 227 M | 213 mil/s |
| **512** | **329 mil** | **1,384** | **91 M** | **85 mil/s** |
| 1024 | 1,18 milhão | 1,502 | 29 M | 28 mil/s |

- **O custo cresce com H²**, porque o produto por $W_{hh}$ domina. A H 1024 é 3× mais lenta que a H 512 (E01).
- **Por letra vista, maior é sempre melhor:** com os mesmos 28 milhões de letras, a H 1024 tem 1,032 nats e a H 512, 1,062.
- **No mesmo tempo, ganha a H 512:** a H 1024 viu só 1,7 passada pelo texto e ainda estava aprendendo quando o tempo acabou; a H 128 viu 25 passadas e estava parada, sem capacidade para aprender mais (treino e validação quase iguais, 1,08 × 1,10).
- **Com 2 h, a H 1024 continuou perdendo:** 1,379 contra 1,310 da H 512. Ela parou de melhorar no meio do treino, provavelmente porque a taxa de 0,0005 foi escolhida para a H 512 (slide 14).

**No código.** O tamanho é a flag `--hidden-size`; as velocidades são do `benchmark.py` (E01, [relatorio/E01-benchmark.csv](relatorio/E01-benchmark.csv)). Resultados: [relatorio/E04.md](relatorio/E04.md).

**Fala de exemplo (1 min).**
> Tamanho da rede: testamos 128, 256, 512 e 1024 neurônios no estado oculto. Existe uma troca. Uma rede maior aprende mais com cada letra que vê: com o mesmo texto lido, a de 1024 está à frente. Mas o custo cresce com o quadrado do tamanho, e em 20 minutos ela leu só 29 milhões de letras, contra 440 milhões da menor. A de 128 lê muito e não tem capacidade para aprender mais; a de 1024 tem capacidade e não tem tempo. O meio-termo, 512, ganhou. E para tirar a dúvida rodamos também a de 1024 por duas horas: ela continuou perdendo, 1,38 contra 1,31.

---

## Slide 12 — E03: mais texto sempre ajudou

**O que aparece.** Barras de bpc para 1 M, 3 M, 10 M e 17,2 M letras de treino, com o número de passadas. Um cartão destaca o run de 1 M: "89 passadas: decorou."

**O assunto.**

| treino | passadas em 20 min | bpc |
|---|---|---|
| 1 M | 89 | 1,763 |
| 3 M | 30 | 1,500 |
| 10 M | 8,8 | 1,395 |
| 17,2 M (tudo) | 5,3 | **1,384** |

- **Os quatro runs viram ~90 milhões de letras.** O que muda é quantas vezes cada letra se repete.
- **Overfitting com 1 M (C15):** a validação chega ao mínimo no passo 14.500 (~23 passadas) e depois **sobe**, enquanto o treino continua caindo; no fim, 0,82 nat no treino contra 1,30 na validação. O modelo decorou o texto. As amostras até parecem boas, porque ele aprendeu bem o pouco que viu; a validação mostra que ele não generaliza.
- **Por isso o modelo salvo é o de menor perda de validação** (*early stopping*): o `best.npz` do run de 1 M é o do passo 14.500, mesmo com o treino continuando até o fim.
- A validação é a mesma em todos os runs: os últimos 10% do texto, separados **antes** do corte (C03). Por isso as perdas são comparáveis.

**No código.**
- `train_val_split` ([charrnn/batches.py:26](charrnn/batches.py:26)): `[C03]`.
- O corte do treino com `--train-chars` está em `load_data` ([scripts/train.py:88](scripts/train.py:88)).
- O checkpoint do melhor modelo fica em `log_evaluation`, dentro de `train_loop` ([scripts/train.py:300](scripts/train.py:300)), com o `[C15]` na linha 315.

Resultados: [relatorio/E03.md](relatorio/E03.md).

**Fala de exemplo (50 s).**
> Quanto texto usar? Cortamos o treino em 1, 3 e 10 milhões de letras, e comparamos com o texto inteiro, 17 milhões. Os quatro runs leram a mesma quantidade de letras; o que muda é quantas vezes cada uma se repete. O resultado foi monotônico: mais texto sempre melhor. Com 1 milhão, o modelo passou 89 vezes pelo mesmo texto e decorou: o erro de treino continuou caindo e o de validação começou a subir, o overfitting clássico. Por isso guardamos sempre o modelo do ponto de menor erro de validação, e não o do fim do treino.

---

## Slide 13 — E02, E05 e E07: as outras escolhas

**O que aparece.** Três cartões: maiúsculas (1,370 × 1,389), 50 passos de BPTT (1,384) e lote 32 (1,384 × 1,423).

**O assunto.**

- **E02, maiúsculas × minúsculas.** A hipótese era que o modelo só com minúsculas, que não precisa prever a caixa, seria melhor. **Errou o sentido.** Comparados no mesmo alvo (bpc com a caixa ignorada, `--fold-case`, que soma P(a) + P(A)), o modelo com maiúsculas tem 1,370 e o com minúsculas, 1,389 (médias de 2 seeds), três vezes a régua de empate. Ele ganha até sem ignorar a caixa (1,384). Prever a caixa custa só 0,014 bpc. Uma explicação possível, não testada: a maiúscula marca início de frase e nome próprio, e esse contexto ajuda a prever as letras seguintes.
- **E05, passos de BPTT** (25 / 50 / 100): 1,400 / **1,384** / 1,394. Por letra vista, 25 e 50 empatam; a desvantagem de 25 é velocidade, por causa do custo fixo por passo. Com 100, há metade das atualizações por letra. Histórias infantis têm dependências curtas, e o estado levado entre lotes já dá ao forward o contexto de antes da janela (C09).
- **E07, lote 32 × 128:** 1,384 × 1,423. O lote 128 é só 4% mais rápido (a CPU já está ocupada com 32) e faz 3,7× menos atualizações com a mesma taxa. Para comparar de igual para igual, a taxa teria de subir junto, mas o E06 mostrou que taxas maiores deixam o Adam instável.

**No código.**
- `--fold-case`: `case_folding` e `folded_loss_sum` ([scripts/evaluate.py:68](scripts/evaluate.py:68), [scripts/evaluate.py:82](scripts/evaluate.py:82)), com o `[C01]` na linha 81.
- `--lowercase` em `scripts/prepare_data.py`.

Resultados: [relatorio/E02.md](relatorio/E02.md), [relatorio/E05.md](relatorio/E05.md) e [relatorio/E07.md](relatorio/E07.md).

**Fala de exemplo (1 min).**
> Três decisões rápidas. Primeiro, manter ou não as maiúsculas. Esperávamos que tirar as maiúsculas ajudasse, porque o modelo não precisaria adivinhar a caixa. Aconteceu o contrário: comparando os dois no mesmo alvo, ignorando a caixa, o modelo com maiúsculas é melhor, provavelmente porque a maiúscula marca o início da frase e os nomes. Segundo, quantos passos de BPTT: 50 ganhou, mas por velocidade, não por aprender mais. Terceiro, o tamanho do lote: com 128 sequências, o processador não fica muito mais rápido e o modelo faz quatro vezes menos atualizações, então 32 ganhou.

---

## Slide 14 — E09: o modelo final

**O que aparece.** À esquerda: 1,310 bpc, 31 passadas, perplexidade 2,48, 329 mil parâmetros e 80 mil letras/s. À direita: as curvas de validação de 2 h da H 512 (final) e da H 1024.

**O assunto.** A configuração final é a base, que venceu ou empatou em todos os experimentos: TinyStories com maiúsculas, texto inteiro, H 512, 50 passos, Adam 0,0005, lote 32, clipping 5, seed 1. Só o tempo muda: **120 min**.

- **Resultado:** **1,310 bpc** na validação inteira (0,908 nat, perplexidade 2,48); ignorando a caixa, 1,297. São 535 milhões de letras vistas e 31 passadas. Contra o run de 20 min (1,384), seis vezes mais tempo baixou 0,075 bpc.
- **A curva:** o melhor ponto veio no passo 219.000, aos 79 min. Depois disso a validação **oscila**, com saltos de até 1,145 nats, enquanto o treino fica no lugar. Não é a instabilidade do Adam 0,002 (lá treino e validação subiam juntos) nem overfitting crescente (a diferença entre treino e validação fica em ~0,04–0,07 nat). O mais provável é que, com taxa fixa, os pesos fiquem pulando em volta de um mínimo. Uma taxa que diminui com o tempo resolveria isso. O `best.npz` guarda o melhor ponto.
- **H 1024 com 2 h:** 1,379 bpc. Ela está à frente até ~60 milhões de letras e depois para de melhorar; o melhor ponto dela foi aos 62 min. Treino e validação pioram juntos, então é o otimizador, e não overfitting: provavelmente a taxa ideal para uma $W_{hh}$ quatro vezes maior é menor.
- **Viés:** o melhor ponto foi escolhido pelo trecho de 200 mil caracteres, que é o começo da validação, então o 1,310 tem um pequeno viés otimista (~0,02 bpc de diferença entre o trecho e a validação inteira).

**No código.** O treino final rodou com `python -m scripts.train --learning-rate 0.0005 --max-minutes 120 --run-name E09-final-s1`. O limite de tempo real está em `train_loop` ([scripts/train.py:297](scripts/train.py:297)), e o checkpoint final em `runs/E09-final-s1/best.npz`, o único checkpoint versionado no git. Resultados: [relatorio/E09.md](relatorio/E09.md) e RELATORIO.md, seção 3.

**Fala de exemplo (1 min).**
> Com todas as escolhas feitas, treinamos o modelo final por 2 horas. Ele leu 535 milhões de letras, 31 passadas pelo texto, e chegou a 1,31 bit por letra na validação, contra 6 do chute aleatório. O gráfico mostra a curva amarela, dele, e a vermelha, da rede de 1024 que também treinou 2 horas: ela começa melhor, mas trava na metade e termina pior. Na segunda hora, a curva do modelo final oscila bastante: com taxa de aprendizado fixa, os pesos ficam pulando em volta do mínimo. Uma taxa que diminui com o tempo teria ajudado; fica como trabalho futuro. Como salvamos sempre o melhor ponto, a oscilação não afeta o resultado.

---

## Slide 15 — Demonstração: temperatura

**O que aparece.** Botões τ = 0,5 / 0,8 / 1 / 1,5. Ao clicar, uma amostra real é "digitada" na caixa. Ao lado: a distribuição da próxima letra depois de "Once " naquela temperatura, a porcentagem de palavras que existem no treino, a variedade de palavras e o dado das aspas (42% dos parágrafos com aspas certas, contra 99,8% no texto real). Embaixo da amostra, a seed de onde ela veio.

**O assunto.** A **temperatura** (C16) deforma a distribuição antes do sorteio: os logits são divididos por τ antes da softmax.

$$p_i(\tau) = \frac{e^{z_i/\tau}}{\sum_k e^{z_k/\tau}} \;\propto\; p_i^{1/\tau}$$

- **τ < 1** concentra a probabilidade na letra mais provável: texto seguro e repetitivo. Depois de "Once ", o `t` vai de 63,6% para 85,6% com τ = 0,5.
- **τ = 1** é a distribuição que o modelo aprendeu.
- **τ > 1** espalha: com 1,5, o `t` cai para 46,7% e as letras raras ganham peso; as palavras se desfazem.
- **τ → 0** seria sempre pegar a mais provável (argmax), e o texto entraria em laço.

Medido em 5 amostras de 4.000 caracteres por temperatura (E08):

| τ | palavras que existem no treino | palavras distintas |
|---|---|---|
| 0,5 | 99,4% | 13,1% |
| 0,8 | 97,6% | 20,4% |
| 1,0 | 93,1% | 26,9% |
| 1,5 | 72,7% | 47,2% |

O equilíbrio fica entre 0,8 e 1,0: com 0,8, quase nenhuma palavra inventada e ainda bastante variedade.

**Sobre as amostras e as aspas.** As amostras de τ 0,5 e 0,8 que aparecem no slide foram **escolhidas** entre 40 seeds, as únicas (2 de 40 em cada temperatura) com todas as aspas abertas e fechadas certo no trecho mostrado. As de τ 1,0 e 1,5 são as do relatório (seed 1). Medido em 40 amostras de 600 caracteres por temperatura, só **~42%** dos parágrafos com aspas estão certos (41,8% com τ 0,5 e 0,8, 43,2% com τ 1,0), contra **99,8%** no TinyStories real. O erro típico é fechar aspas que nunca foram abertas: a narração vira fala no meio da frase e termina com `."`. Como a taxa não muda com a temperatura, o problema não é o sorteio: o estado oculto não guarda de forma confiável se há aspas abertas. É a memória curta da RNN simples (C10).

**No código.**
- `apply_temperature` ([charrnn/sampling.py:16](charrnn/sampling.py:16)): `[C16]`, a divisão dos logits por τ.
- `sample` ([charrnn/sampling.py:32](charrnn/sampling.py:32)): o prime passa pelo modelo antes de gerar (`[C16]` na linha 42), e o sorteio fica na linha 49.
- O script de linha de comando é `scripts/generate.py`.

As amostras do relatório estão em [relatorio/E08-prime.txt](relatorio/E08-prime.txt).

**Fala de exemplo (1 min 30 s).**
> Agora uma demonstração com o modelo de verdade. Na hora de gerar, existe um botão chamado temperatura: antes de sortear a próxima letra, dividimos as pontuações da rede por esse número. [clicar em τ = 0,5] Com temperatura baixa, a letra mais provável fica ainda mais provável: depois de "Once", o "t" passa de 64% para 86%. O texto sai quase sem erros, 99% das palavras existem, mas é repetitivo: só 13% das palavras são diferentes. [clicar em τ = 1,5] Com temperatura alta, tudo fica mais parecido e o texto se desfaz: um quarto das palavras é inventado. [clicar em τ = 0,8] O equilíbrio fica em 0,8. Uma coisa que a temperatura não resolve: as aspas. Medimos em 120 amostras, em três temperaturas: só 42% dos parágrafos abrem e fecham as aspas direito, contra quase 100% no texto real. O modelo costuma fechar aspas que nunca abriu. É um sinal de que a memória dessa rede é curta. As amostras que estão na tela foram escolhidas justamente entre as que acertaram as aspas, e isso está indicado embaixo de cada uma.

**Se perguntarem.**
- *As amostras foram escolhidas a dedo?* As de 0,5 e 0,8, sim, e o slide diz isso. As estatísticas (palavras, aspas) vêm de várias amostras, sem escolha.

---

## Slide 16 — Demonstração: o que a rede esperava em cada letra

**O que aparece.** A frase "Once upon a time, there was a little girl named Lily. She loved to play in the park." na fita de probabilidades. Sozinho, o slide percorre seis letras; passar o mouse ou clicar numa letra mostra o que o modelo apostava naquele ponto, com as 3 letras mais prováveis.

**O assunto.** Este slide mostra a perda **por dentro**: cada barra é a probabilidade $p_{t, y_t}$ que entra na entropia cruzada, e a perda da frase é a média de $-\log_2$ dessas barras (0,29 bit por letra nesta frase). As paradas do passeio automático:

| letra | probabilidade | o que o modelo apostava |
|---|---|---|
| `O` (início) | 4% | quebra de linha, 38% |
| `u` em "upon" | 25% | `t`, 64% |
| `g` em "girl" | 56% | `g` 56%, `b` 35% (girl ou boy) |
| `L` em "Lily" | 85% | `L` |
| `i` em "in the park" | 12% | `w`, 43% (with) |
| `p` em "park" | 23% | `g`, 24%, quase empate com `p` |

Dá para ver o que o modelo aprendeu: dentro de uma palavra, as letras são quase certas (soletrar é fácil); a incerteza fica nas **fronteiras**, a primeira letra de cada palavra, onde há escolha de verdade. Também se vê o papel do estado oculto: o "L" de Lily só tem 85% porque o modelo lembra que está nomeando uma menina.

**No código.** É o mesmo cálculo do `forward`: `step` seguido da `softmax`, com as probabilidades tiradas uma a uma. É o que o `evaluate.py` faz em escala, na validação inteira (`evaluate_full`, [scripts/evaluate.py:100](scripts/evaluate.py:100)).

**Fala de exemplo (1 min).**
> Este slide mostra o que a rede pensa enquanto lê. Cada barra é a probabilidade que ela deu à letra antes de vê-la. Dentro das palavras, as barras ficam quase todas cheias: depois de "gir", o "l" é óbvio. A dúvida está no começo das palavras. Depois de "a little", ela hesita entre "girl" e "boy", 56 contra 35. Depois de "loved to play", ela apostava em "with", e veio "in": só 12%. E no final, "park" e "garden" quase empatam. Ou seja: o modelo aprendeu a soletrar e aprendeu as frases mais comuns, e a incerteza que sobra está nas escolhas de conteúdo, que é onde ela deveria estar.

---

## Slide 17 — Vantagens e limitações

**O que aparece.** Duas colunas: o que funcionou e o que não funcionou.

**O assunto.**

**Vantagens**
- **Transparente e testado:** cada gradiente foi escrito à mão e conferido pelo gradcheck. Cada linha de código importante tem um marcador `[Cxx]` que leva à explicação no CONCEITOS.md.
- **Pequeno e barato:** 329 mil parâmetros, 2 h numa CPU de notebook, sem GPU.
- **Gramática local certa:** 97,6% das palavras geradas com τ = 0,8 existem no texto de treino; a pontuação e as maiúsculas de início de frase aparecem nos lugares certos.

**Limitações**
- **Sem enredo:** as frases têm sujeito e verbo, mas não formam uma história. O estado oculto de uma RNN simples guarda pouco contexto, e o gradiente cai para ~3% em 50 passos (C10). As aspas são a prova: só ~42% dos parágrafos com aspas estão certos (slide 15).
- **Taxa fixa:** na segunda hora, a validação oscila. Faltou reduzir a taxa com o tempo.
- **Poucos dados e poucas seeds:** 19 MB de texto (o arquivo de validação do TinyStories, não o de treino de 1,9 GB); uma máquina só; a maioria das configurações com um run só; um experimento por variável, sem medir interações. A taxa, por exemplo, foi escolhida só para H 512 com lote 32.

O RELATORIO.md (seção 4) lista ainda: a régua de empate sai de só dois pares de seeds; a validação é sempre o mesmo trecho final; houve uma deriva de 3–4% na velocidade durante a noite, menor que a régua.

**Fala de exemplo (1 min).**
> Fazendo um balanço. O que funcionou: o modelo é todo transparente, cada gradiente foi escrito à mão e testado; é pequeno, 329 mil parâmetros treinados num notebook; e a gramática local está certa, com quase 98% das palavras geradas sendo palavras reais. O que não funcionou: ele não conta uma história. As frases fazem sentido sozinhas, mas não se ligam, e o caso das aspas mostra que ele não lembra nem se abriu aspas. Isso é o limite da RNN simples, que a LSTM foi criada para resolver. Também ficou faltando reduzir a taxa de aprendizado com o tempo. E a validade dos resultados é limitada: uma máquina, 19 MB de texto e poucas sementes por configuração.

---

## Slide 18 — Conclusão

**O que aparece.** Três lições, uma amostra real do modelo sendo digitada na fita, o comando para gerar texto e "Obrigado. Perguntas?".

**O assunto.** As três lições, cada uma ligada a um resultado:

1. **Teste o gradiente antes de treinar.** O gradcheck pegou os bugs que rodam sem erro e que a perda caindo não denunciaria (slide 8).
2. **A taxa de aprendizado pesou mais que o tamanho da rede.** 0,22 bpc no E06, contra 0,04 entre H 512 e H 256 no E04 (slides 10 e 11).
3. **Mais texto venceu mais passadas pelo mesmo texto.** No E03, ler 17 M uma vez ganha de ler 1 M dezenas de vezes (slide 12).

O comando na tela gera texto com o modelo final, que está no repositório.

**Fala de exemplo (45 s).**
> Para fechar, três lições. Primeiro: quando se escreve o backward à mão, teste o gradiente antes de treinar; o gradcheck pega erros que o treino esconde. Segundo: a taxa de aprendizado importou mais que o tamanho da rede. Terceiro: mais texto ganhou de passar mais vezes pelo mesmo texto. O modelo está no repositório, e esse comando gera uma história nova. Obrigado. Perguntas?

---

## Perguntas difíceis prováveis

- **"Por que a validação é o fim do arquivo, e não aleatória?"** Num texto cortado em janelas sobrepostas, sortear janelas vaza a validação para o treino. Um bloco contíguo tem uma fronteira só, e ela não vaza (C03). Além disso, a mesma validação em todos os runs torna as perdas comparáveis.
- **"O 1,310 é bom?"** Não temos comparação externa no mesmo arquivo e com o mesmo tratamento. Internamente: é 4,6× menos que o chute uniforme (6,02), e uma perplexidade de 2,48 significa dúvida entre 2 e 3 letras em média.
- **"Quanto de overfitting tem o modelo final?"** Pouco: a diferença entre treino e validação fica em ~0,04–0,07 nat do meio ao fim do treino. As oscilações da segunda hora vêm da taxa fixa.
- **"Por que duas versões da RNN?"** A `SingleRNN` é para ler e estudar; a `BatchedRNN`, para treinar, 18× mais rápida em H 512. O teste de equivalência garante que as duas calculam a mesma coisa.
- **"O que mudaria com uma LSTM?"** Ela tem portões que deixam o gradiente atravessar muitos passos sem encolher, o que deve ajudar justamente em dependências longas como as aspas. Não foi testado: ficou fora do escopo.
- **"Por que Glorot?"** Mantém a variância do sinal na ida e na volta, e deixa o maior autovalor de $W_{hh}$ perto de 1. Com pesos de 0,01·N(0,1), como no `min-char-rnn.py`, a memória encolheria ~9× por passo; com N(0,1), a tanh saturaria (C12).

## Referências

As referências citadas no CONCEITOS.md, por assunto:

- **Modelagem por caractere, BPTT, amostragem:** Karpathy, *The Unreasonable Effectiveness of Recurrent Neural Networks* (2015), e o gist `min-char-rnn.py` (C01, C02, C04, C05, C07, C08, C09, C11, C16).
- **Livro-texto:** Goodfellow, Bengio e Courville, *Deep Learning*:
  - 3.13: entropia (C07);
  - 4.1: estabilidade numérica (C06);
  - 5.2 e 7.8: overfitting e parada antecipada (C15);
  - 5.3: validação (C03);
  - 6.2.2.3: softmax (C02, C06, C07);
  - 8.1.3: mini-batches (C17);
  - 8.4: inicialização (C12);
  - 10.1 e 10.2: equações da RNN (C05);
  - 10.2.2: gradiente na RNN (C08);
  - 10.7: dependências longas (C10);
  - 11.5: depuração e gradcheck (C13).
- **BPTT truncado:** Williams e Peng (1990) (C09).
- **Gradientes que explodem ou somem, e clipping:** Pascanu, Mikolov e Bengio, *On the difficulty of training recurrent neural networks* (2013) (C10, C11).
- **Inicialização:** Glorot e Bengio (2010), seção 4.2.1 (C12).
- **Otimizadores:** Duchi, Hazan e Singer, Adagrad (2011); Kingma e Ba, Adam (2014) (C14).
- **Gradcheck:** Stanford CS231n, *Neural Networks Part 3* (C13).
- **Temperatura:** Hinton, Vinyals e Dean, *Distilling the Knowledge in a Neural Network* (2015) (C16).
- **Aula da disciplina:** Lucídio Cabral, *Introdução às Redes Neurais* (perceptron, MLP, backpropagation, redes recorrentes), adaptada do material de Daniel Aloise e do curso CS188 de Berkeley.

## De onde vem cada número

- **Tabelas dos experimentos:** [RELATORIO.md](RELATORIO.md) e `relatorio/E0x.md`.
- **Probabilidades dos slides 1, 2 e 16:** calculadas com `runs/E09-final-s1/best.npz`, passando o texto pelo `SingleRNN.step` a partir de uma quebra de linha.
- **Distribuições por temperatura (slide 15):** `apply_temperature` nos logits depois de "Once ".
- **Contagem de aspas:** 40 amostras de 600 caracteres por temperatura (seeds 1 a 40, prime "Once upon a time"); conta os parágrafos com aspas que abrem e fecham em ordem, sem o último parágrafo de cada amostra, que pode ter sido cortado no meio. A mesma conta na validação do TinyStories dá 3.895 de 3.903.
- **Testes:** `python -m unittest discover -s tests`, 262 testes, todos passando em 13/12/2026.
