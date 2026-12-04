# Texto do relatório — Parte 2 e Experimentos de otimização

> Rascunho pronto para colar no relatório (seções 3 e 4 do enunciado). Os números vêm de
> `results/tables/p2_resultados.md`. As figuras estão em `results/figures/`.

---

## 3. Parte 2 — Computação Natural

### 3.1 Problema escolhido

Problema **1** da lista oficial: **"Caixeiro Viajante (TSP) para 10–100 cidades com restrições
(janelas de tempo, cidades obrigatórias)"**, com o objetivo de minimizar distância e atrasos. O
problema foi tratado como um TSP com janelas de tempo (TSPTW), em que parte das cidades tem
janela rígida (cidades obrigatórias) e as demais têm janela flexível.

### 3.2 Formulação matemática

**Instância.** Um depósito 0 e um conjunto de cidades V = {1, …, n}, com coordenadas no plano
[0,100]². Cada cidade i tem janela de atendimento [e_i, l_i] e tempo de serviço s_i. A distância
d_ij é euclidiana e o tempo de viagem é igual à distância (velocidade unitária). O subconjunto
M ⊂ V reúne as cidades obrigatórias, cujas janelas são rígidas.

**Variável de decisão e representação.** A solução é uma permutação π = (π_1, …, π_n) de V. A
rota sai do depósito no instante 0, visita as cidades na ordem de π e volta ao depósito. A mesma
representação é usada pelos três métodos.

**Simulação da rota** (com π_0 = 0):

- chegada: a_k = t_{k−1} + d(π_{k−1}, π_k), com t_0 = 0;
- início do atendimento: b_k = max(a_k, e_{π_k}). Quem chega cedo espera;
- atraso: δ_k = max(0, b_k − l_{π_k});
- saída: t_k = b_k + s_{π_k}.

**Função objetivo original (minimizar):**

  C(π) = Σ_{k=0}^{n} d(π_k, π_{k+1}) + λ · Σ_{k: π_k ∉ M} δ_k,  com π_{n+1} = 0 e λ = 1.

Com λ = 1, uma unidade de atraso numa cidade flexível custa o mesmo que uma unidade de distância.

**Restrições.**

1. Cada cidade é visitada exatamente uma vez. Os operadores de todos os métodos garantem isso,
   e o avaliador verifica.
2. Nenhuma cidade obrigatória pode ser atendida depois do fim da janela: δ_k = 0 para π_k ∈ M.

**Tratamento das restrições.** A restrição (2) é tratada por penalidade, com a mesma regra para
os três métodos:

  P(π) = 1000 · |{k : π_k ∈ M, δ_k > 0}| + 10 · Σ_{k: π_k ∈ M} δ_k,  F(π) = C(π) + P(π).

Os algoritmos minimizam F. Os resultados reportam C, P e a viabilidade separadamente: uma solução
é viável se e somente se é uma permutação válida e P = 0. Assim, o custo original nunca fica
escondido pela penalidade.

**Cálculo verificável.** O avaliador `evaluate()` (`problem.py`) devolve distância, atrasos
flexíveis e rígidos, C, P, F, viabilidade e a lista de violações. Uma segunda implementação,
vetorizada e independente (`fitness_batch()` em `baselines.py`), é comparada com ele nos testes
automáticos. Os testes também cobrem uma instância de 3 cidades calculada à mão.

### 3.3 Instâncias e critério de parada

As instâncias são sintéticas e reprodutíveis (`instances.py`):

1. As n cidades são sorteadas uniformemente em [0,100]², com o depósito no centro, e
   s_i ~ U{1,…,5}.
2. Constrói-se uma rota de referência: vizinho mais próximo seguido de n/5 inversões aleatórias.
3. As janelas são centradas nos horários de chegada dessa rota, com meia-largura
   U(0,5; 1,5) × 0,20 × duração da rota.
4. Sorteiam-se 25% das cidades como obrigatórias.

Por construção, a rota de referência é viável. Ela serve como **solução sabidamente viável**,
exigida pelos critérios de validação.

A largura das janelas (0,20) foi fixada num teste piloto, antes dos experimentos finais: com
janelas mais estreitas (0,08) quase só a ordem da rota de referência era viável e sobrava pouco
espaço para otimizar a distância. As instâncias e os orçamentos não foram alterados depois de
rodar os experimentos finais.

| Instância | n | Obrigatórias | Semente | Orçamento (avaliações) |
|---|---|---|---|---|
| tsptw_n10 | 10 | 2 | 101 | 5.000 |
| tsptw_n50 | 50 | 12 | 202 | 25.000 |
| tsptw_n100 | 100 | 25 | 303 | 50.000 |

O critério de parada é o esgotamento do orçamento de avaliações da função objetivo, igual para os
três métodos em cada instância. Cada solução completa avaliada consome uma unidade. Isso inclui a
população inicial, os filhos do AG, as rotas das formigas, os clones e os anticorpos novos do
CLONALG. A interface segue o Apêndice B: `decode()` converte o candidato interno em rota (a
identidade, já que os três métodos usam permutações), `evaluate()` devolve objetivo e violações, e
não há `repair()` porque nenhum operador gera rota inválida. Uma classe única (`Evaluator`) conta as avaliações e registra a curva de convergência,
o que impede que um método use mais avaliações que outro. No AG, um filho idêntico ao pai (sem
cruzamento e sem mutação) reaproveita o fitness já conhecido e não consome orçamento.

### 3.4 Algoritmo Genético

| Componente | Escolha | Justificativa |
|---|---|---|
| Codificação | permutação | representação natural de rota; sem decodificação |
| Inicialização | 50 permutações aleatórias | mesma partida "cega" do CLONALG |
| Seleção | torneio k = 5 | pressão seletiva ajustável e insensível à escala de F (que varia em ordens de grandeza por causa da penalidade) |
| Cruzamento | Linear Order Crossover (LOX), pc = 0,9 | sempre gera permutação válida; preserva a posição absoluta das cidades |
| Mutação | inversão de segmento (2-opt), troca ou inserção, sorteadas; pm = 0,5 | a inversão melhora a distância; a inserção antecipa ou adia uma visita |
| Substituição | geracional com elitismo (2 melhores) | o melhor indivíduo nunca se perde |
| Parada | orçamento de avaliações | comparação justa |

**Por que LOX e não OX.** No OX clássico, as posições livres são preenchidas a partir do fim do
segmento, dando a volta na rota. Com isso, cidades que estavam no início da rota de um pai vão
para o fim da rota do filho. No TSPTW a posição define o horário de chegada, então esse
deslocamento desorganiza as janelas. O LOX preenche da esquerda para a direita e mantém as
cidades aproximadamente no mesmo trecho da rota. Na calibração piloto, com a configuração
inicial (população 100, pm = 0,3, k = 3), o OX terminou com F médio 6.283 (n = 50) e 38.757
(n = 100), contra 860 e 3.022 do LOX. Com a configuração final, os dois ficaram próximos, mas o
LOX foi mais estável.

### 3.5 Inteligência de Enxame — ACO

**Adequação.** O ACO foi escolhido em vez do PSO porque a solução é uma sequência. O ACO
**constrói** a rota cidade a cidade, sorteando só entre as cidades ainda não visitadas, então toda
formiga produz uma permutação válida sem arredondamento nem reparo. Um PSO exigiria uma
transformação de posição contínua em permutação (por exemplo, random keys), que o enunciado
considera insuficiente se não for bem analisada.

- **Espaço de construção:** grafo completo dirigido sobre {0} ∪ V. O feromônio τ_ij fica na
  aresta i → j. A aresta é dirigida porque, com janelas de tempo, a ordem i → j e a ordem j → i
  não são equivalentes.
- **Informação heurística (dinâmica):** η_j = 1 / (ε + [max(t + d_ij, e_j) − t] + κ·folga_j).
  O termo entre colchetes é o tempo até começar a atender j, somando viagem e espera, e por isso
  já leva em conta as janelas. Testou-se também o termo de folga (l_j − início_j), que prioriza
  janelas prestes a fechar, mas ele piorou os resultados na calibração (F médio 2.497 com κ = 0,5
  contra 1.520 com κ = 0, em n = 100). Adotou-se κ = 0.
- **Probabilidade de transição:** p_ij = τ_ij^α η_j^β / Σ_{u não visitado} τ_iu^α η_u^β, com
  α = 1 e β = 3.
- **Atualização:** evaporação τ ← (1 − ρ)τ com ρ = 0,1. Cada uma das 20 formigas deposita 1/F da
  sua rota, e a melhor rota global deposita mais 5/F* (Elitist Ant System). τ é limitado a
  [0,01·τ_max, τ_max], com τ_max = 1/(ρF*), como no MAX-MIN Ant System, para evitar estagnação.
- **Custo:** cada formiga que completa uma rota consome uma avaliação. A simulação parcial de
  tempo usada na heurística não calcula a função objetivo e por isso não é contada (limitação
  discutida na seção 4.4).

### 3.6 Sistema Imunológico Artificial — CLONALG

| Componente | Definição |
|---|---|
| Anticorpo | permutação (mesma codificação do AG) |
| Afinidade | aff = 1/(1 + F), transformação monotônica; os resultados são reportados na escala de F |
| Seleção | os n = 10 melhores de uma população de N = 50 |
| Clonagem | o anticorpo de posto i gera N_c = round(0,5·N/i) clones (25, 12, 8, …), 72 por geração |
| Hipermutação | nº de operações = max(1, round(5·exp(−3·a))), com a ∈ [0,1] a afinidade normalizada por posto. O melhor sofre 1 operação e o pior selecionado sofre 5. Operações: inversão de segmento, troca ou inserção |
| Atualização | população + clones → ficam os N melhores |
| Metadinâmica | os d = 5 piores são substituídos por anticorpos aleatórios a cada geração (diversidade) |

**Restrições.** As três operações de hipermutação preservam a permutação, então nenhum clone
repete ou omite cidades. A viabilidade das janelas é recuperada pela seleção: clones que atrasam
cidades obrigatórias recebem penalidade, têm baixa afinidade e são descartados. A inserção permite
antecipar uma cidade atrasada, papel equivalente a um "reparo" estocástico. Não foi usado reparo
determinístico para não dar ao CLONALG um mecanismo indisponível aos outros métodos.

### 3.7 Calibração dos parâmetros

Os hiperparâmetros foram escolhidos numa calibração piloto (`calibration.py`) feita antes dos
experimentos finais. Ela usou as instâncias n = 50 e n = 100, o mesmo orçamento e duas sementes
exclusivas (998 e 999), diferentes das sementes 0 a 9 dos experimentos. Foram testadas poucas
configurações por método (tabela completa em `results/tables/p2_calibracao.csv`). A calibração é
pequena e por isso é uma limitação. O esforço de ajuste foi semelhante entre os métodos: 4
configurações no AG, 5 no ACO e 3 no CLONALG.

---

## 4. Experimentos

### 4.1 Ambiente e protocolo

- Resultados oficiais: notebook Intel Core i5-13420H, Windows, Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 e matplotlib 3.11.2; execução sequencial (1 núcleo).
- Uma reexecução em outra máquina (Linux, Python 3.13, NumPy 2.5.3) produziu exatamente os mesmos
  valores em todas as 90 execuções; só os tempos mudam.
- 3 algoritmos × 3 instâncias × 10 execuções independentes (sementes 0 a 9) = 90 execuções.
- Orçamento por execução: 5.000, 25.000 e 50.000 avaliações (n = 10, 50, 100).
- Métricas: melhor valor, média ± desvio, mediana e IQR de F, taxa de soluções viáveis, número de
  avaliações até a primeira solução viável, tempo e número de avaliações.
- Testes estatísticos: Kruskal-Wallis entre os três métodos e Mann-Whitney par a par, com
  correção de Holm (α = 5%).
- Referências: solução aleatória (média de 10), vizinho mais próximo, menor prazo primeiro (EDD),
  rota de referência do gerador e, em n = 10, o ótimo exato por força bruta (10! = 3.628.800
  rotas).

### 4.2 Resultados

**Tabela — Referências simples (C = custo original; F = C + penalidade).**

| Instância | Aleatória (F médio) | Vizinho mais próximo (F) | EDD (F) | Rota de referência (C) | Ótimo exato |
|---|---|---|---|---|---|
| n = 10 | 8.342 (0/10 viáveis) | 2.675 (inviável) | 430,7 (viável) | 395,8 | **379,86** |
| n = 50 | 192.884 (0/10) | 26.903 (inviável) | 37.513 (inviável) | 1.146,9 | — |
| n = 100 | 785.064 (0/10) | 196.012 (inviável) | 289.070 (inviável) | 2.287,3 | — |

As heurísticas construtivas simples não encontram solução viável em n = 50 e n = 100. Isso mostra
que as janelas tornam o problema não trivial.

**Tabela — Meta-heurísticas (10 execuções; todas as soluções finais foram viáveis, logo F = C).**

| Instância | Método | Melhor | Média ± desvio | Mediana (IQR) | Viáveis | Aval. até 1ª viável (média) | Tempo médio (s) |
|---|---|---|---|---|---|---|---|
| n = 10 | AG | 379,86 | 381,63 ± 3,72 | 379,86 (0,00) | 100% | 28 | 0,28 |
| n = 10 | ACO | 379,86 | **379,86 ± 0,00** | 379,86 (0,00) | 100% | 3 | 0,14 |
| n = 10 | CLONALG | 379,86 | 383,39 ± 4,56 | 379,86 (8,82) | 100% | 28 | 0,14 |
| n = 50 | AG | 761,82 | 855,42 ± 176,58 | 794,98 (63,58) | 100% | 1.719 | 1,68 |
| n = 50 | ACO | 831,45 | 842,29 ± 8,63 | 840,21 (5,94) | 100% | 4 | 4,31 |
| n = 50 | CLONALG | **729,89** | **787,79 ± 44,18** | **778,43** (75,22) | 100% | 1.628 | 1,06 |
| n = 100 | AG | 1.354,48 | **1.445,87 ± 88,90** | **1.420,36** (90,34) | 100% | 5.239 | 4,35 |
| n = 100 | ACO | 1.486,87 | 1.519,61 ± 24,59 | 1.513,44 (44,40) | 100% | 3 | 33,34 |
| n = 100 | CLONALG | **1.285,43** | 1.456,47 ± 89,48 | 1.468,35 (110,10) | 100% | 5.539 | 3,16 |

Na instância n = 10, o ótimo exato (379,86) foi atingido em 10/10 execuções pelo ACO, 8/10 pelo
AG e 6/10 pelo CLONALG. O gap médio em relação ao ótimo foi de 0%, 0,46% e 0,93%,
respectivamente. Nos testes automatizados, nenhuma execução ficou abaixo do ótimo, o que valida o
avaliador.

**Testes estatísticos.** Em n = 10 não há diferença significativa (Kruskal-Wallis, p = 0,089). Em
n = 50 (p = 0,012), só a diferença CLONALG < ACO é significativa após Holm (p = 0,008). Em
n = 100 (p = 0,028), só a diferença AG < ACO é significativa (p = 0,027). AG e CLONALG não
diferem significativamente em nenhuma instância.

**Figuras.** `p2_convergencia.png` (melhor F por avaliações, escala log, mediana e IQR),
`p2_convergencia_viaveis.png` (melhor custo viável), `p2_boxplot_final.png` e `p2_melhor_rota_tsptw_n*.png`.

### 4.3 Discussão

**Qualidade.** Em todas as instâncias, as três meta-heurísticas superaram com folga as
heurísticas simples e a rota de referência do gerador: −31% (n = 50) e −36% (n = 100) na média do
CLONALG. No problema pequeno, os três chegam ao ótimo. Nos maiores, AG e CLONALG obtêm as
melhores soluções finais, e o CLONALG encontra a melhor rota de n = 50 e de n = 100.

**Viabilidade e velocidade de convergência.** As curvas de convergência mostram dois
comportamentos distintos.

- O **ACO** encontra uma solução viável em 3 a 4 avaliações, porque sua heurística usa o horário
  de início de atendimento, que já respeita as janelas. Ele converge muito rápido: em n = 100, a
  mediana com 5.000 avaliações já é 1.587, enquanto AG e CLONALG ainda estão acima de 60.000, com
  soluções inviáveis. Depois disso, o ACO estagna. O feromônio concentra-se nas arestas da melhor
  rota e as melhorias ficam pequenas.
- **AG e CLONALG** partem de permutações aleatórias. Gastam milhares de avaliações para eliminar
  as violações (cerca de 1.700 em n = 50 e 5.300 em n = 100), mas continuam melhorando até o fim
  do orçamento e ultrapassam a mediana do ACO perto de 17.000 avaliações (n = 50) e entre 42.000 e
  46.000 avaliações (n = 100).

Logo, a conclusão depende do orçamento. Com poucas avaliações, o ACO é claramente o melhor. Com o
orçamento completo, AG e CLONALG terminam melhores.

**Robustez.** O ACO é o método mais estável (desvio de 8,6 e 24,6 contra 44 a 177 dos outros). O
AG teve uma execução ruim em n = 50 (F = 1.348,5), que explica seu desvio alto. A mediana do AG
(795) é próxima da do CLONALG (778). A dispersão maior de AG e CLONALG reflete a dependência da
partida aleatória.

**Esforço computacional.** Com o mesmo número de avaliações, o ACO foi o mais lento em tempo de
relógio (33,3 s contra 4,4 s do AG e 3,2 s do CLONALG em n = 100). Cada passo de construção
calcula probabilidades para todas as cidades ainda não visitadas (O(n²) por rota). O CLONALG foi
o mais barato por avaliação, pois só aplica poucas mutações a cada clone.

**Efeito das escolhas de projeto.** A calibração mostrou que as escolhas de representação e de
operadores pesam mais que o "tipo" de algoritmo. Trocar OX por LOX, ou desligar o termo de folga
na heurística do ACO, mudou o F médio entre 26% e 92%. Em ambos os casos, o ganho veio de
respeitar a natureza temporal do problema.

### 4.4 Limitações

- As instâncias são sintéticas, com uma instância por tamanho, e as janelas são geradas a partir
  de uma rota de referência. Os resultados não se generalizam automaticamente para benchmarks
  como os de Solomon.
- Os pesos de penalidade (1000 por cidade e 10 por unidade de atraso) são arbitrários. Em
  princípio, uma solução inviável com pouco atraso poderia ter F menor que uma viável muito
  longa. Isso não ocorreu: 100% das soluções finais foram viáveis.
- A heurística do ACO simula horários parciais durante a construção, sem que isso seja contado
  como avaliação. O ACO, portanto, usa mais informação por avaliação, o que explica parte da sua
  vantagem inicial. A comparação por avaliações não é perfeitamente equilibrada nesse aspecto.
- A calibração foi pequena (2 sementes, poucas configurações por método), e nenhum método usa
  busca local (2-opt completo), que costuma melhorar muito o TSP.
- Os tempos dependem da implementação em Python e da máquina usada.

**Possíveis melhorias:** usar benchmarks de Solomon/Dumas para TSPTW, adicionar busca local nos
três métodos com custo contabilizado, calibrar com irace ou grid maior, e criar uma versão híbrida
(inicializar AG e CLONALG com rotas do ACO).

---

## Referências sugeridas

- DE CASTRO, L. N.; VON ZUBEN, F. J. Learning and optimization using the clonal selection
  principle. *IEEE Transactions on Evolutionary Computation*, v. 6, n. 3, p. 239–251, 2002.
- DORIGO, M.; MANIEZZO, V.; COLORNI, A. Ant System: optimization by a colony of cooperating
  agents. *IEEE Transactions on Systems, Man, and Cybernetics – Part B*, v. 26, n. 1, p. 29–41, 1996.
- DORIGO, M.; STÜTZLE, T. *Ant Colony Optimization*. MIT Press, 2004.
- STÜTZLE, T.; HOOS, H. H. MAX–MIN Ant System. *Future Generation Computer Systems*, v. 16,
  n. 8, p. 889–914, 2000.
- FALKENAUER, E.; BOUFFOUIX, S. A genetic algorithm for job shop. *Proc. IEEE International
  Conference on Robotics and Automation*, 1991. (Linear Order Crossover)
- DAVIS, L. Applying adaptive algorithms to epistatic domains. *Proc. IJCAI*, 1985. (Order Crossover)
- GOLDBERG, D. E. *Genetic Algorithms in Search, Optimization and Machine Learning*.
  Addison-Wesley, 1989.
- SOLOMON, M. M. Algorithms for the vehicle routing and scheduling problems with time window
  constraints. *Operations Research*, v. 35, n. 2, p. 254–265, 1987.
