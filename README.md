# Trabalho 2 - IA (CEFET-MG Divinópolis, 2026/2)

**Aprendizado de Máquina e Computação Natural** - Prof. Tiago Alves de Oliveira

**Grupo:** Ádrian Henrique de Abreu Paiva e Heitor Francisco Costa Xavier

| Parte | Tema | Estado |
|---|---|---|
| 1 | Aprendizado supervisionado (DT, KNN, SVM, Random Forest, AdaBoost): posição de jogadores da NBA | código e resultados prontos; relatório a escrever |
| 2 | Caixeiro Viajante (problema nº 1 da lista) com AG, Enxame (ACO) e CLONALG | código e resultados prontos; relatório a escrever |

---

## Requisitos e instalação

Python 3.10+. Testado com Python 3.13.4, scikit-learn 1.7.2, pandas 2.3.3, NumPy 2.3.5 e matplotlib 3.10.3, numa máquina com 8 núcleos. Outras versões podem mudar os resultados na terceira casa decimal.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Todos os comandos partem da raiz do repositório; nenhum caminho absoluto é usado.

## Estrutura

```
data/              README.md (origem, licença, download) e raw/ (CSVs, não versionados)
data/instances/    instâncias da Parte 2 (tsptw_n10/n50/n100.json)
src/supervised/    preprocess.py  eda.py  evaluate.py  arvore.py  train_models.py
src/optimization/  problem.py  instances.py  operators.py  genetic.py  swarm.py  immune.py
                   baselines.py  config.py  calibration.py  experiment.py  analysis.py
results/           tables/ (CSVs/JSON) e figures/ (PNG/PDF) gerados pelos scripts
                   (prefixo p1_ = Parte 1, p2_ = Parte 2); raw/ = execuções brutas da Parte 2
reports/           parte2_texto_relatorio.md (rascunho do texto da Parte 2 para o relatório)
tests/             test_preprocess.py (Parte 1)  test_problem.py  test_algorithms.py (Parte 2)
```

---

## Parte 1 - Prever a posição de um jogador da NBA

### Base de dados
Resumo; origem, dicionário, filtros e como baixar em [`data/README.md`](data/README.md).

- **Base:** NBA Stats (1947-present), Kaggle, de Sumitro Datta (`sumitrodatta`); licença CC0 (domínio público); dados coletados do Basketball-Reference.
- **Tarefa:** classificação com 5 classes: posição (PG, SG, SF, PF, C) de um jogador numa temporada.
- **Tamanho final:** 15.545 jogador-temporadas, 2.633 jogadores, temporadas 1980-2026. Classes quase balanceadas (cerca de 20% cada).
- **Atributos (43, todos numéricos):** 21 médias por jogo, 20 estatísticas avançadas e altura (cm) e peso (kg). A base traz altura em polegadas e peso em libras; o código converte.
- **Limitação de coleta:** a posição é um rótulo humano (do Basketball-Reference), e o significado das posições mudou ao longo das décadas.

### Decisões metodológicas
| Decisão | Justificativa |
|---|---|
| Período 1980-2026, só NBA | A posição só é confiável a partir de 1980; a temporada 2027 está em andamento. |
| Uma linha por jogador-temporada | Quem foi trocado de time tem linhas por equipe e uma agregada (`2TM`...). Fica só a agregada. |
| ≥ 20 jogos e ≥ 10 min/jogo | Médias de poucos jogos são ruidosas. O funil (linhas e jogadores após cada filtro, de 33.780 a 15.545 linhas) é impresso por `python -m src.supervised.eda`. |
| **Divisão treino/teste agrupada por jogador** (75/25, estratificada) | O mesmo jogador aparece em várias temporadas. Sem o agrupamento ele estaria no treino e no teste e o resultado seria inflado. Teste: 3.921 linhas, 658 jogadores inéditos. |
| CV `StratifiedGroupKFold(5)` no treino | Mesmo agrupamento por jogador dentro da validação. |
| `Player Play By Play` **não usado** | Traz o % de minutos em cada posição: vazamento do alvo. |
| Imputação (mediana + indicador de ausência) e escalonamento em `Pipeline`/`ColumnTransformer` | Ajustados só nos folds de treino (sem *data leakage*). Escalonamento só em KNN e SVM. |
| Seleção de hiperparâmetros | `GridSearchCV`, métrica F1 macro, só no treino. O teste é usado uma vez, ao final. |
| Grades ampliadas após a 1ª rodada | Alguns ótimos caíam no limite da grade; ampliamos KNN (k até 161), SVM linear (C de 0,01 a 3) e AdaBoost (até 1000 estimadores). |
| Semente | `SEED = 42` em todo o código. |

### Como executar
```bash
python -m src.supervised.eda             # EDA: figuras em results/figures e números no terminal
python -m src.supervised.train_models    # os 5 modelos + experimento de escalonamento (~15 min)
python -m pytest -q tests                # testes do pré-processamento (9)
```
O AdaBoost é o passo mais lento (cerca de 10 min nesta máquina, com 8 núcleos).

### EDA (resumo)
Figuras em `results/figures/eda_*.png`; os números citados abaixo são impressos no terminal por `python -m src.supervised.eda`.

- **Tipos de variáveis:** os 43 atributos são todos numéricos (contagens, médias, percentuais e taxas); o alvo `pos` é categórico (5 classes). Colunas categóricas da base (`player`, `team`, `lg`) não entram como atributo (identificam o jogador ou o time e favoreceriam memorização), então não há codificação de categorias.
- **Alvo balanceado** (19,4% a 20,7% por posição); por isso F1 macro e acurácia andam juntos.
- **Ausentes:** `x3p_percent` (8,1%, jogadores sem tentativas de 3), `start_rate` (2,5%, jogos como titular sem registro em parte das temporadas) e `ft_percent` (0,01%). O indicador de ausência preserva a informação (por exemplo, pivôs que não arriscam de 3).
- **Duplicidades:** 0 após manter uma linha por jogador-temporada.
- **Separação das posições** (`eda_posicao_vs_atributos.png`): altura, peso, rebotes e tocos crescem de PG a C; assistências caem; tentativas de 3 caem para PF e, sobretudo, para o pivô.
- **Extremos:** mantidos (estrelas com estatísticas altas e jogadores muito altos ou baixos são legítimos, e não erro de coleta). Árvores e ensembles são robustos a eles, e KNN/SVM recebem escalonamento. Só 4 atributos têm mais de 5% de outliers pela regra de 1,5 × IQR: tocos por jogo (8,4%), % de tocos (5,5%), VORP (5,4%) e assistências por jogo (5,3%); o gráfico omite os outliers para ficar legível.
- **Mudança de era:** tentativas de 3 por jogo passam de 0,35 (anos 80) para 3,41 (2020-2026).

### Resultados no **teste** (jogadores inéditos)
Arquivos: `results/tables/p1_teste.csv` (teste), `p1_cv.csv` (validação cruzada), `p1_melhores_params.json` (hiperparâmetros escolhidos) e, como figura, `results/figures/p1_matrizes_confusao.png`.

| Modelo | CV: F1 macro (média ± dp) | Acurácia | Precisão macro | Revocação macro | **F1 macro** | ROC-AUC (OvR macro) | Hiperparâmetros escolhidos |
|---|---|---|---|---|---|---|---|
| Árvore de Decisão | 0,705 ± 0,003 | 0,705 | 0,704 | 0,699 | 0,700 | 0,926 | entropia, profundidade 8, folha ≥ 50 |
| KNN | 0,669 ± 0,013 | 0,679 | 0,674 | 0,673 | 0,673 | 0,919 | k = 41, pesos por distância |
| SVM | 0,762 ± 0,006 | **0,760** | **0,757** | **0,756** | **0,756** | 0,931 | kernel linear, C = 0,1 |
| Random Forest | 0,740 ± 0,009 | 0,742 | 0,740 | 0,739 | 0,739 | **0,946** | 300 árvores, profundidade 12, folha ≥ 10 |
| AdaBoost | 0,730 ± 0,016 | 0,726 | 0,721 | 0,722 | 0,721 | 0,932 | base profundidade 3, taxa 0,1, 200 estimadores |

Referência: chutar ao acaso numa base com 5 classes equilibradas acerta cerca de 20%.

### Investigação dos hiperparâmetros (validação cruzada, F1 macro)
Para cada valor testado, o melhor F1 macro da validação cruzada entre as demais combinações da grade. Em negrito, o valor escolhido. Esse resumo é impresso por `python -m src.supervised.train_models`; o AdaBoost também tem a figura `results/figures/p1_adaboost.png`.

| Modelo | Hiperparâmetro | Valor testado: F1 macro (CV) |
|---|---|---|
| Árvore de Decisão | profundidade máxima | 3: 0,656 · 5: 0,683 · **8: 0,705** · 12: 0,703 · sem limite: 0,703 |
| Árvore de Decisão | critério de divisão | **entropia: 0,705** · gini: 0,694 |
| KNN | k (nº de vizinhos) | 3: 0,603 · 5: 0,626 · 11: 0,653 · 21: 0,661 · **41: 0,669** · 81: 0,666 · 161: 0,666 |
| KNN | pesos | **distância: 0,669** · uniforme: 0,667 |
| SVM | kernel linear, C | 0,01: 0,757 · 0,03: 0,762 · **0,1: 0,762** · 0,3: 0,759 · 1: 0,760 · 3: 0,759 |
| SVM | kernel RBF, C | 0,3: 0,744 · 1: 0,749 · 3: 0,740 · 10: 0,724 |
| Random Forest | nº de árvores | 100: 0,738 · **300: 0,740** |
| Random Forest | profundidade máxima | 6: 0,723 · **12: 0,740** · sem limite: 0,738 |
| Random Forest | mínimo de amostras por folha | 1: 0,738 · 3: 0,738 · **10: 0,740** |
| AdaBoost | nº de estimadores | 50: 0,719 · **200: 0,730** · 500: 0,723 · 1000: 0,711 |
| AdaBoost | taxa de aprendizado | **0,1: 0,730** · 0,5: 0,717 · 1,0: 0,686 |
| AdaBoost | profundidade da árvore-base | 1: 0,702 · 2: 0,721 · **3: 0,730** |

- **Árvore:** ir de profundidade 3 para 8 melhora bastante; além disso o resultado estabiliza, porque o mínimo de 50 amostras por folha já limita o sobreajuste. Entropia foi um pouco melhor que Gini.
- **KNN:** com k pequeno (3) a decisão depende de poucos vizinhos e é ruidosa (0,603); o resultado melhora até k ≈ 41 e depois estabiliza.
- **SVM:** comparamos duas configurações com justificativas diferentes: kernel **linear** (fronteiras simples, adequadas se as posições se separam de forma quase linear por tamanho e papel em quadra) e kernel **RBF** (fronteiras curvas, mais flexíveis). O linear venceu em todos os valores de C; no RBF, C alto piora (0,724 com C = 10), sinal de sobreajuste.
- **Random Forest:** 300 árvores ganham só 0,002 de 100, porque a média de muitas árvores já se estabilizou; limitar a profundidade a 6 piora (0,723), ou seja, árvores rasas demais subajustam.
- **AdaBoost:** taxa de aprendizado alta (1,0) e estimadores demais (1000) pioram, porque o treinamento sequencial passa a se ajustar a exemplos difíceis ou ruidosos; árvores-base de profundidade 3 funcionam melhor que tocos (profundidade 1).

### Análise crítica

**(a) Qual modelo foi melhor e segundo qual métrica?** A **SVM linear** teve o melhor F1 macro (0,756), a melhor acurácia (0,760), a melhor precisão e a melhor revocação. Já o **ROC-AUC** (qualidade do ranqueamento das classes) foi maior na **Random Forest** (0,946 contra 0,931). O "melhor" depende da métrica. O teste tem 3.921 linhas, então a incerteza da acurácia é de cerca de ±0,7 ponto: a diferença da SVM para a Random Forest (≈ 1,7 ponto de F1) é pequena. Validação cruzada e teste dão a mesma ordem dos modelos.

**(b) Random Forest e AdaBoost superaram a árvore individual?** Sim, tanto na CV (+3,4 e +2,5 pontos de F1) quanto no teste (+3,9 e +2,2). A árvore sozinha tem variância alta; a **Random Forest** treina árvores em amostras diferentes (*bagging*) e com atributos sorteados em cada divisão, e agrega por votação, o que reduz essa variância. O **AdaBoost** treina árvores rasas em sequência: cada nova árvore dá mais peso aos exemplos que as anteriores erraram, e o voto final pondera cada árvore pelo seu desempenho. **Isso não significa que ensembles sejam sempre melhores**: a SVM linear, um modelo único, ganhou dos dois. A árvore já recebe de graça uma divisão forte (a altura), o que reduz a vantagem dos ensembles.

**(c) Como o pré-processamento influenciou KNN e SVM?** Comparamos os mesmos hiperparâmetros com e sem `StandardScaler` (`results/tables/p1_escala.csv`, `figures/p1_escala.png`).

| | CV: F1 | Teste: F1 |
|---|---|---|
| KNN com escala | 0,669 | 0,673 |
| KNN sem escala | 0,737 | 0,720 |
| SVM (rbf) com escala | 0,749 | 0,741 |
| SVM (rbf) sem escala | 0,738 | 0,732 |

- **SVM:** o escalonamento ajuda pouco (+0,9 ponto no teste, +1,1 na CV).
- **KNN:** o escalonamento **piorou** o resultado (-4,7 pontos no teste). Uma explicação provável (não testada isoladamente): sem escala, altura (≈ 200 cm) e peso (≈ 100 kg) têm valores muito maiores que os demais atributos e dominam a distância; como são justamente os atributos mais informativos, isso ajuda. Com escala, todos os 43 atributos pesam igual, inclusive vários redundantes ou ruidosos, e a distância perde poder de discriminação. Os hiperparâmetros foram escolhidos com escala, então o resultado sem escala é, se algo, conservador.
- **Cuidado:** sem escala, o resultado depende da unidade escolhida (altura em cm vale ~200; em polegadas, ~78), então "sem escala" não é um ponto de comparação neutro. O escalonamento não é uma resposta universal: o efeito depende dos dados e do algoritmo.
- **Imputação:** os indicadores de ausência preservam a informação "nunca arriscou de 3", e a mediana não distorce os extremos.

**(d) Limitações que permanecem.**
- *Mudança de era:* a divisão é por jogador, e não por tempo, então treino e teste misturam décadas. Não testamos generalização para uma era futura, e o papel das posições mudou (mais arremessos de 3, menos pivôs tradicionais).
- *Rótulo difuso:* posições são convenções, e não fronteiras físicas. De 95% (KNN) a 98,5% (SVM) dos erros são entre posições vizinhas (PG-SG, SG-SF, SF-PF, PF-C); um armador quase nunca é confundido com um pivô. Parte do "erro" é ambiguidade real da posição.
- *Altura e peso são constantes por jogador* (listadas na carreira) e não medem desempenho. Elas são o atributo mais importante (a primeira divisão da árvore), então o modelo depende bastante do corpo do jogador.
- *Teste único:* uma divisão e uma semente; diferenças abaixo de ~1 ponto não são conclusivas. Não repetimos com outras sementes.
- *Fonte única:* rótulos e estatísticas vêm do mesmo site, então a base não é uma validação independente.
- *Ajuste da busca:* uma checagem manual fora das grades (script descartável, não incluído) confirmou que `min_samples_leaf` = 50 (árvore) e = 10 (floresta) são ótimos reais, e não limites da grade: valores maiores pioram a validação cruzada (árvore com 100: 0,691; floresta com 25: 0,733).

**Interpretação da árvore.** A árvore escolhida pela busca (profundidade 8, 122 folhas) é grande demais para ler. Por isso a figura `results/figures/p1_arvore.png` é uma **versão simplificada**, treinada à parte com profundidade 3 (8 folhas, desenhada inteira), que perde pouco: F1 macro de 0,656 na validação cruzada e 0,675 no teste, contra 0,700 da árvore completa. A árvore completa está em `results/figures/p1_arvore_completa.pdf` (vetorial, para dar zoom; nos níveis mais profundos as caixas se sobrepõem). Como ler a versão simplificada: responde-se a pergunta de cada caixa, "sim" desce pela esquerda e "não" pela direita, e a caixa colorida no fim é a posição prevista.
- A primeira pergunta é a **altura** (≤ 199 cm), que separa os jogadores baixos (PG/SG) dos altos (PF/C).
- Entre os baixos (≤ 194 cm), a **% de assistências** distingue armadores (> 19,3%: 86% são PG) de alas-armadores (≤ 19,3%: 65% são SG).
- Entre 199 e 204 cm, a **% de rebotes** separa SF (≤ 11,6%) de PF (> 11,6%).
- Acima de 210 cm, a árvore prevê pivô (81% dos casos).

As regras refletem o senso comum do basquete: altura e rebotes definem o "garrafão"; assistências definem o "perímetro". Folhas com 46% a 65% de pureza (por exemplo, PF com 46%) mostram que a versão simplificada ainda confunde posições vizinhas, o que a árvore completa corrige em parte.

---

## Parte 2 - Caixeiro Viajante com janelas de tempo

### Problema escolhido

**Problema 1 da lista oficial — "Caixeiro Viajante (TSP) para 10–100 cidades com restrições
(janelas de tempo, cidades obrigatórias)".** Objetivo: minimizar distância/atrasos.

Resolvido com três métodos implementados pelo grupo, sobre **as mesmas instâncias e o mesmo
avaliador** (`src/optimization/problem.py`):

| Método | Arquivo | Variante |
|---|---|---|
| Algoritmo Genético | `src/optimization/genetic.py` | torneio, Linear Order Crossover (LOX), mutação inversão/troca/inserção, elitismo |
| Inteligência de Enxame | `src/optimization/swarm.py` | ACO (Elitist Ant System com limites de feromônio) |
| Sistema Imunológico | `src/optimization/immune.py` | CLONALG (seleção clonal + hipermutação + metadinâmica) |

Nenhuma biblioteca de meta-heurísticas é usada; apenas NumPy, SciPy (testes estatísticos),
pandas e matplotlib.

### Proposta técnica (resumo)

- **Instâncias:** `tsptw_n10`, `tsptw_n50`, `tsptw_n100` (10, 50 e 100 cidades + depósito),
  geradas por `src/optimization/instances.py` com sementes 101, 202 e 303 e salvas em
  `data/instances/*.json`. Janelas geradas em torno de uma rota de referência, portanto toda
  instância tem pelo menos uma solução viável conhecida. 25% das cidades são obrigatórias
  (janela rígida). A largura das janelas (0,20) foi fixada num piloto, antes dos experimentos finais.
- **Variáveis / representação:** permutação das cidades 1..n (a rota começa e termina no depósito).
- **Objetivo (minimizar):** custo original `C = distância + atraso nas cidades de janela flexível`.
- **Restrições:** (i) cada cidade exatamente uma vez; (ii) nenhuma cidade obrigatória visitada
  após o fim da janela. A (i) é garantida pelos operadores; a (ii) é tratada por penalidade
  `P = 1000·(nº de obrigatórias atrasadas) + 10·(atraso total nelas)`, igual para os três
  métodos. Os algoritmos minimizam `F = C + P`; `C`, `P` e a viabilidade são sempre
  reportados separadamente.
- **Parada / orçamento comum:** 5.000, 25.000 e 50.000 avaliações da função objetivo por
  execução (n = 10, 50, 100). Toda solução completa avaliada conta: população inicial,
  filhos, formigas, clones e anticorpos novos.
- **Execuções:** 10 por algoritmo e instância, sementes 0–9.
- **Referências:** solução aleatória, vizinho mais próximo, menor prazo (EDD), rota de
  referência do gerador e **ótimo exato por força bruta** em `tsptw_n10` (10! = 3.628.800 rotas).

### Como executar

```bash
# (opcional) regerar as instâncias -- já estão versionadas em data/instances/
python -m src.optimization.instances

# testes do avaliador, das restrições e dos algoritmos (31 testes, ~15 s)
python -m pytest -q tests/test_problem.py tests/test_algorithms.py

# (opcional) calibração piloto dos hiperparâmetros (~3 min) -> results/tables/p2_calibracao.csv
python -m src.optimization.calibration

# experimento completo: 3 algoritmos x 3 instâncias x 10 sementes (~7 min)
python -m src.optimization.experiment
#   teste rápido: python -m src.optimization.experiment --quick
#   subconjunto:  python -m src.optimization.experiment --instances tsptw_n50 --algorithms ACO --seeds 0 1

# tabelas e figuras a partir de results/raw/
python -m src.optimization.analysis
```

Resultados oficiais gerados num notebook Intel Core i5-13420H, Windows, Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 e matplotlib 3.11.2. Uma reexecução em Linux com Python 3.13 deu exatamente os mesmos valores nas 90 execuções (só os tempos mudam). O experimento completo leva cerca de 7 min nessa máquina (o ACO em n = 100 é o passo mais lento). `--quick` grava arquivos `*_quick` separados, que não devem ser versionados.

### Interpretação do enunciado e adesão aos Apêndices A e B

- **"Cidades obrigatórias":** no TSP todas as cidades já são visitadas, então "obrigatória" foi
  modelada como cidade cuja janela de tempo **não pode** ser violada (janela rígida). Nas demais o
  atraso é permitido, mas entra no custo ("minimizar distância/atrasos").
- **Apêndice A, problema 1:** representação comum por permutação (adotada); ACO com probabilidades
  de transição entre cidades (adotado); AG com operadores compatíveis com permutação (adotado: LOX e
  mutações por inversão/troca/inserção); CLONALG com troca/inversão de segmentos (adotado, mais a
  inserção). **Alteração:** o "reparo de janelas" sugerido para o CLONALG não foi implementado como
  reparo determinístico, para não dar a um só método um mecanismo que os outros não têm; as
  violações são tratadas pela mesma penalidade nos três, e a inserção na hipermutação permite
  antecipar cidades atrasadas.
- **Apêndice B:** (1) instâncias com entradas, tamanho, gerador, restrições e semente registrados em
  `data/instances/*.json`; (2) interface `decode()` / `evaluate()` em `problem.py` (`evaluate()`
  devolve objetivo e violações; não há `repair()` porque nenhum operador gera rota inválida);
  (3) AG com cruzamento específico (LOX), ACO e CLONALG com hipermutação específica;
  (4) testes de solução conhecida (instância de 3 cidades calculada à mão), solução inválida,
  reexecução com semente registrada e checagem de restrições (`tests/`; "solução reparada" não se
  aplica, pois não há reparo); (5) orçamento comum, 10 execuções, valor bruto, % de viabilidade,
  custo computacional e convergência; (6) esta seção documenta as escolhas e alterações.

### Sementes e parâmetros

Tudo está em `src/optimization/config.py` (fixado antes dos experimentos finais):

- Instâncias: sementes 101, 202, 303; meia-largura da janela = 0,20 × duração da rota de
  referência; 25% de cidades obrigatórias.
- Execuções: sementes 0–9. Calibração piloto: sementes 998 e 999 (não reutilizadas).
- **AG:** população 50, torneio k = 5, LOX com pc = 0,9, mutação pm = 0,5, elitismo 2.
- **ACO:** 20 formigas, α = 1, β = 3, ρ = 0,1, κ = 0, peso elitista 5, τ_min = 0,01·τ_max.
- **CLONALG:** N = 50, n = 10 selecionados, β = 0,5, ρ = 3, até 5 mutações por clone,
  d = 5 substituídos por geração.

### Saídas

| Arquivo | Conteúdo |
|---|---|
| `results/raw/p2_runs_<inst>.csv` | uma linha por execução (F, C, distância, atrasos, viabilidade, tempo, avaliações, rota) |
| `results/raw/p2_curves_<inst>.csv` | melhor F e melhor custo viável ao longo das avaliações |
| `results/raw/p2_log_experimento.txt` | ambiente (Python, NumPy, sistema) e uma linha por execução |
| `results/tables/p2_resultados.md` | todas as tabelas do relatório |
| `results/tables/p2_melhores_solucoes.csv` | melhor rota de cada algoritmo em cada instância (custo, viabilidade) |
| `results/tables/p2_calibracao.csv` | calibração piloto dos hiperparâmetros |
| `results/tables/p2_resumo_metaheuristicas.csv` | melhor, média, desvio, mediana, IQR, % viáveis, tempo |
| `results/tables/p2_testes_estatisticos.csv` | Kruskal-Wallis + Mann-Whitney com correção de Holm |
| `results/figures/p2_convergencia*.png` | curvas de convergência por avaliações |
| `results/figures/p2_boxplot_final.png` | distribuição dos resultados finais |
| `results/figures/p2_melhor_rota_<inst>.png` | melhor rota encontrada em cada instância |

### Resultados (10 execuções por método; todas as soluções finais viáveis)

| Instância | Método | Melhor C | Média ± desvio | Mediana | Tempo médio (s) |
|---|---|---|---|---|---|
| n = 10 | AG | 379,86 | 381,63 ± 3,72 | 379,86 | 0,28 |
| n = 10 | ACO | 379,86 | 379,86 ± 0,00 | 379,86 | 0,14 |
| n = 10 | CLONALG | 379,86 | 383,39 ± 4,56 | 379,86 | 0,14 |
| n = 50 | AG | 761,82 | 855,42 ± 176,58 | 794,98 | 1,68 |
| n = 50 | ACO | 831,45 | 842,29 ± 8,63 | 840,21 | 4,31 |
| n = 50 | CLONALG | 729,89 | 787,79 ± 44,18 | 778,43 | 1,06 |
| n = 100 | AG | 1.354,48 | 1.445,87 ± 88,90 | 1.420,36 | 4,35 |
| n = 100 | ACO | 1.486,87 | 1.519,61 ± 24,59 | 1.513,44 | 33,34 |
| n = 100 | CLONALG | 1.285,43 | 1.456,47 ± 89,48 | 1.468,35 | 3,16 |

- Em n = 10 o ótimo exato (379,86) foi atingido em 10/10 execuções pelo ACO, 8/10 pelo AG e 6/10 pelo CLONALG.
- Em n = 50 e n = 100, vizinho mais próximo e EDD não encontram solução viável; a rota de referência custa 1.146,9 e 2.287,3. As três meta-heurísticas a melhoram em 25% a 37% (média).
- O ACO encontra uma solução viável em 3 a 4 avaliações e é o mais estável, mas estagna; AG e CLONALG precisam de ~1.700 (n = 50) e ~5.300 (n = 100) avaliações para a primeira solução viável, porém terminam com mediana melhor que a do ACO com o orçamento completo.
- Kruskal-Wallis + Mann-Whitney/Holm: diferenças significativas só em CLONALG < ACO (n = 50) e AG < ACO (n = 100); AG e CLONALG não diferem.
- Discussão completa e texto para o relatório: `reports/parte2_texto_relatorio.md`.


---

## Pendências antes da entrega (prazo: 07/12/2026)
- [ ] Preencher os nomes do grupo.
- [ ] Apresentar a base e a proposta da Parte 2 ao professor.
- [ ] Parte 2, relatório de 6 a 10 páginas em PDF, repositório público e tag `v1.0-submissao`.
