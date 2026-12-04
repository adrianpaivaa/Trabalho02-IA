# Trabalho 2 - IA (CEFET-MG Divinópolis, 2026/2)

**Aprendizado de Máquina e Computação Natural** - Prof. Tiago Alves de Oliveira

**Grupo:** _(preencher: nomes dos integrantes)_

| Parte | Tema | Estado |
|---|---|---|
| 1 | Aprendizado supervisionado (DT, KNN, SVM, Random Forest, AdaBoost): posição de jogadores da NBA | código e resultados prontos; relatório a escrever |
| 2 | Caixeiro Viajante (problema nº 1 da lista) com AG, Enxame (ACO) e CLONALG | não iniciada |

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
src/supervised/    preprocess.py  eda.py  evaluate.py  arvore.py  train_models.py
results/           tables/ (CSVs/JSON) e figures/ (PNG/PDF) gerados pelos scripts
tests/             test_preprocess.py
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

## Parte 2 - Caixeiro Viajante

_A fazer: problema nº 1 da lista ("Caixeiro Viajante (TSP) para 10-100 cidades com restrições (janelas de tempo, cidades obrigatórias)"), com AG, ACO e CLONALG implementados do zero._

## Pendências antes da entrega (prazo: 07/12/2026)
- [ ] Preencher os nomes do grupo.
- [ ] Apresentar a base e a proposta da Parte 2 ao professor.
- [ ] Parte 2, relatório de 6 a 10 páginas em PDF, repositório público e tag `v1.0-submissao`.
