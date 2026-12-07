# Trabalho 2 - IA (CEFET-MG Divinópolis, 2026/2)

**Aprendizado de Máquina e Computação Natural** - Prof. Tiago Alves de Oliveira

**Grupo:** Ádrian Paiva e Heitor Costa

## Sobre o trabalho

- **Parte 1 - Aprendizado supervisionado:** prever a posição (PG, SG, SF, PF ou C) de um jogador da NBA em uma temporada a partir das suas estatísticas, comparando Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost sob o mesmo protocolo.
- **Parte 2 - Computação natural:** problema nº 1 da lista oficial, Caixeiro Viajante com janelas de tempo e cidades obrigatórias, resolvido por um Algoritmo Genético, uma Colônia de Formigas (ACO) e o CLONALG, todos implementados pelo grupo.

A análise completa está no relatório em PDF.

## Instalação

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Todos os comandos abaixo partem da raiz do repositório.

## Dados

- **Parte 1:** base [NBA Stats (1947-present)](https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats), do Kaggle (licença CC0). Os três arquivos usados (`Player Per Game.csv`, `Advanced.csv` e `Player Career Info.csv`, cerca de 10 MB) já estão em `data/raw/`, na versão baixada em 16/11/2026. Origem, licença e filtros aplicados estão em [`data/README.md`](data/README.md).
- **Parte 2:** as três instâncias (10, 50 e 100 cidades) já estão em `data/instances/`.

## Como executar

**Parte 1** (a busca de hiperparâmetros leva cerca de 15 min em 8 núcleos):

```bash
python -m src.supervised.eda             # análise exploratória: figuras eda_*.png e números no terminal
python -m src.supervised.train_models    # os 5 modelos: tabelas p1_*, figuras p1_* e resumo da busca no terminal
```

**Parte 2** (o experimento completo leva cerca de 7 min):

```bash
python -m src.optimization.experiment    # 3 algoritmos x 3 instâncias x 10 execuções -> results/raw/
python -m src.optimization.analysis      # tabelas p2_* e figuras p2_* a partir de results/raw/
python -m src.optimization.calibration   # calibração piloto dos parâmetros, ~3 min
python -m src.optimization.instances     # regera as instâncias de data/instances/
```

**Testes** (40 testes: pré-processamento da Parte 1, avaliador, restrições e algoritmos da Parte 2):

```bash
python -m pytest -q tests
```

As tabelas ficam em `results/tables/` e as figuras em `results/figures/` (prefixo `p1_` para a Parte 1 e `p2_` para a Parte 2). Rodar os comandos acima recria todas elas.

## Sementes e parâmetros

- **Parte 1:** semente 42 em todo o código. Divisão treino/teste de 75%/25% e validação cruzada de 5 folds, ambas estratificadas por posição e agrupadas por jogador. Os hiperparâmetros são escolhidos por `GridSearchCV` (F1 macro) só no treino; as grades estão em `src/supervised/train_models.py` e os valores escolhidos em `results/tables/p1_melhores_params.json`.
- **Parte 2:** sementes 101, 202 e 303 para gerar as instâncias e 0 a 9 para as execuções. Todos os parâmetros estão em `src/optimization/config.py`:
  - **AG:** população 50, torneio de tamanho 5, cruzamento LOX (pc = 0,9), mutação pm = 0,5, elitismo 2.
  - **ACO:** 20 formigas, α = 1, β = 3, ρ = 0,1, peso elitista 5, τ_min = 0,01·τ_max.
  - **CLONALG:** 50 anticorpos, 10 selecionados, β = 0,5, ρ = 3, até 5 mutações por clone, 5 substituídos por geração.

## Proposta técnica da Parte 2

- **Problema:** nº 1 da lista oficial, "Caixeiro Viajante (TSP) para 10–100 cidades com restrições (janelas de tempo, cidades obrigatórias)". Como no TSP todas as cidades já são visitadas, "obrigatória" foi modelada como cidade cuja janela de tempo não pode ser violada; nas demais o atraso é permitido, mas entra no custo.
- **Instâncias:** sintéticas, com 10, 50 e 100 cidades mais o depósito; 25% das cidades são obrigatórias. As janelas são geradas em torno de uma rota de referência, então toda instância tem ao menos uma solução viável conhecida.
- **Variáveis e representação:** a ordem de visita, como permutação das cidades; a rota começa e termina no depósito.
- **Função objetivo (minimizar):** `C = distância total + atraso nas cidades comuns`.
- **Restrições:** cada cidade é visitada uma única vez (garantido pelos operadores) e nenhuma cidade obrigatória pode ter atraso, tratado pela mesma penalidade nos três métodos: `P = 1000·(nº de obrigatórias atrasadas) + 10·(atraso total nelas)`. Os algoritmos minimizam `F = C + P`, e uma solução é viável quando `P = 0`.
- **Operadores:**
  - **AG:** seleção por torneio, cruzamento LOX, mutação por inversão, troca ou inserção, elitismo.
  - **ACO:** construção cidade a cidade com feromônio nas arestas e heurística pelo tempo até o atendimento; evaporação, depósito proporcional a 1/F, reforço da melhor rota e limites de feromônio.
  - **CLONALG:** clonagem proporcional à afinidade, hipermutação (inversão, troca ou inserção) mais forte nos piores anticorpos e substituição dos piores por anticorpos aleatórios.
- **Parada e comparação:** orçamento comum de 5.000, 25.000 e 50.000 avaliações da função objetivo por execução (n = 10, 50 e 100), 10 execuções por método e instância.
- **Referências simples:** rota aleatória, vizinho mais próximo, menor prazo (EDD), rota de referência e o ótimo exato por força bruta na instância de 10 cidades.

## Resultados

**Parte 1** (teste com 3.921 jogador-temporadas de 658 jogadores que não aparecem no treino; o acaso acertaria cerca de 20%):

| Modelo | F1 macro (validação cruzada) | Acurácia (teste) | F1 macro (teste) | ROC-AUC (teste) |
|---|---|---|---|---|
| Árvore de Decisão | 0,705 | 0,705 | 0,700 | 0,926 |
| KNN | 0,669 | 0,679 | 0,673 | 0,919 |
| SVM | 0,762 | **0,760** | **0,756** | 0,931 |
| Random Forest | 0,740 | 0,742 | 0,739 | **0,946** |
| AdaBoost | 0,730 | 0,726 | 0,721 | 0,932 |

A SVM linear teve o melhor F1 macro e a Random Forest o melhor ROC-AUC; Random Forest e AdaBoost superaram a árvore individual. Quase todos os erros são entre posições vizinhas (por exemplo, PG e SG).

**Parte 2** (custo original C em 10 execuções; todas as 90 soluções finais foram viáveis):

| Instância | Método | Melhor | Média ± desvio | Mediana |
|---|---|---|---|---|
| n = 10 | AG | 379,86 | 381,63 ± 3,72 | 379,86 |
| n = 10 | ACO | 379,86 | 379,86 ± 0,00 | 379,86 |
| n = 10 | CLONALG | 379,86 | 383,39 ± 4,56 | 379,86 |
| n = 50 | AG | 761,82 | 855,42 ± 176,58 | 794,98 |
| n = 50 | ACO | 831,45 | 842,29 ± 8,63 | 840,21 |
| n = 50 | CLONALG | 729,89 | 787,79 ± 44,18 | 778,43 |
| n = 100 | AG | 1.354,48 | 1.445,87 ± 88,90 | 1.420,36 |
| n = 100 | ACO | 1.486,87 | 1.519,61 ± 24,59 | 1.513,44 |
| n = 100 | CLONALG | 1.285,43 | 1.456,47 ± 89,48 | 1.468,35 |

Na instância de 10 cidades os três métodos atingiram o ótimo exato (379,86). O ACO encontra soluções viáveis mais cedo e é o mais estável, mas estagna; AG e CLONALG terminam com medianas melhores nas instâncias maiores.

## Estrutura

```text
data/              README.md (origem e licença da base), raw/ (base da Parte 1), instances/ (Parte 2)
src/supervised/    Parte 1: preprocess, eda, evaluate, arvore, train_models
src/optimization/  Parte 2: problem, instances, operators, genetic, swarm, immune, baselines, config, calibration, experiment, analysis
results/           tables/ e figures/ (gerados pelos scripts); raw/ (execuções brutas da Parte 2)
tests/             testes das duas partes
```
