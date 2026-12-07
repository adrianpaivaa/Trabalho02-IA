# Dados

## Base utilizada (Parte 1)

- **Nome:** NBA Stats (1947-present) — "Regular Season Data from Basketball-Reference over 73+ Years".
- **Autor / origem:** Sumitro Datta (`sumitrodatta`), Kaggle — <https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats>. O autor coletou os dados do Basketball-Reference (raspagem das páginas do site).
- **Licença / condições de uso:** CC0: Public Domain (conforme a página do Kaggle, consultada em 04/12/2026). Como a licença permite a redistribuição, os três arquivos usados estão incluídos em `data/raw/`. Os dados originais são do Basketball-Reference, que tem termos de uso próprios; o crédito à fonte fica registrado aqui.
- **Versão usada:** baixada em 16/11/2026 (arquivos datados de 01/11/2026). A base é atualizada mensalmente no Kaggle (a versão 58 saiu no início de dezembro); os arquivos incluídos aqui garantem que os resultados sejam reproduzidos com exatamente a mesma versão.
- **Arquivos usados** (de um zip com 22 CSVs):

  | Arquivo | Linhas | Conteúdo usado |
  |---|---|---|
  | `Player Per Game.csv` | 33.780 | médias por jogo por jogador-temporada, **posição (alvo)** |
  | `Advanced.csv` | 33.780 | taxas avançadas (PER, % de rebotes/assistências/tocos, uso, WS, BPM...) |
  | `Player Career Info.csv` | 5.467 | altura (`ht_in_in`, em polegadas) e peso (`wt`, em libras) por jogador; o código converte para **cm** (×2,54) e **kg** (×0,45359237) |

- **Tarefa:** classificação multiclasse (5 classes) — prever a posição `pos` ∈ {PG, SG, SF, PF, C} de um jogador numa temporada.

## Como obter

Os arquivos já estão em `data/raw/`. Para usar uma versão mais nova da base, baixe-a na página do Kaggle acima (login gratuito, botão *Download*) e substitua `Player Per Game.csv`, `Advanced.csv` e `Player Career Info.csv` em `data/raw/`; os resultados podem mudar um pouco em relação aos do relatório.

## O que **não** é usado

- `Player Play By Play.csv`: traz a porcentagem de minutos em cada posição (`pg_percent`, `sg_percent`...), o que **entrega o alvo** (vazamento de dados).
- Demais arquivos (equipes, prêmios, draft...): fora do escopo.

## Filtros aplicados (ver `src/supervised/preprocess.py`; o funil de linhas é impresso por `python -m src.supervised.eda`)

| Decisão | Justificativa |
|---|---|
| Somente NBA, temporadas 1980–2026 | A posição só é preenchida de forma confiável a partir de 1980; ABA/BAA e eras antigas têm outro estilo de jogo. |
| Uma linha por jogador-temporada | Jogadores trocados de time têm linhas por equipe e uma agregada (`2TM`, `3TM`...). Só a agregada é mantida. |
| ≥ 20 jogos e ≥ 10 min/jogo | Médias de poucos jogos/minutos são instáveis e ruidosas. |
| Temporada 2027 excluída | Está em andamento (mediana de 5 jogos por jogador). |

## Atributos usados (43, todos numéricos)

- **21 médias por jogo** (de `Player Per Game.csv`): idade, minutos, fração de jogos como titular, arremessos tentados e percentuais, rebotes, assistências, roubos, tocos, erros, faltas e pontos.
- **20 estatísticas avançadas** (de `Advanced.csv`): taxas por posse ou minuto, como % de rebotes, % de assistências, % de tocos, uso da bola, PER, win shares e BPM.
- **Altura e peso** (de `Player Career Info.csv`): características físicas do jogador, que não são desempenho.

## Instâncias da Parte 2 (`data/instances/`)

- **Origem:** sintéticas, geradas pelo próprio grupo com `python -m src.optimization.instances`
  (`src/optimization/instances.py`). Não há dado de terceiros nem restrição de licença; os JSON são
  versionados para garantir reprodutibilidade.
- **Arquivos:** `tsptw_n10.json`, `tsptw_n50.json`, `tsptw_n100.json` (10, 50 e 100 cidades + depósito;
  sementes 101, 202 e 303).
- **Conteúdo de cada JSON:** `coords` (depósito na linha 0), janelas `e` e `l`, tempo de serviço `s`,
  `mandatory` (1 = cidade obrigatória, janela rígida), `reference_route` (rota viável usada para gerar
  as janelas), `seed` e `meta` (parâmetros do gerador).
- **Unidades:** coordenadas, distâncias e tempos na mesma unidade (u.d.); velocidade 1.

