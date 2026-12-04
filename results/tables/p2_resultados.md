# Resultados da Parte 2 (gerado por analysis.py)

## Meta-heurísticas (10 execuções por algoritmo e instância)

| instancia | algoritmo | execucoes | melhor_F | media_F | desvio_F | mediana_F | IQR_F | pior_F | media_distancia | media_atraso_flex | taxa_viaveis_% | avaliacoes | aval_1a_viavel_media | tempo_medio_s | acertos_otimo | gap_medio_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tsptw_n10 | AG | 10 | 379.86 | 381.63 | 3.72 | 379.86 | 0.00 | 388.68 | 366.01 | 15.61 | 100.00 | 5000 | 27.90 | 0.27 | 8.00 | 0.46 |
| tsptw_n10 | ACO | 10 | 379.86 | 379.86 | 0.00 | 379.86 | 0.00 | 379.86 | 360.35 | 19.51 | 100.00 | 5000 | 2.80 | 0.17 | 10.00 | 0.00 |
| tsptw_n10 | CLONALG | 10 | 379.86 | 383.39 | 4.56 | 379.86 | 8.82 | 388.68 | 371.68 | 11.71 | 100.00 | 5000 | 28.00 | 0.15 | 6.00 | 0.93 |
| tsptw_n50 | AG | 10 | 761.82 | 855.42 | 176.58 | 794.98 | 63.58 | 1348.52 | 803.63 | 51.80 | 100.00 | 25000 | 1718.70 | 3.91 |  |  |
| tsptw_n50 | ACO | 10 | 831.45 | 842.29 | 8.63 | 840.21 | 5.94 | 860.64 | 822.26 | 20.03 | 100.00 | 25000 | 3.70 | 4.71 |  |  |
| tsptw_n50 | CLONALG | 10 | 729.89 | 787.79 | 44.18 | 778.43 | 75.22 | 858.27 | 785.44 | 2.36 | 100.00 | 25000 | 1627.80 | 1.20 |  |  |
| tsptw_n100 | AG | 10 | 1354.48 | 1445.87 | 88.90 | 1420.36 | 90.34 | 1647.82 | 1441.02 | 4.86 | 100.00 | 50000 | 5239.00 | 6.52 |  |  |
| tsptw_n100 | ACO | 10 | 1486.87 | 1519.61 | 24.59 | 1513.44 | 44.40 | 1552.12 | 1519.61 | 0.00 | 100.00 | 50000 | 2.80 | 27.06 |  |  |
| tsptw_n100 | CLONALG | 10 | 1285.43 | 1456.47 | 89.48 | 1468.35 | 110.10 | 1584.57 | 1447.24 | 9.24 | 100.00 | 50000 | 5538.80 | 3.03 |  |  |

## Referências simples

| instancia | referencia | custo | fitness | viavel |
|---|---|---|---|---|
| tsptw_n10 | aleatória (média de 10) | 2182.04 | 8342.46 | 0/10 |
| tsptw_n10 | vizinho mais próximo | 438.51 | 2674.61 | não |
| tsptw_n10 | menor prazo (EDD) | 430.67 | 430.67 | sim |
| tsptw_n10 | rota de referência do gerador | 395.81 | 395.81 | sim |
| tsptw_n10 | ótimo exato (força bruta, 3628800 rotas) | 379.86 | 379.86 | sim |
| tsptw_n50 | aleatória (média de 10) | 44369.47 | 192884.06 | 0/10 |
| tsptw_n50 | vizinho mais próximo | 6019.27 | 26903.36 | não |
| tsptw_n50 | menor prazo (EDD) | 9113.43 | 37512.94 | não |
| tsptw_n50 | rota de referência do gerador | 1146.91 | 1146.91 | sim |
| tsptw_n100 | aleatória (média de 10) | 194569.56 | 785063.94 | 0/10 |
| tsptw_n100 | vizinho mais próximo | 48585.01 | 196011.85 | não |
| tsptw_n100 | menor prazo (EDD) | 52893.90 | 289069.79 | não |
| tsptw_n100 | rota de referência do gerador | 2287.28 | 2287.28 | sim |

## Melhor solução de cada algoritmo (rota = ordem de visita após o depósito 0)

| instance | algorithm | seed | cost | distance | lateness_soft | feasible | route |
|---|---|---|---|---|---|---|---|
| tsptw_n10 | ACO | 0 | 379.86 | 360.35 | 19.51 | True | 9 10 8 4 1 5 7 3 6 2 |
| tsptw_n10 | AG | 0 | 379.86 | 360.35 | 19.51 | True | 9 10 8 4 1 5 7 3 6 2 |
| tsptw_n10 | CLONALG | 0 | 379.86 | 360.35 | 19.51 | True | 9 10 8 4 1 5 7 3 6 2 |
| tsptw_n100 | ACO | 1 | 1486.87 | 1486.87 | 0.00 | True | 60 17 64 22 67 94 54 75 49 68 83 50 70 1 84 13 72 14 59 4 45 86 65 58 88 18 62 73 39 78 10 3 90 87 2 100 23 35 99 46 61 97 41 34 80 42 5 40 9 96 25 28 24 95 79 52 55 32 53 85 47 15 11 26 37 12 36 27 98 71 89 69 56 29 8 33 82 51 44 76 77 43 81 48 16 30 63 7 19 20 92 6 66 91 31 38 74 93 21 57 |
| tsptw_n100 | AG | 2 | 1354.48 | 1354.48 | 0.00 | True | 75 49 59 84 70 1 50 83 68 60 17 64 67 94 54 78 10 22 23 35 39 73 99 62 18 88 45 4 86 58 65 14 72 13 9 96 40 5 37 42 34 80 47 85 53 11 15 26 79 52 95 24 25 61 97 16 48 41 98 90 87 3 2 100 46 89 43 77 81 55 32 63 30 76 56 51 29 33 71 21 91 28 31 38 27 36 74 93 92 66 6 57 12 44 20 7 19 8 82 69 |
| tsptw_n100 | CLONALG | 8 | 1285.43 | 1285.43 | 0.00 | True | 60 59 49 68 83 50 70 1 84 13 72 14 58 65 86 4 45 17 67 94 2 22 90 87 3 10 54 78 64 100 46 23 35 88 18 62 39 73 99 97 61 75 9 40 28 96 25 24 95 79 52 26 15 11 5 37 42 12 41 34 80 53 47 85 32 55 48 27 98 71 33 56 82 29 8 7 19 76 30 20 63 44 51 69 89 43 77 81 16 57 6 31 91 21 38 74 93 66 92 36 |
| tsptw_n50 | ACO | 1 | 831.45 | 821.37 | 10.08 | True | 8 12 43 40 49 19 38 2 16 10 18 39 1 33 23 21 17 9 36 22 47 48 50 5 4 30 44 37 45 26 42 35 28 25 7 34 27 6 32 11 14 41 31 46 24 20 13 29 3 15 |
| tsptw_n50 | AG | 9 | 761.82 | 761.82 | 0.00 | True | 23 21 33 8 39 49 40 43 12 19 38 2 18 44 10 16 30 4 5 27 1 17 29 36 34 37 26 45 42 35 25 28 7 15 3 14 41 31 9 46 22 47 13 24 20 11 48 50 32 6 |
| tsptw_n50 | CLONALG | 1 | 729.89 | 729.89 | 0.00 | True | 8 39 12 43 40 49 18 2 38 19 1 21 23 33 35 42 45 26 37 44 10 16 30 4 27 6 32 5 48 50 11 9 36 29 17 47 22 13 24 20 46 31 41 14 3 15 7 28 25 34 |

## Testes estatísticos (Kruskal-Wallis e Mann-Whitney/Holm sobre F)

| instancia | kruskal_wallis_p | par | mediana_a | mediana_b | mann_whitney_p | p_holm | diferenca_significativa_5% |
|---|---|---|---|---|---|---|---|
| tsptw_n10 | 0.08922 | AG x ACO | 379.9 | 379.9 | 0.1675 | 0.335 | False |
| tsptw_n10 | 0.08922 | AG x CLONALG | 379.9 | 379.9 | 0.3662 | 0.3662 | False |
| tsptw_n10 | 0.08922 | ACO x CLONALG | 379.9 | 379.9 | 0.03359 | 0.1008 | False |
| tsptw_n50 | 0.0118 | AG x ACO | 795 | 840.2 | 0.1212 | 0.2424 | False |
| tsptw_n50 | 0.0118 | AG x CLONALG | 795 | 778.4 | 0.2413 | 0.2424 | False |
| tsptw_n50 | 0.0118 | ACO x CLONALG | 840.2 | 778.4 | 0.002827 | 0.008482 | True |
| tsptw_n100 | 0.02815 | AG x ACO | 1420 | 1513 | 0.009108 | 0.02733 | True |
| tsptw_n100 | 0.02815 | AG x CLONALG | 1420 | 1468 | 0.6232 | 0.6232 | False |
| tsptw_n100 | 0.02815 | ACO x CLONALG | 1513 | 1468 | 0.07566 | 0.1513 | False |

## Calibração piloto (sementes 998 e 999)

| instancia | algoritmo | configuracao | F_media | F_por_semente | viaveis |
|---|---|---|---|---|---|
| tsptw_n50 | AG | OX, pop=100, pm=0.3, k=3 | 6282.7 | 9403.8 / 3161.6 | 2/2 |
| tsptw_n50 | AG | OX, pop=50, pm=0.5, k=5 | 782.5 | 764.2 / 800.8 | 2/2 |
| tsptw_n50 | AG | LOX, pop=100, pm=0.3, k=3 | 860.1 | 893.6 / 826.6 | 2/2 |
| tsptw_n50 | AG | LOX, pop=50, pm=0.5, k=5 (escolhida) | 852.9 | 894.6 / 811.2 | 2/2 |
| tsptw_n50 | ACO | beta=3, kappa=0.5 (heurística com folga da janela) | 1124.2 | 1129.9 / 1118.6 | 2/2 |
| tsptw_n50 | ACO | beta=3, kappa=0 (escolhida) | 833.6 | 837.7 / 829.5 | 2/2 |
| tsptw_n50 | ACO | beta=2, kappa=0 | 847.3 | 831.9 / 862.8 | 2/2 |
| tsptw_n50 | ACO | beta=5, kappa=0 | 843.8 | 851.5 / 836.2 | 2/2 |
| tsptw_n50 | ACO | beta=3, kappa=0, rho=0.2 | 840.5 | 845.4 / 835.7 | 2/2 |
| tsptw_n50 | CLONALG | M=5, beta=0.5 (escolhida) | 808.8 | 843.9 / 773.8 | 2/2 |
| tsptw_n50 | CLONALG | M=2, beta=0.5 | 764.6 | 779.2 / 750.0 | 2/2 |
| tsptw_n50 | CLONALG | M=10, beta=0.5 | 754.1 | 748.5 / 759.6 | 2/2 |
| tsptw_n100 | AG | OX, pop=100, pm=0.3, k=3 | 38757.4 | 44026.0 / 33488.9 | 2/2 |
| tsptw_n100 | AG | OX, pop=50, pm=0.5, k=5 | 1715.4 | 1628.4 / 1802.5 | 2/2 |
| tsptw_n100 | AG | LOX, pop=100, pm=0.3, k=3 | 3022.4 | 2001.2 / 4043.5 | 2/2 |
| tsptw_n100 | AG | LOX, pop=50, pm=0.5, k=5 (escolhida) | 1512.0 | 1495.9 / 1528.0 | 2/2 |
| tsptw_n100 | ACO | beta=3, kappa=0.5 (heurística com folga da janela) | 2496.5 | 2509.4 / 2483.6 | 2/2 |
| tsptw_n100 | ACO | beta=3, kappa=0 (escolhida) | 1519.8 | 1489.8 / 1549.9 | 2/2 |
| tsptw_n100 | ACO | beta=2, kappa=0 | 1537.5 | 1543.1 / 1531.9 | 2/2 |
| tsptw_n100 | ACO | beta=5, kappa=0 | 1578.9 | 1562.2 / 1595.7 | 2/2 |
| tsptw_n100 | ACO | beta=3, kappa=0, rho=0.2 | 1495.3 | 1501.3 / 1489.3 | 2/2 |
| tsptw_n100 | CLONALG | M=5, beta=0.5 (escolhida) | 1412.3 | 1390.5 / 1434.1 | 2/2 |
| tsptw_n100 | CLONALG | M=2, beta=0.5 | 1450.0 | 1385.3 / 1514.7 | 2/2 |
| tsptw_n100 | CLONALG | M=10, beta=0.5 | 1483.1 | 1513.0 / 1453.2 | 2/2 |
