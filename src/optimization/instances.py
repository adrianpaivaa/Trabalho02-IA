"""
Gerador reprodutível de instâncias TSPTW.

Procedimento (documentado no relatório):
  1. Depósito no centro (50, 50); n cidades uniformes em [0,100]².
  2. Tempo de serviço s_i ~ U{1..5}.
  3. Rota de referência = vizinho mais próximo + n//5 inversões
     aleatórias (para NÃO coincidir com a heurística de vizinho mais
     próximo usada como baseline).
  4. Simula a rota de referência sem janelas -> chegada a_i.
  5. Janela de cada cidade: [a_i - w_i^-, a_i + w_i^+], com
     w ~ U(0.5, 1.5) * WIDTH * T_ref (T_ref = duração da rota de referência).
     Como e_i <= a_i <= l_i, a rota de referência é VIÁVEL por construção:
     toda instância tem pelo menos uma solução viável conhecida.
  6. MANDATORY_FRAC das cidades são sorteadas como obrigatórias (janela rígida).

Uso:  python -m src.optimization.instances   (regera data/instances/*.json)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .problem import TSPTWInstance

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "instances"


def _nearest_neighbor(D: np.ndarray) -> list[int]:
    n = len(D) - 1
    unvisited = set(range(1, n + 1))
    route, cur = [], 0
    while unvisited:
        nxt = min(unvisited, key=lambda j: D[cur, j])
        route.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    return route


def generate_instance(n: int, seed: int, width: float = 0.20,
                      mandatory_frac: float = 0.25,
                      name: str | None = None) -> TSPTWInstance:
    rng = np.random.default_rng(seed)
    coords = np.vstack([[50.0, 50.0], rng.uniform(0, 100, size=(n, 2))])
    s = np.concatenate([[0.0], rng.integers(1, 6, size=n).astype(float)])
    diff = coords[:, None, :] - coords[None, :, :]
    D = np.sqrt((diff ** 2).sum(-1))

    # rota de referência: vizinho mais próximo perturbado por inversões
    ref = _nearest_neighbor(D)
    for _ in range(max(1, n // 5)):
        i, j = sorted(rng.choice(n, size=2, replace=False))
        ref[i:j + 1] = ref[i:j + 1][::-1]

    # chegada em cada cidade seguindo a rota de referência (sem janelas)
    arrival = np.zeros(n + 1)
    t, prev = 0.0, 0
    for c in ref:
        t += D[prev, c]
        arrival[c] = t
        t += s[c]
        prev = c
    t_ref = t + D[prev, 0]

    half = width * t_ref
    w_minus = rng.uniform(0.5, 1.5, size=n + 1) * half
    w_plus = rng.uniform(0.5, 1.5, size=n + 1) * half
    e = np.maximum(0.0, arrival - w_minus)
    l = arrival + w_plus
    e[0], l[0] = 0.0, 1e9        # depósito sem janela

    mandatory = np.zeros(n + 1, dtype=bool)
    k = int(round(mandatory_frac * n))
    mandatory[1 + rng.choice(n, size=k, replace=False)] = True

    inst = TSPTWInstance(
        name=name or f"tsptw_n{n}", coords=coords, e=e, l=l, s=s,
        mandatory=mandatory, seed=seed, reference_route=[int(c) for c in ref],
        meta={"generator": "src/optimization/instances.py", "width": width,
              "mandatory_frac": mandatory_frac, "T_ref": round(t_ref, 4)})
    return inst


def load_instance(name: str) -> TSPTWInstance:
    return TSPTWInstance.from_json(DATA_DIR / f"{name}.json")


def main():
    from .config import INSTANCES, MANDATORY_FRAC, WINDOW_WIDTH
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for spec in INSTANCES:
        inst = generate_instance(spec["n"], spec["seed"], width=WINDOW_WIDTH,
                                 mandatory_frac=MANDATORY_FRAC, name=spec["name"])
        inst.to_json(DATA_DIR / f"{spec['name']}.json")
        print(f"{spec['name']}: n={inst.n}, obrigatórias={inst.mandatory.sum()}, "
              f"T_ref={inst.meta['T_ref']}")


if __name__ == "__main__":
    main()
