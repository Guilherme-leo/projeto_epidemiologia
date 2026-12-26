"""Comparação entre SIR e SEIZ em cada país, com duas regras a mais.

1. O SEIZ não pode começar com um salto maior que 1 ponto na escala de 0 a 100.
   Sem essa trava, ele às vezes imita a subida do boato em vez de descrevê-la.
2. A vantagem de um modelo desconta a semelhança entre dias vizinhos, porque
   dois dias parecidos trazem menos informação do que dois dias independentes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..comum.ajuste import MARGEM_LIMITE, RESIDUO_DE_FALHA, decodificar, escalar
from ..comum.modelos import I0_PADRAO, SEIZ, SIR, Modelo, simular

ANTES_DO_PICO = 10  # a janela principal vai do pico - 10 dias ao pico + 20 dias
DEPOIS_DO_PICO = 20
ANTES_AMPLA = 25  # a janela ampla confere se o resultado depende da escolha acima
DEPOIS_AMPLA = 60

SALTO_MAXIMO = 1.0  # pontos na escala de 0 a 100
PESO_DO_SALTO = 50.0
EMPATE = 2.0  # diferença de AICc abaixo da qual os modelos não se separam


@dataclass
class Resultado:
    """Ajuste de um modelo a um país."""

    modelo: Modelo
    parametros: dict[str, float]
    kappa: float
    fundo: float
    previsto: np.ndarray
    sse: float
    penalidade: float
    aicc: float
    r2: float
    autocorrelacao: float
    presos: list[str]

    @property
    def salto(self) -> float:
        return self.kappa * I0_PADRAO


def _residuos(u: np.ndarray, modelo: Modelo, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    falha = np.full(len(y) + 1, RESIDUO_DE_FALHA)
    try:
        infectados = simular(modelo, decodificar(modelo, u), t)
    except RuntimeError:
        return falha
    if not np.isfinite(infectados).all():
        return falha
    kappa, _, previsto = escalar(infectados, y)
    excesso = max(kappa * I0_PADRAO - SALTO_MAXIMO, 0.0)
    return np.append(previsto - y, PESO_DO_SALTO * excesso)


def ajustar(
    modelo: Modelo, t: np.ndarray, y: np.ndarray, rng: np.random.Generator, partidas: int
) -> Resultado:
    """Ajusta um modelo a partir de vários pontos sorteados e guarda o melhor."""
    dimensao = len(modelo.parametros)
    melhor_u, melhor_custo = None, np.inf
    for _ in range(partidas):
        solucao = least_squares(
            _residuos,
            rng.uniform(1.02, 1.98, dimensao),
            bounds=(1.0, 2.0),
            args=(modelo, t, y),
            diff_step=1e-4,
            max_nfev=150,
        )
        if melhor_u is None or solucao.cost < melhor_custo:
            melhor_u, melhor_custo = solucao.x, solucao.cost

    parametros = decodificar(modelo, melhor_u)
    kappa, fundo, previsto = escalar(simular(modelo, parametros, t), y)
    residuos = y - previsto
    centrados = residuos - residuos.mean()
    variancia = float(centrados @ centrados)
    sse = max(float(residuos @ residuos), 1e-12)
    n, k = len(y), dimensao + 3  # parâmetros + kappa + fundo + variância do erro
    penalidade = 2 * k + 2 * k * (k + 1) / (n - k - 1)

    return Resultado(
        modelo=modelo,
        parametros=parametros,
        kappa=kappa,
        fundo=fundo,
        previsto=previsto,
        sse=sse,
        penalidade=penalidade,
        aicc=float(n * np.log(sse / n) + penalidade),
        r2=float(1.0 - sse / np.sum((y - y.mean()) ** 2)),
        autocorrelacao=float(centrados[1:] @ centrados[:-1] / variancia) if variancia > 0 else 0.0,
        presos=[
            p.nome
            for p, ui in zip(modelo.parametros, melhor_u)
            if ui - 1.0 < MARGEM_LIMITE or 2.0 - ui < MARGEM_LIMITE
        ],
    )


def vantagem_seiz(sir: Resultado, seiz: Resultado, n: int) -> tuple[float, float]:
    """Diferença de AICc a favor do SEIZ, com menos dias quando eles se repetem.

    Se os resíduos de dias vizinhos têm correlação r, n dias valem cerca de
    n (1 - r) / (1 + r) dias independentes. Usa-se a maior correlação entre os
    dois modelos, que é a escolha mais cautelosa.
    """
    r = min(max(sir.autocorrelacao, seiz.autocorrelacao, 0.0), 0.99)
    n_efetivo = n * (1.0 - r) / (1.0 + r)
    ganho = n_efetivo * np.log(sir.sse / seiz.sse)
    return float(ganho - (seiz.penalidade - sir.penalidade)), float(n_efetivo)


def leitura(vantagem: float) -> str:
    if vantagem > EMPATE:
        return "favorece o SEIZ"
    if vantagem < -EMPATE:
        return "favorece o SIR"
    return "não separa os modelos"


def comparar(
    serie: pd.Series, rng: np.random.Generator, partidas: int
) -> tuple[dict[str, Resultado], dict[str, float]]:
    # O dia 0 fica 10 dias antes do pico, dentro dos limites de busca do início.
    dia_zero = serie.idxmax() - pd.Timedelta(days=ANTES_DO_PICO)
    t = (serie.index - dia_zero).days.to_numpy(dtype=float)
    y = serie.to_numpy(dtype=float)
    ajustes = {m.nome: ajustar(m, t, y, rng, partidas) for m in (SIR, SEIZ)}
    vantagem, n_efetivo = vantagem_seiz(ajustes["SIR"], ajustes["SEIZ"], len(y))
    return ajustes, {
        "dias": len(y),
        "dias_efetivos": n_efetivo,
        "diferenca_AICc": ajustes["SIR"].aicc - ajustes["SEIZ"].aicc,
        "vantagem_SEIZ": vantagem,
    }
