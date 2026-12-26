"""Comparação entre SIR e SEIZ em cada país, com três regras a mais.

1. O SEIZ não pode começar com um salto maior que 1 ponto na escala de 0 a 100.
   Sem essa trava, ele às vezes imita a subida do boato em vez de descrevê-la.
2. A vantagem de um modelo desconta a semelhança entre dias vizinhos, porque
   dois dias parecidos trazem menos informação do que dois dias independentes.
3. A busca de uma janela aproveita a da outra, porque as duas mostram o mesmo surto.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..comum.ajuste import (
    MARGEM_LIMITE,
    RESIDUO_DE_FALHA,
    decodificar,
    escalar,
    refinar,
    tentar,
    vantagem_seiz,
)
from ..comum.modelos import I0_PADRAO, SEIZ, SIR, Modelo, simular

ANTES_DO_PICO = 10  # a janela principal vai do pico - 10 dias ao pico + 20 dias
DEPOIS_DO_PICO = 20
ANTES_AMPLA = 25  # a janela ampla confere se o resultado depende da escolha acima
DEPOIS_AMPLA = 60

SALTO_MAXIMO = 1.0  # pontos na escala de 0 a 100
PESO_DO_SALTO = 50.0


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


def _resultado(modelo: Modelo, t: np.ndarray, y: np.ndarray, u: np.ndarray) -> Resultado:
    """Curva e medidas de qualidade de uma solução da busca."""
    parametros = decodificar(modelo, u)
    kappa, fundo, previsto = escalar(simular(modelo, parametros, t), y)
    residuos = y - previsto
    centrados = residuos - residuos.mean()
    variancia = float(centrados @ centrados)
    sse = max(float(residuos @ residuos), 1e-12)
    n = len(y)
    k = len(modelo.parametros) + 3  # parâmetros + kappa + fundo + variância do erro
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
            for p, ui in zip(modelo.parametros, u)
            if ui - 1.0 < MARGEM_LIMITE or 2.0 - ui < MARGEM_LIMITE
        ],
    )


def _buscar(
    modelo: Modelo,
    dados: dict[str, tuple[np.ndarray, np.ndarray]],
    sorteadas: dict[str, list[np.ndarray]],
    rng: np.random.Generator,
) -> dict[str, Resultado]:
    """Ajusta um modelo às duas janelas; cada uma recebe a solução achada na outra."""
    achadas: list[np.ndarray] = []
    for janela, (t, y) in dados.items():
        args = (modelo, t, y)
        solucoes = tentar(_residuos, args, achadas + sorteadas[janela])
        achadas.append(refinar(_residuos, args, solucoes, rng))
    return {
        janela: _resultado(modelo, t, y, tentar(_residuos, (modelo, t, y), achadas)[0][1])
        for janela, (t, y) in dados.items()
    }


def _tempo_e_valores(serie: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    # O dia 0 fica 10 dias antes do pico, dentro dos limites de busca do início.
    dia_zero = serie.idxmax() - pd.Timedelta(days=ANTES_DO_PICO)
    t = (serie.index - dia_zero).days.to_numpy(dtype=float)
    return t, serie.to_numpy(dtype=float)


def _medidas(ajustes: dict[str, Resultado], n: int) -> dict[str, float]:
    vantagem, n_efetivo = vantagem_seiz(ajustes["SIR"], ajustes["SEIZ"], n)
    return {
        "dias": n,
        "dias_efetivos": n_efetivo,
        "diferenca_AICc": ajustes["SIR"].aicc - ajustes["SEIZ"].aicc,
        "vantagem_SEIZ": vantagem,
    }


def comparar(
    janelas: dict[str, pd.Series],
    rng: np.random.Generator,
    rng_refino: np.random.Generator,
    partidas: int,
) -> dict[str, tuple[dict[str, Resultado], dict[str, float]]]:
    """Ajusta os dois modelos a cada janela de um país e mede a vantagem do SEIZ."""
    dados = {janela: _tempo_e_valores(serie) for janela, serie in janelas.items()}
    modelos = (SIR, SEIZ)
    sorteadas: dict[str, dict[str, list[np.ndarray]]] = {m.nome: {} for m in modelos}
    for janela in dados:
        for m in modelos:
            sorteadas[m.nome][janela] = [
                rng.uniform(1.02, 1.98, len(m.parametros)) for _ in range(partidas)
            ]
    achados = {m.nome: _buscar(m, dados, sorteadas[m.nome], rng_refino) for m in modelos}
    ajustes = {j: {nome: r[j] for nome, r in achados.items()} for j in dados}
    return {j: (ajustes[j], _medidas(ajustes[j], len(y))) for j, (_, y) in dados.items()}
