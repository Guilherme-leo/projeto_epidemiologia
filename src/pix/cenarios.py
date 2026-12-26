"""Cenários hipotéticos: e se a resposta tivesse vindo antes?

Usa o SIR com intervenção já ajustado. A referência é a mesma epidemia sem
nenhuma resposta (eta = 0). A medida é o interesse acumulado acima do nível de
sempre, até o fim da janela de dados.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..comum.ajuste import Ajuste
from ..comum.modelos import DIA_REVOGACAO, SIR_INT, simular

EFICACIAS = (0.25, 0.50, 0.75)
DIAS = tuple(float(d) for d in range(2, 15))  # 3 a 15 de janeiro


def _acumulado(ajuste: Ajuste, eta: float, dia: float, fim: float) -> float:
    malha = np.linspace(ajuste.parametros["t0"], fim, 1000)
    parametros = {**ajuste.parametros, "eta": eta, "dia_intervencao": dia}
    infectados = simular(SIR_INT, parametros, malha, ajuste.i0)
    passos = np.diff(malha)
    return float(ajuste.kappa * np.sum(passos * (infectados[1:] + infectados[:-1]) / 2.0))


def simular_cenarios(ajuste: Ajuste, fim: float) -> tuple[pd.DataFrame, float]:
    """Tabela de reduções (%) e a redução do cenário ajustado aos dados."""
    if ajuste.modelo is not SIR_INT:
        raise ValueError("Os cenários exigem o ajuste do SIR com intervenção.")

    sem_resposta = _acumulado(ajuste, 0.0, DIA_REVOGACAO, fim)
    if sem_resposta <= 0:
        raise ValueError("O ajuste não produziu surto; não há o que comparar.")

    def reducao(eta: float, dia: float) -> float:
        return 100.0 * (1.0 - _acumulado(ajuste, eta, dia, fim) / sem_resposta)

    linhas = [
        {"dia": dia, "eficacia": eta, "reducao_pct": reducao(eta, dia)}
        for eta in EFICACIAS
        for dia in DIAS
    ]
    return pd.DataFrame(linhas), reducao(ajuste.parametros["eta"], DIA_REVOGACAO)
