"""Figuras do caso do Pix: ajuste dos modelos e respostas antecipadas."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..comum.ajuste import Ajuste
from ..comum.estilo import ESTILO_MODELO, TINTA_SECUNDARIA, formatar_datas, salvar
from ..comum.modelos import DIA_REVOGACAO, simular
from .cenarios import EFICACIAS
from .dados import DIA_ZERO, Serie

COR_EFICACIA = dict(zip(EFICACIAS, ("#84b9f3", "#257de0", "#0f4a96")))


def _data(t: np.ndarray | float):
    return DIA_ZERO + pd.to_timedelta(t, unit="D")


def figura_ajuste(serie: Serie, ajustes: dict[str, Ajuste], pasta: Path) -> None:
    figura, eixo = plt.subplots(figsize=(7.0, 2.9))
    malha = np.linspace(serie.t[0], serie.t[-1], 800)

    eixo.plot(
        serie.datas,
        serie.y,
        "o",
        color=TINTA_SECUNDARIA,
        markersize=4,
        markeredgecolor="white",
        markeredgewidth=0.5,
        label="Dados sintéticos" if serie.sintetica else "Google Trends",
    )
    for nome, ajuste in ajustes.items():
        cor, traco = ESTILO_MODELO[nome]
        curva = ajuste.fundo + ajuste.kappa * simular(
            ajuste.modelo, ajuste.parametros, malha, ajuste.i0
        )
        eixo.plot(_data(malha), curva, color=cor, linestyle=traco, linewidth=2,
                  label=ajuste.modelo.rotulo)

    eixo.set_ylim(0, 125)
    eixo.set_yticks([0, 25, 50, 75, 100])
    for dia, texto, lado, desvio in (
        (0.0, "norma em vigor (01/01)", "right", -4),
        (DIA_REVOGACAO, "revogação (15/01)", "left", 4),
    ):
        eixo.axvline(_data(dia), color=TINTA_SECUNDARIA, linewidth=1.2, linestyle=(0, (6, 4)),
                     zorder=1)
        eixo.annotate(texto, (_data(dia), 122), xytext=(desvio, 0), textcoords="offset points",
                      ha=lado, va="top", color=TINTA_SECUNDARIA, fontsize=8)

    eixo.set_ylabel("Interesse de busca (máx. = 100)")
    formatar_datas(eixo, 10)
    eixo.legend(loc="center left", bbox_to_anchor=(0.0, 0.55), fontsize=8)
    if serie.sintetica:
        eixo.set_title("DADOS SINTÉTICOS (teste do programa)", loc="left", fontsize=9)
    salvar(figura, pasta, "figura1")


def figura_cenarios(cenarios: pd.DataFrame, pasta: Path, sintetica: bool) -> None:
    figura, eixo = plt.subplots(figsize=(7.0, 2.5))
    for eficacia, grupo in cenarios.groupby("eficacia"):
        eixo.plot(
            _data(grupo["dia"].to_numpy()),
            grupo["reducao_pct"],
            color=COR_EFICACIA[eficacia],
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            label=f"contágio {eficacia:.0%} menor",
        )
    eixo.set_ylim(0, 105)
    eixo.set_yticks([0, 25, 50, 75, 100])
    eixo.set_ylabel("Redução do interesse\nacumulado (%)")
    eixo.set_xlabel("Dia em que a resposta começa (2025)")
    formatar_datas(eixo, 2)
    eixo.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    if sintetica:
        eixo.set_title("DADOS SINTÉTICOS (teste do programa)", loc="left", fontsize=9)
    salvar(figura, pasta, "figura2")
