"""Figuras do artigo (PDF para o LaTeX e PNG para consulta rápida)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .ajuste import Ajuste
from .cenarios import EFICACIAS
from .dados import DIA_ZERO, Serie
from .modelos import DIA_REVOGACAO, simular

TINTA = "#191919"
TINTA_SECUNDARIA = "#666666"
GRADE = "#e6e6e6"
EIXO = "#c2c2c2"
ESTILO_MODELO = {
    "SIR": ("#257de0", (0, (5, 2))),
    "INT": ("#f47230", "solid"),
    "SEIZ": ("#00b894", (0, (1, 1.2))),
}
COR_EFICACIA = dict(zip(EFICACIAS, ("#84b9f3", "#257de0", "#0f4a96")))

plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "sans-serif",
        "text.color": TINTA,
        "axes.labelcolor": TINTA_SECUNDARIA,
        "axes.edgecolor": EIXO,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRADE,
        "grid.linewidth": 0.8,
        "xtick.color": TINTA_SECUNDARIA,
        "ytick.color": TINTA_SECUNDARIA,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def _data(t: np.ndarray | float):
    return DIA_ZERO + pd.to_timedelta(t, unit="D")


def _formatar_datas(eixo: plt.Axes, intervalo: int) -> None:
    eixo.xaxis.set_major_locator(mdates.DayLocator(interval=intervalo))
    eixo.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))


def _salvar(figura: plt.Figure, pasta: Path, nome: str) -> None:
    figura.savefig(pasta / f"{nome}.pdf", bbox_inches="tight")
    figura.savefig(pasta / f"{nome}.png", dpi=200, bbox_inches="tight")
    plt.close(figura)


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
    _formatar_datas(eixo, 10)
    eixo.legend(loc="center left", bbox_to_anchor=(0.0, 0.55), fontsize=8)
    if serie.sintetica:
        eixo.set_title("DADOS SINTÉTICOS (teste do programa)", loc="left", fontsize=9)
    _salvar(figura, pasta, "figura1")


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
    _formatar_datas(eixo, 2)
    eixo.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    if sintetica:
        eixo.set_title("DADOS SINTÉTICOS (teste do programa)", loc="left", fontsize=9)
    _salvar(figura, pasta, "figura2")
