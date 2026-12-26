"""Aparência comum das figuras: cores, eixos e gravação em PDF e PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

TINTA = "#191919"
TINTA_SECUNDARIA = "#666666"
GRADE = "#e6e6e6"
EIXO = "#c2c2c2"
ESTILO_MODELO = {
    "SIR": ("#257de0", (0, (5, 2))),
    "INT": ("#f47230", "solid"),
    "SEIZ": ("#00b894", (0, (1, 1.2))),
}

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


def formatar_datas(eixo: plt.Axes, intervalo: int) -> None:
    eixo.xaxis.set_major_locator(mdates.DayLocator(interval=intervalo))
    eixo.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))


def salvar(figura: plt.Figure, pasta: Path, nome: str) -> None:
    figura.savefig(pasta / f"{nome}.pdf", bbox_inches="tight")
    figura.savefig(pasta / f"{nome}.png", dpi=200, bbox_inches="tight")
    plt.close(figura)
