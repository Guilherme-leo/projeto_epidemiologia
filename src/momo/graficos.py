"""Figura do caso da Momo: um painel por país."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..comum.estilo import ESTILO_MODELO, TINTA_SECUNDARIA, formatar_datas, salvar
from ..comum.modelos import simular
from .comparacao import ANTES_DO_PICO, Resultado


def figura_paises(
    janelas: dict[str, pd.Series], ajustes: dict[str, dict[str, Resultado]], pasta: Path
) -> None:
    quadro, eixos = plt.subplots(2, 2, figsize=(7.0, 3.2), sharey=True)
    topo = 110.0
    for eixo, (nome, serie) in zip(eixos.flat, janelas.items()):
        dia_zero = serie.idxmax() - pd.Timedelta(days=ANTES_DO_PICO)
        malha = np.linspace(0.0, float(len(serie) - 1), 600)
        datas = dia_zero + pd.to_timedelta(malha, unit="D")
        eixo.plot(serie.index, serie.to_numpy(), "o", color=TINTA_SECUNDARIA, markersize=4,
                  markeredgecolor="white", markeredgewidth=0.5, label="Google Trends")
        for chave, r in ajustes[nome].items():
            cor, traco = ESTILO_MODELO[chave]
            curva = r.fundo + r.kappa * simular(r.modelo, r.parametros, malha)
            topo = max(topo, 1.05 * float(curva.max()))
            eixo.plot(datas, curva, color=cor, linestyle=traco, linewidth=2,
                      label=r.modelo.rotulo)
        eixo.set_title(nome, loc="left", fontsize=9)
        eixo.set_yticks([0, 50, 100])
        formatar_datas(eixo, 7)
    eixos[0, 0].set_ylim(0, topo)  # os quatro painéis dividem o mesmo eixo vertical
    for eixo in eixos[:, 0]:
        eixo.set_ylabel("Interesse de busca")
    alcas, rotulos = eixos[0, 0].get_legend_handles_labels()
    quadro.tight_layout(rect=(0, 0, 1, 0.93))
    quadro.legend(alcas, rotulos, loc="upper center", ncol=3, fontsize=8)
    salvar(quadro, pasta, "figura3")
