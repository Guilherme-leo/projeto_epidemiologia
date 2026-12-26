"""Série diária de buscas do caso do Pix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..comum.trends import ErroDeDados, conferir_serie, ler_csv

# O dia 0 do modelo é a data em que a norma da Receita Federal passou a valer.
DIA_ZERO = pd.Timestamp("2025-01-01")
INICIO_JANELA = pd.Timestamp("2024-12-01")
FIM_JANELA = pd.Timestamp("2025-02-15")
PERIODO = "01/12/2024 a 15/02/2025"


@dataclass(frozen=True)
class Serie:
    """Série diária pronta para o ajuste."""

    datas: pd.DatetimeIndex
    t: np.ndarray  # dias desde DIA_ZERO (negativo = antes de 1º de janeiro)
    y: np.ndarray  # interesse de busca, com máximo igual a 100
    termos: tuple[str, ...]
    sintetica: bool = False


def carregar(caminho: Path) -> Serie:
    """Lê o CSV do Google Trends e devolve a série somada dos termos.

    Os termos precisam ter sido baixados na MESMA comparação. Em arquivos
    separados, cada termo tem o próprio 100 e a soma não teria sentido.
    """
    if not caminho.exists():
        raise ErroDeDados(
            f"Arquivo não encontrado: {caminho}\n"
            "Veja no README como baixar o CSV do Google Trends, ou rode "
            "`python main.py pix --demo` para testar com dados sintéticos."
        )

    termos = ler_csv(caminho, PERIODO)
    soma = pd.Series(termos.to_numpy().sum(axis=1), index=termos.index).sort_index()
    soma = soma.loc[INICIO_JANELA:FIM_JANELA]

    if len(soma) < 40:
        raise ErroDeDados(
            f"Só {len(soma)} dias caíram no período {PERIODO}. Baixe o período inteiro."
        )
    conferir_serie(soma, caminho.name)
    if soma.index[0] > DIA_ZERO or soma.index[-1] < pd.Timestamp("2025-01-25"):
        raise ErroDeDados("A série precisa cobrir de 01/01/2025 a 25/01/2025, pelo menos.")

    y = soma.to_numpy(dtype=float)
    y = 100.0 * y / y.max()
    t = (soma.index - DIA_ZERO).days.to_numpy(dtype=float)
    nomes = tuple(nome.split(":")[0].strip() for nome in termos.columns)
    return Serie(soma.index, t, y, nomes)
