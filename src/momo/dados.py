"""Séries diárias de buscas do caso da Momo, uma por país."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..comum.trends import ErroDeDados, conferir_serie, ler_csv

PERIODO = "15/01/2019 a 30/06/2019"


@dataclass(frozen=True)
class Pais:
    nome: str
    arquivo: str
    termo: str
    nomes_no_csv: tuple[str, ...]


PAISES = (
    Pais("Austrália", "momo_australia.csv", "momo challenge", ("austrália", "australia")),
    Pais("Estados Unidos", "momo_eua.csv", "momo challenge",
         ("estados unidos", "united states")),
    Pais("Reino Unido", "momo_reino_unido.csv", "momo challenge",
         ("reino unido", "united kingdom")),
    Pais("Brasil", "momo_brasil.csv", "momo", ("brasil", "brazil")),
)


def carregar_pais(pais: Pais, pasta: Path) -> pd.Series:
    """Lê o CSV de um país e devolve a série diária, como veio do Google Trends."""
    caminho = pasta / pais.arquivo
    if not caminho.exists():
        raise ErroDeDados(
            f"Arquivo não encontrado: {caminho}\n"
            f'Baixe no Google Trends o termo "{pais.termo}", {pais.nome}, {PERIODO}, '
            f"e salve com o nome {pais.arquivo}."
        )

    termos = ler_csv(caminho, PERIODO)
    if len(termos.columns) != 1:
        raise ErroDeDados(
            f"{pais.arquivo}: o CSV precisa ter um termo só, e tem {len(termos.columns)}."
        )

    # O Trends costuma escrever o lugar entre parênteses: "momo: (Brasil)".
    lugar = re.search(r"\(([^)]+)\)\s*$", termos.columns[0])
    if lugar and lugar.group(1).strip().lower() not in pais.nomes_no_csv:
        raise ErroDeDados(
            f"{pais.arquivo}: o CSV é de {lugar.group(1).strip()}, mas deveria ser de {pais.nome}."
        )

    serie = termos.iloc[:, 0].sort_index()
    conferir_serie(serie, pais.arquivo)
    return serie


def carregar(pasta: Path) -> dict[str, pd.Series]:
    """Lê os quatro países e recusa arquivos repetidos."""
    series = {pais.nome: carregar_pais(pais, pasta) for pais in PAISES}
    nomes = list(series)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            if (series[a].index.equals(series[b].index)
                    and (series[a].to_numpy() == series[b].to_numpy()).all()):
                raise ErroDeDados(f"Os CSVs de {a} e {b} são iguais. Baixe um por país.")
    return series


def recortar(serie: pd.Series, antes: int, depois: int, nome: str) -> pd.Series:
    """Recorta a janela em torno do pico e refaz a escala de 0 a 100."""
    pico = serie.idxmax()
    inicio, fim = pico - pd.Timedelta(days=antes), pico + pd.Timedelta(days=depois)
    if serie.index[0] > inicio or serie.index[-1] < fim:
        raise ErroDeDados(
            f"{nome}: o pico foi em {pico:%d/%m/%Y}, e o CSV não cobre os dias em volta dele. "
            f"Confira se o período baixado é {PERIODO}."
        )
    janela = serie.loc[inicio:fim]
    return 100.0 * janela / janela.max()
