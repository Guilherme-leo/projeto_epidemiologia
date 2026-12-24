"""Leitura e preparo da série diária do Google Trends.

O arquivo esperado é o CSV que o próprio site do Google Trends exporta. Ele traz
algumas linhas de texto antes da tabela, usa "<1" para valores muito baixos e
muda o nome da coluna de data conforme o idioma da página.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# O dia 0 do modelo é a data em que a norma da Receita Federal passou a valer.
DIA_ZERO = pd.Timestamp("2025-01-01")
INICIO_JANELA = pd.Timestamp("2024-12-01")
FIM_JANELA = pd.Timestamp("2025-02-15")

NOMES_DATA_DIARIA = {"dia", "day", "data", "date", "time", "tempo", "hora"}
NOMES_DATA_NAO_DIARIA = {"semana", "week", "mês", "mes", "month"}


class ErroDeDados(ValueError):
    """Problema no arquivo de entrada, com mensagem pronta para o usuário."""


@dataclass(frozen=True)
class Serie:
    """Série diária pronta para o ajuste."""

    datas: pd.DatetimeIndex
    t: np.ndarray  # dias desde DIA_ZERO (negativo = antes de 1º de janeiro)
    y: np.ndarray  # interesse de busca, com máximo igual a 100
    termos: tuple[str, ...]
    sintetica: bool = False


def _primeiro_campo(linha: str) -> str:
    for separador in (",", ";", "\t"):
        linha = linha.split(separador)[0]
    return linha.strip().strip('"').strip().lower()


def _localizar_tabela(linhas: list[str]) -> tuple[int, str]:
    """Devolve o número da linha de cabeçalho e o separador usado no arquivo."""
    for numero, linha in enumerate(linhas):
        campo = _primeiro_campo(linha)
        if campo in NOMES_DATA_NAO_DIARIA:
            raise ErroDeDados(
                "O CSV está em frequência semanal ou mensal. No Google Trends, "
                "escolha um período de até cerca de três meses para receber dados "
                "diários (sugestão: 01/12/2024 a 15/02/2025)."
            )
        if campo in NOMES_DATA_DIARIA:
            separador = max((",", ";", "\t"), key=linha.count)
            if linha.count(separador) > 0:
                return numero, separador
    raise ErroDeDados(
        "Não encontrei a linha de cabeçalho (Dia, Day, Data...) no CSV. "
        "Use o arquivo original baixado do Google Trends, sem editar."
    )


def _para_numero(valor: str) -> float:
    texto = str(valor).strip().replace(",", ".")
    if texto.startswith("<"):  # o Trends escreve "<1"
        return 0.5
    if texto == "":
        return np.nan
    try:
        return float(texto)
    except ValueError as erro:
        raise ErroDeDados(f"Valor inesperado no CSV: {valor!r}.") from erro


def _para_data(texto: str) -> pd.Timestamp:
    texto = str(texto).strip()[:10]
    # O Excel costuma regravar as datas como dd/mm/aaaa.
    formato = "%d/%m/%Y" if "/" in texto else "%Y-%m-%d"
    try:
        return pd.to_datetime(texto, format=formato)
    except ValueError as erro:
        raise ErroDeDados(f"Data inesperada no CSV: {texto!r}.") from erro


def carregar_trends(caminho: str | Path) -> Serie:
    """Lê o CSV do Google Trends e devolve a série somada dos termos.

    Os termos precisam ter sido baixados na MESMA comparação. Em arquivos
    separados, cada termo tem o próprio 100 e a soma não teria sentido.
    """
    caminho = Path(caminho)
    if not caminho.exists():
        raise ErroDeDados(
            f"Arquivo não encontrado: {caminho}\n"
            "Veja no README como baixar o CSV do Google Trends, ou rode "
            "`python main.py --demo` para testar com dados sintéticos."
        )

    linhas = caminho.read_text(encoding="utf-8-sig").splitlines()
    inicio, separador = _localizar_tabela(linhas)
    registros = [r for r in csv.reader(linhas[inicio:], delimiter=separador) if any(r)]
    cabecalho, corpo = registros[0], registros[1:]

    colunas = [
        i
        for i, nome in enumerate(cabecalho)
        if i > 0 and nome.strip() and nome.strip().lower() != "ispartial"
    ]
    if not colunas or not corpo:
        raise ErroDeDados("O CSV não tem nenhuma coluna de termo ou nenhuma linha de dados.")

    datas = pd.DatetimeIndex([_para_data(r[0]) for r in corpo])
    valores = np.array([[_para_numero(r[i]) for i in colunas] for r in corpo])
    tabela = pd.Series(valores.sum(axis=1), index=datas).sort_index()
    tabela = tabela.loc[INICIO_JANELA:FIM_JANELA]

    _conferir(tabela)

    y = tabela.to_numpy(dtype=float)
    y = 100.0 * y / y.max()
    t = (tabela.index - DIA_ZERO).days.to_numpy(dtype=float)
    termos = tuple(cabecalho[i].split(":")[0].strip() for i in colunas)
    return Serie(tabela.index, t, y, termos)


def _conferir(tabela: pd.Series) -> None:
    if len(tabela) < 40:
        raise ErroDeDados(
            f"Só {len(tabela)} dias caíram entre 01/12/2024 e 15/02/2025. "
            "Baixe o período inteiro."
        )
    if tabela.isna().any():
        raise ErroDeDados("Há dias sem valor no CSV.")
    if tabela.index.has_duplicates:
        raise ErroDeDados("Há datas repetidas no CSV.")
    if (np.diff(tabela.index.to_numpy()) != np.timedelta64(1, "D")).any():
        raise ErroDeDados("Faltam dias no meio da série. Baixe o CSV de novo.")
    if tabela.index[0] > DIA_ZERO or tabela.index[-1] < pd.Timestamp("2025-01-25"):
        raise ErroDeDados("A série precisa cobrir de 01/01/2025 a 25/01/2025, pelo menos.")
    if tabela.max() <= 0:
        raise ErroDeDados("Todos os valores são zero. Tente termos com mais buscas.")
