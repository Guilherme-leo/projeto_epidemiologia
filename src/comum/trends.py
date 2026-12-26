"""Leitura do CSV que o site do Google Trends exporta.

O arquivo traz algumas linhas de texto antes da tabela, usa "<1" para valores
muito baixos e muda o nome da coluna de data conforme o idioma da página.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

NOMES_DATA_DIARIA = {"dia", "day", "data", "date", "time", "tempo", "hora"}
NOMES_DATA_NAO_DIARIA = {"semana", "week", "mês", "mes", "month"}


class ErroDeDados(ValueError):
    """Problema no arquivo de entrada, com mensagem pronta para o usuário."""


def _primeiro_campo(linha: str) -> str:
    for separador in (",", ";", "\t"):
        linha = linha.split(separador)[0]
    return linha.strip().strip('"').strip().lower()


def _localizar_tabela(linhas: list[str], arquivo: str, periodo: str) -> tuple[int, str]:
    """Devolve o número da linha de cabeçalho e o separador usado no arquivo."""
    for numero, linha in enumerate(linhas):
        campo = _primeiro_campo(linha)
        if campo in NOMES_DATA_NAO_DIARIA:
            raise ErroDeDados(
                f"{arquivo}: o CSV está em frequência semanal ou mensal. Para receber "
                f"dados diários, baixe exatamente o período {periodo}."
            )
        if campo in NOMES_DATA_DIARIA:
            separador = max((",", ";", "\t"), key=linha.count)
            if linha.count(separador) > 0:
                return numero, separador
    raise ErroDeDados(
        f"{arquivo}: não encontrei a linha de cabeçalho (Dia, Day, Data...). "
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


def ler_csv(caminho: Path, periodo: str) -> pd.DataFrame:
    """Lê o CSV e devolve uma tabela com um dia por linha e um termo por coluna."""
    linhas = caminho.read_text(encoding="utf-8-sig").splitlines()
    inicio, separador = _localizar_tabela(linhas, caminho.name, periodo)
    registros = [r for r in csv.reader(linhas[inicio:], delimiter=separador) if any(r)]
    cabecalho, corpo = registros[0], registros[1:]

    colunas = [
        i
        for i, nome in enumerate(cabecalho)
        if i > 0 and nome.strip() and nome.strip().lower() != "ispartial"
    ]
    if not colunas or not corpo:
        raise ErroDeDados(f"{caminho.name}: o CSV não tem coluna de termo ou linha de dados.")

    datas = pd.DatetimeIndex([_para_data(r[0]) for r in corpo])
    valores = np.array([[_para_numero(r[i]) for i in colunas] for r in corpo])
    return pd.DataFrame(valores, index=datas, columns=[cabecalho[i] for i in colunas])


def conferir_serie(serie: pd.Series, arquivo: str) -> None:
    """Recusa série com dia vazio, repetido ou faltando, ou toda igual a zero."""
    if serie.isna().any():
        raise ErroDeDados(f"{arquivo}: há dias sem valor no CSV.")
    if serie.index.has_duplicates:
        raise ErroDeDados(f"{arquivo}: há datas repetidas no CSV.")
    if (np.diff(serie.index.to_numpy()) != np.timedelta64(1, "D")).any():
        raise ErroDeDados(f"{arquivo}: faltam dias no meio da série. Baixe o CSV de novo.")
    if serie.max() <= 0:
        raise ErroDeDados(f"{arquivo}: todos os valores são zero.")
