"""Resultados do caso da Momo: tabelas em CSV e resumo em texto."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..comum.ajuste import leitura
from .comparacao import Resultado


def linha_comparacao(
    pais: str, janela: str, serie: pd.Series, ajustes: dict[str, Resultado],
    medidas: dict[str, float],
) -> dict[str, object]:
    return {
        "pais": pais,
        "janela": janela,
        "pico": f"{serie.idxmax():%d/%m/%Y}",
        **medidas,
        "R2_SIR": ajustes["SIR"].r2,
        "R2_SEIZ": ajustes["SEIZ"].r2,
        "salto_inicial_SEIZ": ajustes["SEIZ"].salto,
        "leitura": leitura(medidas["vantagem_SEIZ"]),
    }


def linhas_parametros(
    pais: str, janela: str, ajustes: dict[str, Resultado]
) -> list[dict[str, object]]:
    return [
        {
            "pais": pais,
            "janela": janela,
            "modelo": r.modelo.rotulo,
            "parametro": p.nome,
            "estimativa": r.parametros[p.nome],
            "preso_no_limite": p.nome in r.presos,
        }
        for r in ajustes.values()
        for p in r.modelo.parametros
    ]


def tabela_curvas(pais: str, serie: pd.Series, ajustes: dict[str, Resultado]) -> pd.DataFrame:
    return pd.DataFrame({
        "pais": pais,
        "data": serie.index,
        "observado": serie.to_numpy(),
        "previsto_SIR": ajustes["SIR"].previsto,
        "previsto_SEIZ": ajustes["SEIZ"].previsto,
    })


def salvar_tabelas(
    comparacoes: list[dict[str, object]], parametros: list[dict[str, object]],
    curvas: list[pd.DataFrame], pasta: Path,
) -> None:
    pd.DataFrame(comparacoes).to_csv(pasta / "comparacao_modelos.csv", index=False)
    pd.DataFrame(parametros).to_csv(pasta / "parametros.csv", index=False)
    pd.concat(curvas).to_csv(pasta / "curvas.csv", index=False)


def montar_resumo(comparacoes: list[dict[str, object]], partidas: int, semente: int) -> str:
    """Texto com os principais números, mostrado na tela e salvo em resumo.txt."""
    linhas = [
        f"Partidas por modelo: {partidas} | semente: {semente}",
        "Busca em duas etapas: pontos sorteados e tentativas em torno das melhores soluções.",
        "",
        f"{'País':<16}{'Janela':<11}{'Pico':<12}{'R2 SIR':>7}{'R2 SEIZ':>9}"
        f"{'Vantagem':>10}  Leitura",
    ]
    for c in comparacoes:
        linhas.append(
            f"{c['pais']:<16}{c['janela']:<11}{c['pico']:<12}{c['R2_SIR']:>7.3f}"
            f"{c['R2_SEIZ']:>9.3f}{c['vantagem_SEIZ']:>10.1f}  {c['leitura']}"
        )
    linhas += [
        "",
        "Vantagem: diferença de AICc a favor do SEIZ, já descontada a semelhança",
        "entre dias vizinhos. Entre -2 e 2, os dados não separam os modelos.",
    ]
    return "\n".join(linhas)
