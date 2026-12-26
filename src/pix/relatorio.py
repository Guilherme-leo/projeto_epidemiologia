"""Resultados do caso do Pix: tabelas em CSV e resumo em texto."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..comum.ajuste import Ajuste, leitura, vantagem_seiz
from ..comum.modelos import DIA_REVOGACAO
from .dados import DIA_ZERO, Serie


def _dia(t: float) -> str:
    return (DIA_ZERO + pd.Timedelta(days=float(t))).strftime("%d/%m/%Y")


def _intervalo_inicio(sir: Ajuste) -> str:
    if "t0" not in sir.intervalos:
        return "não calculado"
    baixo, alto = sir.intervalos["t0"]
    return f"{_dia(baixo)} a {_dia(alto)}"


# --- Frases de leitura -------------------------------------------------------
# As frases são escolhidas pelo valor obtido, com regras fixadas de antemão.


def _leitura_modelo(ajustes: dict[str, Ajuste], melhor: Ajuste) -> str:
    segundo = sorted(ajustes.values(), key=lambda a: a.aicc)[1]
    if segundo.delta < 2:
        forca = (
            f"mas a diferença para o {segundo.modelo.rotulo} é menor que 2 pontos, "
            "então os dados não separam os dois modelos"
        )
    elif segundo.delta < 10:
        forca = f"com apoio moderado sobre o {segundo.modelo.rotulo}"
    else:
        forca = f"com apoio forte sobre o {segundo.modelo.rotulo}"
    return f"O menor AICc foi o do modelo {melhor.modelo.rotulo}, {forca}."


def _leitura_inicio(sir: Ajuste, inicios: dict[float, float]) -> str:
    """Junta o intervalo do bootstrap com a variação da fração inicial."""
    if "t0" in sir.presos:
        return (
            "A data de início ficou presa no limite permitido na busca, portanto os dados "
            "não a determinam."
        )
    if "t0" not in sir.intervalos:
        return "O intervalo de confiança da data de início não foi calculado."
    baixo = min(sir.intervalos["t0"][0], *inicios.values())
    alto = max(sir.intervalos["t0"][1], *inicios.values())
    faixa = f"Somadas as duas fontes de incerteza, a faixa vai de {_dia(baixo)} a {_dia(alto)}"
    if alto < 0:
        return f"{faixa} e termina antes da data em que a norma passou a valer."
    if baixo >= 1:
        return f"{faixa} e começa depois da data em que a norma passou a valer."
    return f"{faixa} e inclui a data em que a norma passou a valer."


def _leitura_intervencao(ajustes: dict[str, Ajuste]) -> str:
    ganho = ajustes["SIR"].aicc - ajustes["INT"].aicc
    if ganho > 2:
        return (
            "Incluir uma queda do contágio em 15 de janeiro melhorou o ajuste em relação ao "
            "SIR simples, mesmo descontado o parâmetro a mais."
        )
    return (
        "Incluir uma queda do contágio em 15 de janeiro não melhorou o ajuste o bastante para "
        "justificar o parâmetro a mais, portanto os dados não mostram efeito separável da "
        "revogação."
    )


def _aviso_presos(ajustes: dict[str, Ajuste]) -> str:
    itens = [f"{a.modelo.rotulo} ({', '.join(a.presos)})" for a in ajustes.values() if a.presos]
    if not itens:
        return "Nenhum parâmetro ficou preso nos limites da busca."
    return (
        "Ficaram presos nos limites da busca, e não devem ser interpretados, os parâmetros: "
        + "; ".join(itens)
        + "."
    )


# --- Arquivos -----------------------------------------------------------------


def salvar_tabelas(
    serie: Serie, ajustes: dict[str, Ajuste], cenarios: pd.DataFrame, pasta: Path
) -> None:
    comparacao = pd.DataFrame(
        {
            "modelo": a.modelo.rotulo,
            "n_parametros": a.n_parametros,
            "AICc": a.aicc,
            "delta_AICc": a.delta,
            "peso_Akaike": a.peso,
            "RMSE": a.rmse,
            "R2": a.r2,
            "autocorrelacao_residuos": a.autocorrelacao,
        }
        for a in ajustes.values()
    )
    comparacao.to_csv(pasta / "comparacao_modelos.csv", index=False)

    linhas = []
    for a in ajustes.values():
        for p in a.modelo.parametros:
            baixo, alto = a.intervalos.get(p.nome, (float("nan"), float("nan")))
            linhas.append(
                {
                    "modelo": a.modelo.rotulo,
                    "parametro": p.nome,
                    "descricao": p.descricao,
                    "estimativa": a.parametros[p.nome],
                    "ic95_inferior": baixo,
                    "ic95_superior": alto,
                    "preso_no_limite": p.nome in a.presos,
                }
            )
        for nome, valor in (("kappa", a.kappa), ("fundo", a.fundo)):
            linhas.append({"modelo": a.modelo.rotulo, "parametro": nome, "estimativa": valor})
    pd.DataFrame(linhas).to_csv(pasta / "parametros.csv", index=False)

    curvas = pd.DataFrame({"data": serie.datas, "observado": serie.y})
    for nome, a in ajustes.items():
        curvas[f"previsto_{nome}"] = a.previsto
    curvas.to_csv(pasta / "curvas.csv", index=False)
    cenarios.to_csv(pasta / "cenarios.csv", index=False)


def montar_resumo(
    serie: Serie,
    ajustes: dict[str, Ajuste],
    melhor: Ajuste,
    inicios: dict[float, float],
    reducao_observada: float,
) -> str:
    """Texto com os principais números, mostrado na tela e salvo em resumo.txt."""
    sir, seiz = ajustes["SIR"], ajustes["SEIZ"]
    revogacao = serie.t == DIA_REVOGACAO
    # Queda do contágio que impede o crescimento no começo do surto.
    limiar = 100.0 * (1.0 - 1.0 / ajustes["INT"].parametros["R0"])

    vantagem, _ = vantagem_seiz(sir, seiz, len(serie.y))

    linhas = [
        f"Dias na série: {len(serie.y)} | pico: {serie.datas[int(serie.y.argmax())]:%d/%m/%Y}",
        "",
        f"{'Modelo':<30}{'AICc':>9}{'delta':>8}{'peso':>7}{'RMSE':>7}{'R2':>7}",
    ]
    for a in ajustes.values():
        linhas.append(
            f"{a.modelo.rotulo:<30}{a.aicc:>9.1f}{a.delta:>8.1f}{a.peso:>7.2f}"
            f"{a.rmse:>7.1f}{a.r2:>7.2f}"
        )
    linhas += [
        "",
        _leitura_modelo(ajustes, melhor),
        f"Vantagem do SEIZ sobre o SIR, descontada a semelhança entre dias vizinhos: "
        f"{vantagem:.1f} ({leitura(vantagem)}).",
        f"Início estimado do boato, pelo SIR: {_dia(sir.parametros['t0'])} "
        f"(intervalo de 95%: {_intervalo_inicio(sir)}).",
        "Início conforme a fração infectada inicial: "
        + "; ".join(f"{i0:g} -> {_dia(t0)}" for i0, t0 in inicios.items())
        + ".",
        _leitura_inicio(sir, inicios),
        _leitura_intervencao(ajustes),
        f"Redução atribuída à resposta de 15/01 no SIR com intervenção: {reducao_observada:.0f}%.",
        f"Queda do contágio que impediria o crescimento no começo: mais de {limiar:.0f}%.",
        f"Interesse em 15/01: {serie.y[revogacao][0]:.0f} pontos observados, "
        f"{sir.previsto[revogacao][0]:.0f} previstos pelo SIR.",
        f"Salto do SEIZ no início do boato: {seiz.kappa * seiz.i0:.1f} pontos.",
        _aviso_presos(ajustes),
    ]
    return "\n".join(linhas)
