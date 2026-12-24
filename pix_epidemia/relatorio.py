from __future__ import annotations

from pathlib import Path

import pandas as pd

from .ajuste import Ajuste
from .dados import DIA_ZERO, Serie
from .modelos import DIA_REVOGACAO

# Nome do comando LaTeX para cada parâmetro (comandos só aceitam letras).
COMANDO = {
    "R0": "Rzero",
    "gama": "gama",
    "t0": "inicio",
    "eta": "etaP",
    "epsilon": "epsP",
    "p": "pP",
    "b": "bP",
    "z0": "zP",
}


def _dia(t: float) -> str:
    return (DIA_ZERO + pd.Timedelta(days=float(t))).strftime("%d/%m/%Y")


def _numero(valor: float, casas: int = 2) -> str:
    texto = f"{valor:.{casas}f}".replace(".", "{,}")
    return rf"\ensuremath{{{texto}}}"


def _valor(nome: str, valor: float) -> str:
    if nome == "t0":
        return _dia(valor)
    return _numero(valor, 4 if nome == "z0" else 2)


def _intervalo(ajuste: Ajuste, nome: str) -> str:
    if nome not in ajuste.intervalos:
        return "não calculado"
    baixo, alto = ajuste.intervalos[nome]
    return f"{_valor(nome, baixo)} a {_valor(nome, alto)}"


# --- Frases de leitura -------------------------------------------------------
# O texto do artigo não pode afirmar um resultado antes de ele existir. Estas
# frases são escolhidas pelo valor obtido, com regras fixadas de antemão.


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


def salvar_macros(
    serie: Serie,
    ajustes: dict[str, Ajuste],
    inicios: dict[float, float],
    cenarios: pd.DataFrame,
    reducao_observada: float,
    pasta: Path,
) -> None:
    """Escreve resultados.tex, lido por artigo.tex."""
    m: dict[str, str] = {}
    for nome, a in ajustes.items():
        m[f"AICc{nome}"] = _numero(a.aicc, 1)
        m[f"dAICc{nome}"] = _numero(a.delta, 1)
        m[f"peso{nome}"] = _numero(a.peso, 2)
        m[f"RMSE{nome}"] = _numero(a.rmse, 1)
        m[f"Rdois{nome}"] = _numero(a.r2, 2)
        m[f"autocorr{nome}"] = _numero(a.autocorrelacao, 2)
        for p in a.modelo.nomes:
            m[f"{COMANDO[p]}{nome}"] = _valor(p, a.parametros[p])
            m[f"{COMANDO[p]}{nome}ic"] = _intervalo(a, p)

    def cenario(dia: float, eficacia: float) -> str:
        linha = cenarios[(cenarios["dia"] == dia) & (cenarios["eficacia"] == eficacia)]
        return _numero(float(linha["reducao_pct"].iloc[0]), 0) + r"\%"

    m["dataPico"] = serie.datas[int(serie.y.argmax())].strftime("%d/%m/%Y")
    m["numeroDias"] = str(len(serie.y))
    m["inicioIbaixo"] = _dia(inicios[1e-5])
    m["inicioIalto"] = _dia(inicios[1e-3])
    m["reducaoObservada"] = _numero(reducao_observada, 0) + r"\%"
    m["cenarioCedo"] = cenario(2.0, 0.50)
    m["cenarioMeio"] = cenario(7.0, 0.50)
    m["cenarioTarde"] = cenario(DIA_REVOGACAO, 0.50)
    m["cenarioForte"] = cenario(2.0, 0.75)
    # Queda do contágio que impede o crescimento no começo do surto.
    m["limiar"] = _numero(100.0 * (1.0 - 1.0 / ajustes["INT"].parametros["R0"]), 0) + r"\%"
    revogacao = serie.t == DIA_REVOGACAO
    m["obsRevogacao"] = _numero(float(serie.y[revogacao][0]), 0)
    m["prevRevogacao"] = _numero(float(ajustes["SIR"].previsto[revogacao][0]), 0)
    m["saltoSEIZ"] = _numero(ajustes["SEIZ"].kappa * ajustes["SEIZ"].i0, 1)
    m["leituraModelo"] = _leitura_modelo(ajustes, min(ajustes.values(), key=lambda a: a.aicc))
    m["leituraInicio"] = _leitura_inicio(ajustes["SIR"], inicios)
    m["leituraIntervencao"] = _leitura_intervencao(ajustes)
    m["avisoPresos"] = _aviso_presos(ajustes)

    linhas = ["% Gerado por main.py. Não edite: rode o programa de novo."]
    linhas += [rf"\newcommand{{\{nome}}}{{{valor}}}" for nome, valor in m.items()]
    (pasta / "resultados.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def resumo(
    ajustes: dict[str, Ajuste],
    melhor: Ajuste,
    inicios: dict[float, float],
    reducao_observada: float,
) -> str:
    linhas = ["", f"{'Modelo':<30}{'AICc':>9}{'delta':>8}{'peso':>7}{'RMSE':>7}{'R2':>7}"]
    for a in ajustes.values():
        linhas.append(
            f"{a.modelo.rotulo:<30}{a.aicc:>9.1f}{a.delta:>8.1f}{a.peso:>7.2f}"
            f"{a.rmse:>7.1f}{a.r2:>7.2f}"
        )
    linhas += [
        "",
        _leitura_modelo(ajustes, melhor),
        f"Início estimado do boato, pelo SIR: {_dia(ajustes['SIR'].parametros['t0'])} "
        f"(intervalo de 95%: {_intervalo(ajustes['SIR'], 't0')}).",
        "Início conforme a fração infectada inicial: "
        + "; ".join(f"{i0:g} -> {_dia(t0)}" for i0, t0 in inicios.items())
        + ".",
        _leitura_inicio(ajustes["SIR"], inicios),
        _leitura_intervencao(ajustes),
        f"Redução atribuída à resposta de 15/01 no SIR com intervenção: {reducao_observada:.0f}%.",
        _aviso_presos(ajustes),
    ]
    return "\n".join(linhas)