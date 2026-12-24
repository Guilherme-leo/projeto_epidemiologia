from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pix_epidemia.ajuste import ajustar, bootstrap, comparar, sensibilidade_inicio
from pix_epidemia.cenarios import simular_cenarios
from pix_epidemia.dados import (
    DIA_ZERO,
    FIM_JANELA,
    INICIO_JANELA,
    ErroDeDados,
    Serie,
    carregar_trends,
)
from pix_epidemia.graficos import figura_ajuste, figura_cenarios
from pix_epidemia.modelos import MODELOS, SIR_INT, simular
from pix_epidemia.relatorio import resumo, salvar_macros, salvar_tabelas

RAIZ = Path(__file__).resolve().parent
PARAMETROS_DEMO = {"R0": 3.0, "gama": 0.35, "t0": -3.0, "eta": 0.6}


def serie_sintetica(rng: np.random.Generator) -> Serie:
    """Surto inventado, com parâmetros conhecidos, só para testar o programa."""
    datas = pd.date_range(INICIO_JANELA, FIM_JANELA, freq="D")
    t = (datas - DIA_ZERO).days.to_numpy(dtype=float)
    infectados = simular(SIR_INT, PARAMETROS_DEMO, t)
    y = 3.0 + 95.0 * infectados / infectados.max() + rng.normal(0.0, 2.0, len(t))
    y = np.clip(y, 0.0, None)
    return Serie(datas, t, 100.0 * y / y.max(), ("sintético",), sintetica=True)


def ler_argumentos() -> argparse.Namespace:
    leitor = argparse.ArgumentParser(
        description="Ajusta modelos compartimentais ao boato da taxação do Pix.")
    leitor.add_argument("--csv", type=Path, default=RAIZ / "dados" / "multiTimeline.csv",
                        help="CSV exportado pelo Google Trends")
    leitor.add_argument("--demo", action="store_true", help="usa dados sintéticos")
    leitor.add_argument("--partidas", type=int, default=30,
                        help="pontos iniciais sorteados por modelo (padrão: 30)")
    leitor.add_argument("--bootstrap", type=int, default=200,
                        help="repetições para os intervalos de 95%% (0 desliga)")
    leitor.add_argument("--semente", type=int, default=2025, help="semente aleatória")
    argumentos = leitor.parse_args()
    if argumentos.partidas < 1 or argumentos.bootstrap < 0:
        leitor.error("--partidas precisa ser ao menos 1 e --bootstrap não pode ser negativo")
    return argumentos


def main() -> int:
    argumentos = ler_argumentos()
    rng = np.random.default_rng(argumentos.semente)

    try:
        serie = serie_sintetica(rng) if argumentos.demo else carregar_trends(argumentos.csv)
    except ErroDeDados as erro:
        print(f"Erro nos dados: {erro}", file=sys.stderr)
        return 1

    # O resultado sintético nunca vai para a pasta que o artigo lê.
    pasta = RAIZ / "saida_demo" if argumentos.demo else RAIZ / "artigo" / "gerado"
    pasta.mkdir(parents=True, exist_ok=True)
    print(f"Série: {', '.join(serie.termos)} | {len(serie.y)} dias")

    ajustes = {}
    for modelo in MODELOS:
        print(f"Ajustando {modelo.rotulo}...", flush=True)
        ajustes[modelo.nome] = ajustar(modelo, serie.t, serie.y, rng, argumentos.partidas)
    melhor = comparar(ajustes)

    for ajuste in ajustes.values():
        print(f"Calculando intervalos do {ajuste.modelo.rotulo}...", flush=True)
        bootstrap(ajuste, serie.t, serie.y, rng, argumentos.bootstrap)

    print("Testando a data de início e simulando cenários...", flush=True)
    # O SEIZ ajusta a curva sem determinar o início, por isso a data vem sempre do SIR.
    inicios = sensibilidade_inicio(
        ajustes["SIR"], serie.t, serie.y, rng, max(1, argumentos.partidas // 3))
    cenarios, reducao_observada = simular_cenarios(ajustes["INT"], float(serie.t[-1]))

    figura_ajuste(serie, ajustes, pasta)
    figura_cenarios(cenarios, pasta, serie.sintetica)
    salvar_tabelas(serie, ajustes, cenarios, pasta)
    salvar_macros(serie, ajustes, inicios, cenarios, reducao_observada, pasta)

    print(resumo(ajustes, melhor, inicios, reducao_observada))
    if argumentos.demo:
        print(f"\nValores usados para criar os dados sintéticos: {PARAMETROS_DEMO}")
    print(f"\nArquivos salvos em: {pasta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())