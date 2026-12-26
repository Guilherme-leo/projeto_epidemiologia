"""Executa o caso do Pix, da leitura dos dados às figuras."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..comum.ajuste import ajustar, bootstrap, comparar, sensibilidade_inicio
from ..comum.modelos import MODELOS, SIR_INT, simular
from .cenarios import simular_cenarios
from .dados import DIA_ZERO, FIM_JANELA, INICIO_JANELA, Serie, carregar
from .graficos import figura_ajuste, figura_cenarios
from .relatorio import montar_resumo, salvar_tabelas

PARAMETROS_DEMO = {"R0": 3.0, "gama": 0.35, "t0": -3.0, "eta": 0.6}


def serie_sintetica(rng: np.random.Generator) -> Serie:
    """Surto inventado, com parâmetros conhecidos, só para testar o programa."""
    datas = pd.date_range(INICIO_JANELA, FIM_JANELA, freq="D")
    t = (datas - DIA_ZERO).days.to_numpy(dtype=float)
    infectados = simular(SIR_INT, PARAMETROS_DEMO, t)
    y = 3.0 + 95.0 * infectados / infectados.max() + rng.normal(0.0, 2.0, len(t))
    y = np.clip(y, 0.0, None)
    return Serie(datas, t, 100.0 * y / y.max(), ("sintético",), sintetica=True)


def opcoes(leitor: argparse.ArgumentParser, raiz: Path) -> None:
    leitor.add_argument("--csv", type=Path, default=raiz / "dados" / "pix" / "multiTimeline.csv",
                        help="CSV exportado pelo Google Trends")
    leitor.add_argument("--demo", action="store_true", help="usa dados sintéticos")
    leitor.add_argument("--partidas", type=int, default=30,
                        help="pontos iniciais sorteados por modelo (padrão: 30)")
    leitor.add_argument("--bootstrap", type=int, default=200,
                        help="repetições para os intervalos de 95%% (0 desliga)")
    leitor.add_argument("--semente", type=int, default=2025, help="semente aleatória")


def executar(argumentos: argparse.Namespace, raiz: Path) -> None:
    rng = np.random.default_rng(argumentos.semente)
    serie = serie_sintetica(rng) if argumentos.demo else carregar(argumentos.csv)

    # O teste com dados sintéticos não se mistura com o resultado real.
    pasta = raiz / "resultados" / ("pix_demo" if argumentos.demo else "pix")
    pasta.mkdir(parents=True, exist_ok=True)
    print(f"Série: {', '.join(serie.termos)} | {len(serie.y)} dias")

    # Sorteio separado: a segunda etapa da busca não altera os sorteios seguintes.
    rng_refino = np.random.default_rng([argumentos.semente, 1])
    ajustes = {}
    for modelo in MODELOS:
        print(f"Ajustando {modelo.rotulo}...", flush=True)
        ajustes[modelo.nome] = ajustar(
            modelo, serie.t, serie.y, rng, argumentos.partidas, rng_refino=rng_refino)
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

    resumo = montar_resumo(serie, ajustes, melhor, inicios, reducao_observada)
    if argumentos.demo:
        resumo += f"\n\nValores usados para criar os dados sintéticos: {PARAMETROS_DEMO}"
    (pasta / "resumo.txt").write_text(resumo + "\n", encoding="utf-8")
    print("\n" + resumo)
    print(f"\nArquivos salvos em: {pasta}")
