"""Executa o caso da Momo, da leitura dos dados à figura."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .comparacao import (
    ANTES_AMPLA,
    ANTES_DO_PICO,
    DEPOIS_AMPLA,
    DEPOIS_DO_PICO,
    comparar,
)
from .dados import carregar, recortar
from .graficos import figura_paises
from .relatorio import (
    linha_comparacao,
    linhas_parametros,
    montar_resumo,
    salvar_tabelas,
    tabela_curvas,
)


def opcoes(leitor: argparse.ArgumentParser, raiz: Path) -> None:
    leitor.add_argument("--dados", type=Path, default=raiz / "dados" / "momo",
                        help="pasta com os quatro CSVs")
    leitor.add_argument("--partidas", type=int, default=30,
                        help="pontos iniciais sorteados por modelo (padrão: 30)")
    leitor.add_argument("--semente", type=int, default=2019, help="semente aleatória")


def executar(argumentos: argparse.Namespace, raiz: Path) -> None:
    # Lê e confere os quatro arquivos antes de começar a parte demorada.
    series = carregar(argumentos.dados)
    janelas = {n: recortar(s, ANTES_DO_PICO, DEPOIS_DO_PICO, n) for n, s in series.items()}
    amplas = {n: recortar(s, ANTES_AMPLA, DEPOIS_AMPLA, n) for n, s in series.items()}

    # Sorteios separados: a segunda etapa da busca não altera os da primeira.
    rng = np.random.default_rng(argumentos.semente)
    rng_refino = np.random.default_rng([argumentos.semente, 1])
    ajustes, comparacoes, parametros, curvas = {}, [], [], []
    for pais in series:
        print(f"Ajustando {pais}, janelas de {len(janelas[pais])} e {len(amplas[pais])} dias...",
              flush=True)
        recortes = {"principal": janelas[pais], "ampla": amplas[pais]}
        resultados = comparar(recortes, rng, rng_refino, argumentos.partidas)
        for janela, (resultado, medidas) in resultados.items():
            serie = recortes[janela]
            comparacoes.append(linha_comparacao(pais, janela, serie, resultado, medidas))
            parametros += linhas_parametros(pais, janela, resultado)
            if janela == "principal":
                ajustes[pais] = resultado
                curvas.append(tabela_curvas(pais, serie, resultado))

    pasta = raiz / "resultados" / "momo"
    pasta.mkdir(parents=True, exist_ok=True)
    figura_paises(janelas, ajustes, pasta)
    salvar_tabelas(comparacoes, parametros, curvas, pasta)

    resumo = montar_resumo(comparacoes, argumentos.partidas, argumentos.semente)
    (pasta / "resumo.txt").write_text(resumo + "\n", encoding="utf-8")
    print("\n" + resumo)
    print(f"\nArquivos salvos em: {pasta}")
