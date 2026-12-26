"""Ajusta modelos de epidemia a boatos, com dados de busca do Google Trends.

    python main.py pix           boato da taxação do Pix (2025)
    python main.py pix --demo    teste com dados sintéticos
    python main.py momo          desafio da Momo em quatro países (2019)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.comum.trends import ErroDeDados
from src.momo import caso as momo
from src.pix import caso as pix

RAIZ = Path(__file__).resolve().parent
CASOS = {
    "pix": (pix, "boato da taxação do Pix (Brasil, 2025)"),
    "momo": (momo, "desafio da Momo em quatro países (2019)"),
}


def main() -> int:
    leitor = argparse.ArgumentParser(description="Ajusta modelos de epidemia a boatos.")
    casos = leitor.add_subparsers(dest="caso", required=True, metavar="{pix,momo}")
    for nome, (modulo, descricao) in CASOS.items():
        modulo.opcoes(casos.add_parser(nome, help=descricao, description=descricao), RAIZ)
    argumentos = leitor.parse_args()

    if argumentos.partidas < 1:
        leitor.error("--partidas precisa ser ao menos 1")
    if getattr(argumentos, "bootstrap", 0) < 0:
        leitor.error("--bootstrap não pode ser negativo")

    try:
        CASOS[argumentos.caso][0].executar(argumentos, RAIZ)
    except ErroDeDados as erro:
        print(f"Erro nos dados: {erro}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
