"""Ajuste por mínimos quadrados, comparação de modelos e incerteza.

A série observada é descrita por y(t) = c + kappa * I(t), em que c é o nível de
buscas de sempre e kappa converte fração infectada em pontos do Google Trends.
Para cada tentativa de parâmetros do modelo, c e kappa são resolvidos de forma
exata (mínimos quadrados com valores não negativos), o que tira duas incógnitas
da busca numérica.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, nnls

from .modelos import I0_PADRAO, Modelo, simular

RESIDUO_DE_FALHA = 1e3
MARGEM_LIMITE = 0.01  # a 1% do limite, o parâmetro é considerado "preso"


@dataclass
class Ajuste:
    modelo: Modelo
    parametros: dict[str, float]
    kappa: float
    fundo: float
    previsto: np.ndarray
    i0: float
    sse: float
    aicc: float
    rmse: float
    r2: float
    autocorrelacao: float
    presos: list[str]
    delta: float = np.nan
    peso: float = np.nan
    intervalos: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def n_parametros(self) -> int:
        # parâmetros do modelo + kappa + fundo + variância do erro
        return len(self.modelo.parametros) + 3


def _decodificar(modelo: Modelo, u: np.ndarray) -> dict[str, float]:
    # u vive em [1, 2]: com isso o passo relativo do otimizador fica quase
    # igual para todos os parâmetros, inclusive perto do limite inferior.
    return {p.nome: p.de_unitario(ui - 1.0) for p, ui in zip(modelo.parametros, u)}


def _codificar(modelo: Modelo, parametros: dict[str, float]) -> np.ndarray:
    u = [1.0 + p.para_unitario(parametros[p.nome]) for p in modelo.parametros]
    return np.clip(np.array(u), 1.0 + 1e-6, 2.0 - 1e-6)


def _escalar(infectados: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Melhor kappa e fundo, ambos não negativos, para uma curva I(t) dada."""
    maior = infectados.max()
    if maior <= 0:
        fundo = float(y.mean())
        return 0.0, fundo, np.full_like(y, fundo)
    matriz = np.column_stack([infectados / maior, np.ones_like(y)])
    coeficientes, _ = nnls(matriz, y)
    return float(coeficientes[0] / maior), float(coeficientes[1]), matriz @ coeficientes


def _residuos(
    u: np.ndarray, modelo: Modelo, t: np.ndarray, y: np.ndarray, i0: float
) -> np.ndarray:
    try:
        infectados = simular(modelo, _decodificar(modelo, u), t, i0)
    except RuntimeError:
        return np.full_like(y, RESIDUO_DE_FALHA)
    if not np.isfinite(infectados).all():
        return np.full_like(y, RESIDUO_DE_FALHA)
    return _escalar(infectados, y)[2] - y


def _otimizar(
    modelo: Modelo, t: np.ndarray, y: np.ndarray, i0: float, partidas: list[np.ndarray]
) -> np.ndarray:
    melhor_u, melhor_custo = partidas[0], np.inf
    for partida in partidas:
        solucao = least_squares(
            _residuos,
            partida,
            bounds=(1.0, 2.0),
            args=(modelo, t, y, i0),
            diff_step=1e-4,
            max_nfev=150,
        )
        if solucao.cost < melhor_custo:
            melhor_u, melhor_custo = solucao.x, solucao.cost
    return melhor_u


def ajustar(
    modelo: Modelo,
    t: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_partidas: int = 30,
    i0: float = I0_PADRAO,
    chute: dict[str, float] | None = None,
) -> Ajuste:
    """Ajusta um modelo a partir de vários pontos iniciais sorteados."""
    dimensao = len(modelo.parametros)
    partidas = [rng.uniform(1.02, 1.98, dimensao) for _ in range(n_partidas)]
    if chute is not None:
        partidas.insert(0, _codificar(modelo, chute))
    u = _otimizar(modelo, t, y, i0, partidas)

    parametros = _decodificar(modelo, u)
    kappa, fundo, previsto = _escalar(simular(modelo, parametros, t, i0), y)
    residuos = y - previsto
    sse = float(residuos @ residuos)
    n, k = len(y), dimensao + 3
    aicc = n * np.log(max(sse, 1e-12) / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
    centrados = residuos - residuos.mean()
    variancia = float(centrados @ centrados)

    return Ajuste(
        modelo=modelo,
        parametros=parametros,
        kappa=kappa,
        fundo=fundo,
        previsto=previsto,
        i0=i0,
        sse=sse,
        aicc=float(aicc),
        rmse=float(np.sqrt(sse / n)),
        r2=float(1.0 - sse / np.sum((y - y.mean()) ** 2)),
        autocorrelacao=float(centrados[1:] @ centrados[:-1] / variancia) if variancia > 0 else 0.0,
        presos=[
            p.nome
            for p, ui in zip(modelo.parametros, u)
            if ui - 1.0 < MARGEM_LIMITE or 2.0 - ui < MARGEM_LIMITE
        ],
    )


def comparar(ajustes: dict[str, Ajuste]) -> Ajuste:
    """Preenche delta de AICc e peso de Akaike; devolve o modelo preferido."""
    melhor = min(ajustes.values(), key=lambda a: a.aicc)
    for a in ajustes.values():
        a.delta = a.aicc - melhor.aicc
    soma = sum(np.exp(-0.5 * a.delta) for a in ajustes.values())
    for a in ajustes.values():
        a.peso = float(np.exp(-0.5 * a.delta) / soma)
    return melhor


def bootstrap(
    ajuste: Ajuste,
    t: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    repeticoes: int = 200,
    tamanho_bloco: int = 7,
) -> None:
    """Intervalos de 95% por reamostragem dos resíduos em blocos de 7 dias.

    Os blocos preservam parte da dependência entre dias vizinhos, que um sorteio
    dia a dia destruiria.
    """
    if repeticoes <= 0:
        return
    n = len(y)
    residuos = y - ajuste.previsto
    residuos = residuos - residuos.mean()
    partida = _codificar(ajuste.modelo, ajuste.parametros)
    n_blocos = int(np.ceil(n / tamanho_bloco))

    amostras = []
    for _ in range(repeticoes):
        inicios = rng.integers(0, n - tamanho_bloco + 1, n_blocos)
        sorteio = np.concatenate([residuos[a : a + tamanho_bloco] for a in inicios])[:n]
        y_novo = np.clip(ajuste.previsto + sorteio, 0.0, None)
        vizinha = np.clip(partida + rng.normal(0.0, 0.05, len(partida)), 1.001, 1.999)
        u = _otimizar(ajuste.modelo, t, y_novo, ajuste.i0, [partida, vizinha])
        amostras.append(list(_decodificar(ajuste.modelo, u).values()))

    baixos, altos = np.percentile(np.array(amostras), [2.5, 97.5], axis=0)
    ajuste.intervalos = {
        nome: (float(a), float(b)) for nome, a, b in zip(ajuste.modelo.nomes, baixos, altos)
    }


def sensibilidade_inicio(
    ajuste: Ajuste,
    t: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_partidas: int,
    valores_i0: tuple[float, ...] = (1e-5, 1e-4, 1e-3),
) -> dict[float, float]:
    """Data de início estimada para diferentes frações infectadas iniciais.

    I0 e t0 não podem ser estimados juntos: começar antes com menos gente ou
    depois com mais gente produz a mesma curva. Por isso I0 é fixado e a
    dependência é mostrada.
    """
    resultado = {}
    for i0 in valores_i0:
        if i0 == ajuste.i0:
            resultado[i0] = ajuste.parametros["t0"]
        else:
            novo = ajustar(ajuste.modelo, t, y, rng, n_partidas, i0, chute=ajuste.parametros)
            resultado[i0] = novo.parametros["t0"]
    return resultado
