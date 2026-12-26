"""Ajuste por mínimos quadrados, comparação de modelos e incerteza.

A série observada é descrita por y(t) = c + kappa * I(t), em que c é o nível de
buscas de sempre e kappa converte fração infectada em pontos do Google Trends.
Para cada tentativa de parâmetros do modelo, c e kappa são resolvidos de forma
exata (mínimos quadrados com valores não negativos), o que tira duas incógnitas
da busca numérica.

A busca tem duas etapas. A primeira parte de pontos sorteados. A segunda recomeça
em torno das melhores soluções, até o erro parar de cair, porque a primeira pode
parar antes do melhor ajuste de um modelo com muitos parâmetros, como o SEIZ.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, nnls

from .modelos import I0_PADRAO, Modelo, simular

RESIDUO_DE_FALHA = 1e3
MARGEM_LIMITE = 0.01  # a 1% do limite, o parâmetro é considerado "preso"
EMPATE = 2.0  # diferença de AICc abaixo da qual os modelos não se separam

# Segunda etapa da busca. As distâncias são frações da faixa de cada parâmetro.
SOLUCOES_MANTIDAS = 4
DISTANCIA_MINIMA = 0.1  # soluções mais próximas do que isso contam como uma só
DESLOCAMENTOS = (-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0)  # dias
VIZINHAS_SORTEADAS = 3
DESVIO_DAS_VIZINHAS = 0.08
RODADAS_MAXIMAS = 10
RODADAS_SEM_MELHORA = 2
MELHORA_MINIMA = 1e-4  # queda relativa do erro que conta como melhora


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

    @property
    def penalidade(self) -> float:
        n, k = len(self.previsto), self.n_parametros
        return 2 * k + 2 * k * (k + 1) / (n - k - 1)


def decodificar(modelo: Modelo, u: np.ndarray) -> dict[str, float]:
    # u vive em [1, 2]: com isso o passo relativo do otimizador fica quase
    # igual para todos os parâmetros, inclusive perto do limite inferior.
    return {p.nome: p.de_unitario(ui - 1.0) for p, ui in zip(modelo.parametros, u)}


def _codificar(modelo: Modelo, parametros: dict[str, float]) -> np.ndarray:
    u = [1.0 + p.para_unitario(parametros[p.nome]) for p in modelo.parametros]
    return np.clip(np.array(u), 1.0 + 1e-6, 2.0 - 1e-6)


def escalar(infectados: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray]:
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
        infectados = simular(modelo, decodificar(modelo, u), t, i0)
    except RuntimeError:
        return np.full_like(y, RESIDUO_DE_FALHA)
    if not np.isfinite(infectados).all():
        return np.full_like(y, RESIDUO_DE_FALHA)
    return escalar(infectados, y)[2] - y


def tentar(
    residuos: Callable[..., np.ndarray], args: tuple, partidas: list[np.ndarray]
) -> list[tuple[float, np.ndarray]]:
    """Otimiza a partir de cada ponto; devolve (custo, solução), do menor custo ao maior.

    `args` traz o modelo, os dias, os valores observados e o que mais `residuos` pedir.
    """
    solucoes = []
    for partida in partidas:
        solucao = least_squares(
            residuos,
            partida,
            bounds=(1.0, 2.0),
            args=args,
            diff_step=1e-4,
            max_nfev=150,
        )
        solucoes.append((float(solucao.cost), solucao.x))
    return sorted(solucoes, key=lambda s: s[0])


def _distintas(solucoes: list[tuple[float, np.ndarray]]) -> list[np.ndarray]:
    """As melhores soluções que não são quase iguais entre si."""
    escolhidas: list[np.ndarray] = []
    for _, u in solucoes:
        if all(np.abs(u - outra).max() > DISTANCIA_MINIMA for outra in escolhidas):
            escolhidas.append(u)
        if len(escolhidas) == SOLUCOES_MANTIDAS:
            break
    return escolhidas


def _vizinhas(modelo: Modelo, u: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Novos pontos de partida em torno de uma solução.

    O otimizador não atravessa sozinho a virada de um dia: quando o início passa
    por ela, a curva salta naquele dia. Por isso o início é deslocado de propósito.
    """
    novas = []
    posicao = modelo.nomes.index("t0")
    inicio = modelo.parametros[posicao]
    for dias in DESLOCAMENTOS:
        nova = u.copy()
        nova[posicao] += dias / (inicio.maximo - inicio.minimo)
        novas.append(nova)
    if "epsilon" in modelo.nomes:
        # Trocar gama e epsilon entre si leva a curvas parecidas, em outra região da busca.
        p = decodificar(modelo, u)
        novas.append(_codificar(modelo, {**p, "gama": p["epsilon"], "epsilon": p["gama"]}))
    novas += [u + rng.normal(0.0, DESVIO_DAS_VIZINHAS, len(u)) for _ in range(VIZINHAS_SORTEADAS)]
    return [u] + [np.clip(nova, 1.001, 1.999) for nova in novas]


def refinar(
    residuos: Callable[..., np.ndarray],
    args: tuple,
    solucoes: list[tuple[float, np.ndarray]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Segunda etapa da busca; a solução só é trocada quando o erro diminui."""
    melhor_custo, melhor_u = solucoes[0]
    sem_melhora = 0
    for _ in range(RODADAS_MAXIMAS):
        partidas = [v for u in _distintas(solucoes) for v in _vizinhas(args[0], u, rng)]
        solucoes = tentar(residuos, args, partidas)
        if solucoes[0][0] < melhor_custo * (1.0 - MELHORA_MINIMA):
            melhor_custo, melhor_u = solucoes[0]
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora == RODADAS_SEM_MELHORA:
                break
    return melhor_u


def ajustar(
    modelo: Modelo,
    t: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_partidas: int = 30,
    i0: float = I0_PADRAO,
    chute: dict[str, float] | None = None,
    rng_refino: np.random.Generator | None = None,
) -> Ajuste:
    """Ajusta um modelo a partir de pontos sorteados; com `rng_refino`, faz a segunda etapa."""
    dimensao = len(modelo.parametros)
    partidas = [rng.uniform(1.02, 1.98, dimensao) for _ in range(n_partidas)]
    if chute is not None:
        partidas.insert(0, _codificar(modelo, chute))
    args = (modelo, t, y, i0)
    solucoes = tentar(_residuos, args, partidas)
    u = solucoes[0][1]
    if rng_refino is not None:
        u = refinar(_residuos, args, solucoes, rng_refino)

    parametros = decodificar(modelo, u)
    kappa, fundo, previsto = escalar(simular(modelo, parametros, t, i0), y)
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


def vantagem_seiz(sir: Ajuste, seiz: Ajuste, n: int) -> tuple[float, float]:
    """Diferença de AICc a favor do SEIZ, com menos dias quando eles se repetem.

    Se os resíduos de dias vizinhos têm correlação r, n dias valem cerca de
    n (1 - r) / (1 + r) dias independentes. Usa-se a maior correlação entre os
    dois modelos, que é a escolha mais cautelosa.
    """
    r = min(max(sir.autocorrelacao, seiz.autocorrelacao, 0.0), 0.99)
    n_efetivo = n * (1.0 - r) / (1.0 + r)
    ganho = n_efetivo * np.log(sir.sse / seiz.sse)
    return float(ganho - (seiz.penalidade - sir.penalidade)), float(n_efetivo)


def leitura(vantagem: float) -> str:
    if vantagem > EMPATE:
        return "favorece o SEIZ"
    if vantagem < -EMPATE:
        return "favorece o SIR"
    return "não separa os modelos"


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
        args = (ajuste.modelo, t, y_novo, ajuste.i0)
        u = tentar(_residuos, args, [partida, vizinha])[0][1]
        amostras.append(list(decodificar(ajuste.modelo, u).values()))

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
