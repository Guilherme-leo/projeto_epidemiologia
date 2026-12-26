"""Modelos compartimentais usados para descrever o boato.

Todos trabalham com frações da população alcançável pelo boato (S + ... = 1) e
com o tempo em dias, contados a partir do dia zero de cada caso.

    SIR      suscetíveis, infectados, recuperados
    SIR_INT  SIR cuja taxa de contágio cai a partir da revogação da norma
    SEIZ     suscetíveis, expostos, infectados, céticos, com perda de interesse

"Infectado" significa alguém que está pesquisando ou espalhando o assunto. O dado
mede interesse de busca, não crença no boato.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

I0_PADRAO = 1e-4  # fração infectada no dia em que o boato "começa"
DIA_REVOGACAO = 14.0  # caso do Pix: 15 de janeiro de 2025
LARGURA_TRANSICAO = 0.25  # dias; suaviza o degrau para o integrador


@dataclass(frozen=True)
class Parametro:
    nome: str
    minimo: float
    maximo: float
    log: bool
    descricao: str

    def para_unitario(self, valor: float) -> float:
        if self.log:
            return float(np.log(valor / self.minimo) / np.log(self.maximo / self.minimo))
        return (valor - self.minimo) / (self.maximo - self.minimo)

    def de_unitario(self, u: float) -> float:
        u = min(max(u, 0.0), 1.0)
        if self.log:
            return float(self.minimo * (self.maximo / self.minimo) ** u)
        return self.minimo + u * (self.maximo - self.minimo)


@dataclass(frozen=True)
class Modelo:
    nome: str
    rotulo: str
    parametros: tuple[Parametro, ...]
    derivada: Callable[[float, np.ndarray, dict[str, float]], list[float]]
    estado_inicial: Callable[[dict[str, float], float], list[float]]
    indice_infectados: int
    passo_maximo: float

    @property
    def nomes(self) -> tuple[str, ...]:
        return tuple(p.nome for p in self.parametros)


R0 = Parametro("R0", 1.05, 15.0, True, "número de reprodução inicial")
GAMA = Parametro("gama", 0.03, 3.0, True, "taxa de perda de interesse (1/dia)")
INICIO = Parametro("t0", -31.0, 10.0, False, "início do boato (dias desde o dia zero)")
ETA = Parametro("eta", 0.0, 1.0, False, "redução do contágio após a revogação")
EPSILON = Parametro("epsilon", 0.05, 5.0, True, "taxa de ativação dos expostos (1/dia)")
P = Parametro("p", 0.0, 1.0, False, "fração que adere no primeiro contato")
B = Parametro("b", 1e-3, 5.0, True, "taxa de contato com céticos (1/dia)")
Z0 = Parametro("z0", 1e-5, 0.3, True, "fração inicial de céticos")


# --- SIR -------------------------------------------------------------------


def _sir(t: float, x: np.ndarray, p: dict[str, float]) -> list[float]:
    s, i, _ = x
    novos = p["R0"] * p["gama"] * s * i
    return [-novos, novos - p["gama"] * i, p["gama"] * i]


def _inicial_sir(p: dict[str, float], i0: float) -> list[float]:
    return [1.0 - i0, i0, 0.0]


# --- SIR com intervenção ----------------------------------------------------


def _degrau(t: float, inicio: float) -> float:
    """Passa de 0 a 1 em torno do dia `inicio`."""
    z = np.clip((t - inicio) / LARGURA_TRANSICAO, -50.0, 50.0)
    return float(1.0 / (1.0 + np.exp(-z)))


def _sir_intervencao(t: float, x: np.ndarray, p: dict[str, float]) -> list[float]:
    s, i, _ = x
    dia = p.get("dia_intervencao", DIA_REVOGACAO)
    fator = 1.0 - p["eta"] * _degrau(t, dia)
    novos = p["R0"] * p["gama"] * fator * s * i
    return [-novos, novos - p["gama"] * i, p["gama"] * i]


# --- SEIZ com perda de interesse ---------------------------------------------


def _seiz(t: float, x: np.ndarray, p: dict[str, float]) -> list[float]:
    s, e, i, z, _ = x
    beta = p["R0"] * p["gama"] / (1.0 - p["z0"])
    contato_i = beta * s * i
    contato_z = p["b"] * s * z
    return [
        -contato_i - contato_z,
        (1.0 - p["p"]) * contato_i - p["epsilon"] * e,
        p["p"] * contato_i + p["epsilon"] * e - p["gama"] * i,
        contato_z,
        p["gama"] * i,
    ]


def _inicial_seiz(p: dict[str, float], i0: float) -> list[float]:
    return [1.0 - i0 - p["z0"], 0.0, i0, p["z0"], 0.0]


SIR = Modelo("SIR", "SIR", (R0, GAMA, INICIO), _sir, _inicial_sir, 1, np.inf)
SIR_INT = Modelo(
    "INT",
    "SIR com intervenção",
    (R0, GAMA, INICIO, ETA),
    _sir_intervencao,
    _inicial_sir,
    1,
    0.5,
)
SEIZ = Modelo(
    "SEIZ",
    "SEIZ com perda de interesse",
    (R0, GAMA, INICIO, EPSILON, P, B, Z0),
    _seiz,
    _inicial_seiz,
    2,
    np.inf,
)
MODELOS = (SIR, SIR_INT, SEIZ)


def simular(
    modelo: Modelo,
    parametros: dict[str, float],
    t: np.ndarray,
    i0: float = I0_PADRAO,
) -> np.ndarray:
    """Fração de infectados em cada instante de `t` (zero antes de t0).

    `t` precisa estar em ordem crescente.
    """
    t = np.asarray(t, dtype=float)
    resultado = np.zeros_like(t)
    t0 = parametros["t0"]
    depois = t > t0
    if not depois.any():
        return resultado

    solucao = solve_ivp(
        modelo.derivada,
        (t0, float(t[-1])),
        modelo.estado_inicial(parametros, i0),
        method="LSODA",
        t_eval=t[depois],
        args=(parametros,),
        rtol=1e-8,
        atol=1e-10,
        max_step=modelo.passo_maximo,
    )
    if not solucao.success:
        raise RuntimeError(f"O integrador falhou no modelo {modelo.nome}: {solucao.message}")
    resultado[depois] = np.clip(solucao.y[modelo.indice_infectados], 0.0, None)
    return resultado
