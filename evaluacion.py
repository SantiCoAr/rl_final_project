"""Evaluación de la política greedy de un agente en el almacén.

Adaptado de la sesión 1 a ``WarehouseEnv``: el agente parte de cada posición
de una lista, actúa con su política greedy determinista
(``agente.accion_greedy``, sin exploración) y se anota cómo acaba y en cuántos
pasos.

Un episodio de evaluación acaba con éxito (coger un objeto en el entorno 1,
entregarlo en la zona en los entornos 2 y 3), con fracaso (choque o entrega
fuera de la zona) o al cumplir ``MAX_PASOS_EVALUACION`` pasos sin ninguna de
esas cosas (la política da vueltas).
"""

from __future__ import annotations

import numpy as np

from env import ENTORNOS, WarehouseEnv

# Margen amplio: ningún camino óptimo del entorno 1 pasa de unos 45 pasos.
MAX_PASOS_EVALUACION = 300
# Semilla de las posiciones de validación (la misma que en la sesión 1).
SEMILLA_VALIDACION = 2627

EXITO, CHOQUE, ENTREGA_FALLIDA, SIN_LLEGAR = (
    "exito",
    "choque",
    "entrega_fallida",
    "sin llegar",
)


def _recompensa_nula(*_):
    return 0.0


def entorno_de(env) -> int:
    """Número de entorno (1, 2 o 3) de un ``WarehouseEnv``."""
    config = {"random_objects": env.random_objects, "drop": env.drop}
    for n, c in ENTORNOS.items():
        if c == config:
            return n
    raise ValueError(f"Configuración de entorno desconocida: {config}")


def posiciones_aleatorias(n, seed=SEMILLA_VALIDACION) -> np.ndarray:
    """``n`` posiciones iniciales con la misma distribución que ``env.reset()``.

    Las posiciones libres no dependen de los objetos, así que valen para los
    tres entornos.
    """
    env = WarehouseEnv(**ENTORNOS[1], recompensa=_recompensa_nula)
    env.reset(seed=seed)
    posiciones = [env.reset()[0][:2] for _ in range(n)]
    return np.array(posiciones, dtype=float)


def evalua(
    agente, posiciones, entorno=1, max_pasos=MAX_PASOS_EVALUACION, seed=SEMILLA_VALIDACION
) -> dict:
    """Evalúa la política greedy de ``agente`` desde cada posición.

    Args:
        agente: objeto con ``accion_greedy(obs) -> int``.
        posiciones (array-like): posiciones iniciales ``(x, y)``.
        entorno (int): 1, 2 o 3 (ver ``env.ENTORNOS``).
        max_pasos (int): pasos máximos por episodio.
        seed (int): semilla del entorno; en el entorno 3 fija la posición de
            los objetos de cada episodio.

    Returns:
        dict con:
            * ``exitos`` (int) y ``tasa_exito`` (float).
            * ``tasa_choque`` (float).
            * ``pasos_medios`` (float): pasos medios de los episodios con
              éxito (``nan`` si no hay ninguno).
            * ``pasos`` (np.ndarray[int]): pasos de cada episodio.
            * ``final`` (np.ndarray[str]): ``"exito"``, ``"choque"``,
              ``"entrega_fallida"`` o ``"sin llegar"`` en cada episodio.
    """
    env = WarehouseEnv(
        **ENTORNOS[entorno], recompensa=_recompensa_nula, max_steps=max_pasos
    )
    env.reset(seed=seed)
    posiciones = np.asarray(posiciones, dtype=float)
    pasos = np.zeros(len(posiciones), dtype=int)
    final = np.empty(len(posiciones), dtype=object)
    for k, posicion in enumerate(posiciones):
        obs, _ = env.reset(options={"posicion": posicion})
        evento = None
        while True:
            obs, _, terminated, truncated, info = env.step(agente.accion_greedy(obs))
            evento = info["evento"]
            if terminated or truncated:
                break
        pasos[k] = env.steps
        if evento == "choque":
            final[k] = CHOQUE
        elif evento == "entrega_fallida":
            final[k] = ENTREGA_FALLIDA
        elif terminated:
            final[k] = EXITO
        else:
            final[k] = SIN_LLEGAR
    exito = final == EXITO
    return {
        "exitos": int(exito.sum()),
        "tasa_exito": float(exito.mean()),
        "tasa_choque": float((final == CHOQUE).mean()),
        "pasos_medios": float(pasos[exito].mean()) if exito.any() else float("nan"),
        "pasos": pasos,
        "final": final.astype(str),
    }
