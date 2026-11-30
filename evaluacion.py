"""Evaluación de la política greedy de un agente en el almacén.

Adaptado de la sesión 1 a ``WarehouseEnv``: el agente parte de cada posición
de una lista, actúa con su política greedy determinista
(``agente.accion_greedy``, sin exploración) y se anota cómo acaba y en cuántos
pasos. Vale para cualquier agente con ``accion_greedy(obs)``: el lineal de
tile coding (entorno 1) y la DQN (``agente_dqn.AgenteDQN``, entornos 2 y 3).

Un episodio de evaluación acaba con éxito (coger un objeto en el entorno 1,
entregarlo en la zona en los entornos 2 y 3), con fracaso (choque o entrega
fuera de la zona) o al cumplir ``MAX_PASOS_EVALUACION`` pasos sin ninguna de
esas cosas (la política da vueltas).

Dos conjuntos de posiciones iniciales:

* validación (``SEMILLA_VALIDACION``, 100 posiciones): para seguir el
  entrenamiento y elegir el mejor modelo;
* test (``SEMILLA_TEST``, 1000 posiciones): solo para el resultado final, así
  la cifra que se presenta no está sesgada por haber elegido el modelo con ella.

``pasos_optimos`` calcula, con una búsqueda en anchura, los pasos mínimos
desde una posición: la referencia para saber cuántos pasos "sobran".
"""

from __future__ import annotations

from collections import deque

import numpy as np

from env import (
    AGENT_STEP,
    ENTORNOS,
    FIXED_OBJECTS,
    MOVES,
    WarehouseEnv,
    can_pick,
    in_delivery,
    is_collision,
)

# Margen amplio: ningún camino óptimo pasa de unos 45 pasos en el entorno 1 ni
# de unos 70 en el 2.
MAX_PASOS_EVALUACION = 300
# Semilla de las posiciones de validación (la misma que en la sesión 1).
SEMILLA_VALIDACION = 2627
NUM_VALIDACION = 100
# Posiciones de test: otra semilla, solo para el resultado final.
SEMILLA_TEST = 2026
NUM_TEST = 1000

EXITO, CHOQUE, ENTREGA_FALLIDA, SIN_LLEGAR = (
    "exito",
    "choque",
    "entrega_fallida",
    "sin llegar",
)
FINALES = (EXITO, CHOQUE, ENTREGA_FALLIDA, SIN_LLEGAR)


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


def clasifica_final(evento, terminated) -> str:
    """Cómo acaba un episodio a partir del evento de su último paso."""
    if evento == "choque":
        return CHOQUE
    if evento == "entrega_fallida":
        return ENTREGA_FALLIDA
    if terminated:
        return EXITO
    return SIN_LLEGAR


def evalua(
    agente,
    posiciones,
    entorno=1,
    max_pasos=MAX_PASOS_EVALUACION,
    seed=SEMILLA_VALIDACION,
    recompensa=None,
) -> dict:
    """Evalúa la política greedy de ``agente`` desde cada posición.

    Args:
        agente: objeto con ``accion_greedy(obs) -> int``.
        posiciones (array-like): posiciones iniciales ``(x, y)``.
        entorno (int): 1, 2 o 3 (ver ``env.ENTORNOS``).
        max_pasos (int): pasos máximos por episodio.
        seed (int): semilla del entorno; en el entorno 3 fija la posición de
            los objetos de cada episodio.
        recompensa (callable | None): si se da, se acumula el retorno (sin
            descontar) de cada episodio con esa función.

    Returns:
        dict con:
            * ``exitos`` (int) y ``tasa_exito`` (float).
            * ``tasa_choque``, ``tasa_entrega_fallida``, ``tasa_sin_llegar``.
            * ``pasos_medios`` (float): pasos medios de los episodios con
              éxito (``nan`` si no hay ninguno).
            * ``pasos`` (np.ndarray[int]): pasos de cada episodio.
            * ``final`` (np.ndarray[str]): ``"exito"``, ``"choque"``,
              ``"entrega_fallida"`` o ``"sin llegar"`` en cada episodio.
            * ``objetos`` (np.ndarray): posición inicial de los 3 objetos en
              cada episodio, forma ``(n, 3, 2)`` (cambia en el entorno 3).
            * ``cogio`` (np.ndarray[bool]): si el agente llegó a coger un
              objeto en cada episodio (separa los fallos al ir a por el objeto
              de los fallos al llevarlo).
            * ``retornos`` y ``retorno_medio`` si se pasa ``recompensa``.
    """
    env = WarehouseEnv(
        **ENTORNOS[entorno],
        recompensa=recompensa or _recompensa_nula,
        max_steps=max_pasos,
    )
    env.reset(seed=seed)
    posiciones = np.asarray(posiciones, dtype=float)
    n = len(posiciones)
    pasos = np.zeros(n, dtype=int)
    final = np.empty(n, dtype=object)
    objetos = np.zeros((n, 3, 2))
    retornos = np.zeros(n)
    cogio = np.zeros(n, dtype=bool)
    for k, posicion in enumerate(posiciones):
        obs, _ = env.reset(options={"posicion": posicion})
        objetos[k] = np.asarray(obs[2:8]).reshape(3, 2)
        while True:
            obs, r, terminated, truncated, info = env.step(agente.accion_greedy(obs))
            retornos[k] += r
            cogio[k] |= bool(obs[8])
            if terminated or truncated:
                break
        pasos[k] = env.steps
        final[k] = clasifica_final(info["evento"], terminated)
    final = final.astype(str)
    exito = final == EXITO
    resultado = {
        "exitos": int(exito.sum()),
        "tasa_exito": float(exito.mean()),
        "tasa_choque": float((final == CHOQUE).mean()),
        "tasa_entrega_fallida": float((final == ENTREGA_FALLIDA).mean()),
        "tasa_sin_llegar": float((final == SIN_LLEGAR).mean()),
        "pasos_medios": float(pasos[exito].mean()) if exito.any() else float("nan"),
        "pasos": pasos,
        "final": final,
        "objetos": objetos,
        "cogio": cogio,
    }
    if recompensa is not None:
        resultado["retornos"] = retornos
        resultado["retorno_medio"] = float(retornos.mean())
    return resultado


def pasos_optimos(posicion, objetos=FIXED_OBJECTS, entregar=True, limite=400, camino=False):
    """Pasos mínimos para completar la tarea desde ``posicion`` (búsqueda en anchura).

    Recorre la rejilla de 0,25 m que alcanza el agente desde esa salida, sin
    pisar paredes ni estanterías. Cuenta los movimientos más la acción coger y,
    si ``entregar``, la acción soltar dentro de la zona (entornos 2 y 3).
    Devuelve ``nan`` si no hay camino en ``limite`` pasos.

    Con ``camino=True`` devuelve ``(pasos, lista de (x, y, lleva_objeto))``.
    """
    x0, y0 = (float(v) for v in posicion)
    objetos = [tuple(map(float, o)) for o in objetos]
    libre = {}

    def es_libre(i, j):
        if (i, j) not in libre:
            libre[(i, j)] = not is_collision(x0 + i * AGENT_STEP, y0 + j * AGENT_STEP)
        return libre[(i, j)]

    # Estado: (i, j, lleva_objeto); el coste de cada acción es 1 paso.
    padre = {(0, 0, False): None}

    def resultado(estado, d):
        if not camino:
            return d
        puntos = []
        while estado is not None:
            i, j, lleva = estado
            puntos.append((x0 + i * AGENT_STEP, y0 + j * AGENT_STEP, lleva))
            estado = padre[estado]
        return d, puntos[::-1]

    cola = deque([(0, 0, False, 0)])
    while cola:
        i, j, lleva, d = cola.popleft()
        x, y = x0 + i * AGENT_STEP, y0 + j * AGENT_STEP
        if not lleva and any(can_pick((x, y), o) for o in objetos):
            if not entregar:
                return resultado((i, j, False), d + 1)
            if (i, j, True) not in padre:
                padre[(i, j, True)] = (i, j, False)
                cola.append((i, j, True, d + 1))
        if lleva and in_delivery(x, y):
            return resultado((i, j, True), d + 1)
        if d >= limite:
            continue
        for dx, dy in MOVES.values():
            ni, nj = i + int(round(dx / AGENT_STEP)), j + int(round(dy / AGENT_STEP))
            if (ni, nj, lleva) not in padre and es_libre(ni, nj):
                padre[(ni, nj, lleva)] = (i, j, lleva)
                cola.append((ni, nj, lleva, d + 1))
    return (float("nan"), []) if camino else float("nan")
