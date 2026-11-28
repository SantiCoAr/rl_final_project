"""Diseño de la recompensa (Práctica 3 · Sesión 2 · RL IMAT).

El entorno llama a ``recompensa`` en cada paso, después de aplicar la acción, y
devuelve lo que esta función calcule como ``reward`` de ``env.step``. Lo que
decidáis aquí define la tarea que el agente aprende de verdad: comprobad que,
en cada entorno, maximizar el retorno coincide con lo que queréis (coger un
objeto, o entregarlo en la zona, sin chocar y en el menor número de pasos).

Seguramente necesitéis una recompensa distinta en cada entorno. Podéis
programar varias funciones con esta misma firma y pasar la que toque al crear
el entorno: ``WarehouseEnv(**ENTORNOS[2], recompensa=mi_recompensa_2)``.

Si necesitáis la geometría del almacén, importadla de ``env`` (``SHELVES``,
``DELIVERY_AREA``, ``FIXED_OBJECTS``, ``WIDTH``, ``HEIGHT``...).

Las recompensas de cada entorno están en ``RECOMPENSAS``.
"""

from __future__ import annotations

# Cada paso cuesta 1, así que el camino más corto es el de mayor retorno.
# Chocar cuesta más que el camino más largo posible, así que nunca compensa.
COSTE_PASO = -1.0
COSTE_CHOQUE = -100.0


def recompensa_1(obs, accion, nueva_obs, evento):
    """Entorno 1: llegar a un objeto y cogerlo en el menor número de pasos.

    Es la recompensa de la sesión 1 cambiando "llegar a la zona" por "coger":
    -1 por paso (también por intentar coger sin éxito, que gasta un paso),
    -100 al chocar y 0 al coger, que termina el episodio.
    """
    if evento == "choque":
        return COSTE_CHOQUE
    if evento == "recogida":
        return 0.0
    return COSTE_PASO


RECOMPENSAS = {1: recompensa_1}


def recompensa(obs, accion, nueva_obs, evento):
    """Recompensa de una transición.

    Args:
        obs (np.ndarray): observación de 11 componentes antes de la acción.
        accion (int): acción elegida (0-3 moverse, 4 coger, 5 soltar).
        nueva_obs (np.ndarray): observación después de la acción.
        evento (str): lo que ha pasado, uno de ``env.EVENTOS``:
            ``"movimiento"``, ``"choque"``, ``"recogida"``, ``"entrega"``,
            ``"entrega_fallida"`` o ``"sin_efecto"``.

    Returns:
        float: recompensa de la transición.
    """
    # ============================================================
    # START CODE HERE

    # Por defecto, la del entorno 1. Cada entorno usa la suya de RECOMPENSAS.
    return recompensa_1(obs, accion, nueva_obs, evento)

    # END CODE HERE
    # ============================================================
