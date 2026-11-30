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

Las recompensas de cada entorno están en ``RECOMPENSAS``. Las variantes del
entorno 2 que se compararon al diseñarla están en ``VARIANTES_2``.
"""

from __future__ import annotations

import math

from env import AGENT_RADIUS, AGENT_STEP, DELIVERY_AREA, PICKUP_DISTANCE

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


# ----------------------------------------------------------------- entorno 2
#
# Diseño (detalle y experimentos en CUADERNO.md):
#
#   r'(s, a, s') = r(s, a, s')  +  [Φ(s') - Φ(s)]      (salvo si el paso es un fracaso)
#                  └─ resultado ─┘  └─── progreso ───┘
#
# * r: -1 por paso, -100 al chocar o soltar fuera de la zona, +100 al entregar.
# * Φ(s) = -(pasos que faltan, estimados): el término de progreso da +1 por
#   cada paso que acerca al objetivo y -1 por cada paso que aleja.
# * En los pasos que acaban en fracaso no hay término de progreso: fallar
#   vale -100 esté donde esté.

# Factor de descuento del agente (lo usa también la variante "potencial").
GAMMA = 0.99
# Soltar fuera de la zona termina el episodio con fracaso: es tan malo como
# chocar, y debe costar más que cualquier camino con éxito (≈ 60 pasos).
COSTE_ENTREGA_FALLIDA = -100.0
# Entregar es el único final bueno: +100, simétrico al fracaso. Vale más que
# el camino más largo, así que siempre compensa terminar. (Con entregar = 0,
# como "llegar" en la sesión 1, la DQN aprendió a dar vueltas: sin la
# inicialización optimista de q0 = 0 del tile coding, terminar no atrae.)
PREMIO_ENTREGA = 100.0
ALCANCE_COGER = PICKUP_DISTANCE + AGENT_RADIUS  # 0,8 m desde el centro del agente
FRACASOS = ("choque", "entrega_fallida")


def _l1_a_zona(x, y):
    """Distancia Manhattan (m) del punto ``(x, y)`` a la zona de entrega."""
    zx, zy, zw, zh = DELIVERY_AREA
    return max(0.0, zx - x, x - (zx + zw)) + max(0.0, zy - y, y - (zy + zh))


def _l1_hasta_alcance(ax, ay, ox, oy, radio=ALCANCE_COGER):
    """Distancia Manhattan (m) del agente al círculo de recogida de un objeto.

    Devuelve también el punto del círculo al que se llega antes, que es donde
    el agente cogería el objeto. El agente se mueve en horizontal y vertical,
    así que en un recinto sin obstáculos los pasos mínimos son la distancia
    Manhattan / 0,25 m, no la euclídea.
    """
    a, b = ax - ox, ay - oy
    sa, sb = math.copysign(1.0, a), math.copysign(1.0, b)
    a, b = abs(a), abs(b)
    if a * a + b * b <= radio * radio:
        return 0.0, (ax, ay)
    c = radio / math.sqrt(2.0)
    if a >= c and b >= c:
        u, v = c, c
    elif a < c:
        u, v = a, math.sqrt(radio * radio - a * a)
    else:
        u, v = math.sqrt(radio * radio - b * b), b
    return (a - u) + (b - v), (ox + sa * u, oy + sb * v)


def pasos_restantes(obs, entregar=True):
    """Estimación de los pasos que faltan para terminar la tarea desde ``obs``.

    * Si lleva un objeto: andar hasta la zona + 1 (soltar).
    * Si no: el mejor objeto de los tres, contando andar hasta tenerlo al
      alcance + 1 (coger) + llevarlo a la zona + 1 (soltar).

    Cuenta en la rejilla de movimientos (Manhattan) e ignora las estanterías,
    así que es una estimación optimista: en las 100 salidas de validación se
    queda de media 1,3 pasos por debajo del óptimo real (búsqueda en anchura).
    Solo usa ``obs``, así que vale igual cuando los objetos cambian de sitio
    (entorno 3). Con ``entregar=False`` es la tarea del entorno 1 (solo coger).
    """
    x, y = float(obs[0]), float(obs[1])
    if obs[8] >= 0.5:
        return _l1_a_zona(x, y) / AGENT_STEP + 1.0
    mejor = math.inf
    for i in range(3):
        ox, oy = float(obs[2 + 2 * i]), float(obs[3 + 2 * i])
        d, (px, py) = _l1_hasta_alcance(x, y, ox, oy)
        pasos = d / AGENT_STEP + 1.0
        if entregar:
            pasos += _l1_a_zona(px, py) / AGENT_STEP + 1.0
        mejor = min(mejor, pasos)
    return mejor


def potencial(obs):
    """Potencial Φ(s) = -(pasos que faltan): una estimación de V*(s) en pasos."""
    return -pasos_restantes(obs, entregar=True)


def recompensa_2_dispersa(obs, accion, nueva_obs, evento):
    """Solo el resultado (sin ayudas por el camino).

    -1 por paso, -100 al chocar o al soltar fuera de la zona y +100 al
    entregar. Coger es un paso más (-1): no es el objetivo, solo un medio, y
    premiarlo por sí mismo crea atajos (ver ``recompensa_2_premio_coger``).
    """
    if evento == "choque":
        return COSTE_CHOQUE
    if evento == "entrega_fallida":
        return COSTE_ENTREGA_FALLIDA
    if evento == "entrega":
        return PREMIO_ENTREGA
    return COSTE_PASO


def recompensa_2(obs, accion, nueva_obs, evento):
    """Entorno 2 (la que se usa): resultado + progreso hacia el objetivo.

    r' = r + Φ(s') - Φ(s), con r = ``recompensa_2_dispersa``, Φ = ``potencial``
    (-pasos que faltan) y Φ = 0 tras entregar. En los pasos que acaban en
    fracaso (choque, soltar fuera) solo cuenta r = -100.

    * Avanzar hacia el objetivo: -1 + 1 = 0. Paso lateral o acción sin efecto:
      -1. Alejarse: -2. Entregar: +100 + 1. Fallar: -100.
    * Es shaping basado en potencial (Ng, Harada y Russell, 1999) con γ = 1 en
      el término de progreso. Con el γ del agente (variante "potencial") el
      shaping equivale a inicializar q̂ con Φ (Wiewiora, 2003) y su efecto se
      pierde cuando la red aprende valores "de bucle"; con γ = 1 la diferencia
      entre acercarse y alejarse se mantiene siempre. El precio es un término
      -(1-γ)·(pasos que faltan) por paso, que empuja a terminar antes: va en
      la misma dirección que la tarea.
    * Sin progreso en los fracasos: si no, fallar lejos del objetivo "devolvería"
      el potencial pendiente (p. ej. -100 + 25) y, mientras la red aún cree que
      llevar el objeto es malo, soltarlo fuera parece una salida.
    """
    r = recompensa_2_dispersa(obs, accion, nueva_obs, evento)
    if evento in FRACASOS:
        return r
    phi_siguiente = 0.0 if evento == "entrega" else potencial(nueva_obs)
    return r + phi_siguiente - potencial(obs)


def recompensa_2_potencial(obs, accion, nueva_obs, evento):
    """Alternativa: shaping por potencial clásico, r + γ·Φ(s') - Φ(s).

    Con Φ = 0 en todos los estados terminales, conserva exactamente la
    política óptima (Ng et al., 1999). Se compara con la final en
    ``07_experimentos.png``.
    """
    r = recompensa_2_dispersa(obs, accion, nueva_obs, evento)
    phi_siguiente = 0.0 if evento in (*FRACASOS, "entrega") else potencial(nueva_obs)
    return r + GAMMA * phi_siguiente - potencial(obs)


def recompensa_2_premio_coger(obs, accion, nueva_obs, evento):
    """Alternativa intuitiva: resultado + premio de +50 al coger.

    "Premiar el subobjetivo". No es de potencial, así que SÍ cambia lo que es
    óptimo aprender: coger (+50) y soltar enseguida fuera (-100) da -50, mejor
    que vagar o chocar (-100), una trampa que no lleva a entregar. Además el
    premio está en el paso de coger, no en el camino: no dice hacia dónde ir.
    """
    if evento == "recogida":
        return 50.0
    return recompensa_2_dispersa(obs, accion, nueva_obs, evento)


# Variantes que se comparan en los experimentos (la final es "progreso")
VARIANTES_2 = {
    "progreso": recompensa_2,
    "dispersa": recompensa_2_dispersa,
    "potencial": recompensa_2_potencial,
    "premio_coger": recompensa_2_premio_coger,
}

# Entorno 3: la misma que el 2. La tarea es la misma (coger y entregar) y el
# potencial se calcula con la posición de los objetos que da la observación,
# así que sigue siendo correcto cuando los objetos cambian de sitio.
RECOMPENSAS = {1: recompensa_1, 2: recompensa_2, 3: recompensa_2}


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
