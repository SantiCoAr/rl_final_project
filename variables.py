"""Ingeniería de variables: de la observación del entorno a la entrada de la red.

El entorno devuelve 11 números (posiciones absolutas y tres indicadores). Con
ellos la red tendría que descubrir por su cuenta qué importa: dónde está el
objeto *respecto a ella*, si el siguiente paso la estrella contra una
estantería, si ya puede coger o soltar... Aquí se lo damos calculado. Todo
sale de ``obs`` y de la geometría pública de ``env.py`` (estanterías, zona de
entrega, alcance de recogida): no se usa la imagen del entorno ni nada que el
agente no pueda saber.

Las 17 variables (``NOMBRES_VARIABLES``), todas en [-1, 1]:

======================  =====================================================
Variable                Para qué la necesita el agente
======================  =====================================================
x, y                    Dónde está en el mapa (paredes y estanterías son fijas
                        en los tres entornos). Normalizadas por 10 m.
lleva_objeto            En qué parte de la tarea está. Es una entrada más de
                        la misma red, no un interruptor entre dos agentes.
dx_objK, dy_objK        Vector del agente a cada objeto K = 1, 2, 3 (orden de
                        las estanterías), / 10 m. Relativo: "el objeto está
                        arriba a la izquierda" vale igual esté donde esté, y
                        por eso sirve en el entorno 3, donde los objetos se
                        mueven. El objeto que lleva el agente da (0, 0).
dx_zona, dy_zona        Vector al punto más cercano de la zona de entrega,
                        / 10 m. (0, 0) dentro de la zona.
puede_coger             1 si "coger" tendría éxito ahora: no lleva nada y hay
                        un objeto a <= 0,8 m de su centro (regla del enunciado).
en_zona                 1 si "soltar" ahora sería una entrega correcta.
libre_arriba, ...       "Sensores de proximidad": distancia libre hasta una
                        pared o estantería en cada dirección, hasta 1 m (4
                        pasos), / 1 m. Un valor <= 0,25 significa que moverse
                        en esa dirección es chocar.
======================  =====================================================

No se incluyen ``obs[9]`` (collision) ni ``obs[10]`` (delivery): cuando valen 1
el episodio ya ha terminado, así que en los estados en los que el agente decide
siempre valen 0 y no aportan nada.

``REPRESENTACIONES`` tiene también la observación cruda normalizada (sin
ingeniería), para el experimento que compara ambas.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env import AGENT_RADIUS, DELIVERY_AREA, HEIGHT, PICKUP_DISTANCE, SHELVES, WIDTH

ESCALA = 10.0  # metros: lado del recinto
ALCANCE_SENSOR = 1.0  # metros que "ven" los sensores de proximidad
ALCANCE_COGER = PICKUP_DISTANCE + AGENT_RADIUS  # 0,8 m desde el centro

NOMBRES_VARIABLES = (
    "x",
    "y",
    "lleva_objeto",
    "dx_obj1",
    "dy_obj1",
    "dx_obj2",
    "dy_obj2",
    "dx_obj3",
    "dy_obj3",
    "dx_zona",
    "dy_zona",
    "puede_coger",
    "en_zona",
    "libre_arriba",
    "libre_abajo",
    "libre_izquierda",
    "libre_derecha",
)

NOMBRES_CRUDA = (
    "x",
    "y",
    "obj1_x",
    "obj1_y",
    "obj2_x",
    "obj2_y",
    "obj3_x",
    "obj3_y",
    "lleva_objeto",
)

# Direcciones de los sensores, en el mismo orden que las acciones 0-3
DIRECCIONES = ((0, 1), (0, -1), (-1, 0), (1, 0))


def vector_a_zona(x, y):
    """Vector ``(dx, dy)`` en metros desde ``(x, y)`` al punto más cercano de la zona."""
    zx, zy, zw, zh = DELIVERY_AREA
    return float(np.clip(x, zx, zx + zw) - x), float(np.clip(y, zy, zy + zh) - y)


def en_zona_entrega(x, y) -> bool:
    zx, zy, zw, zh = DELIVERY_AREA
    return zx <= x <= zx + zw and zy <= y <= zy + zh


def distancia_libre(x, y, ux, uy, alcance=ALCANCE_SENSOR) -> float:
    """Metros que puede avanzar el centro del agente en la dirección ``(ux, uy)``
    antes de tocar una pared o una estantería (como mucho ``alcance``).

    Es el cálculo exacto de ``env.is_collision`` a lo largo de un eje: las
    paredes y las estanterías, agrandadas con el radio del agente, son
    rectángulos alineados con los ejes.
    """
    r = AGENT_RADIUS
    if ux > 0:
        d = (WIDTH - r) - x
    elif ux < 0:
        d = x - r
    elif uy > 0:
        d = (HEIGHT - r) - y
    else:
        d = y - r
    for sx, sy, sw, sh in SHELVES:
        x0, x1, y0, y1 = sx - r, sx + sw + r, sy - r, sy + sh + r
        if ux != 0 and y0 <= y <= y1:
            if ux > 0 and x <= x0:
                d = min(d, x0 - x)
            elif ux < 0 and x >= x1:
                d = min(d, x - x1)
        elif uy != 0 and x0 <= x <= x1:
            if uy > 0 and y <= y0:
                d = min(d, y0 - y)
            elif uy < 0 and y >= y1:
                d = min(d, y - y1)
    return float(np.clip(d, 0.0, alcance))


def caracteristicas(obs) -> np.ndarray:
    """Las 17 variables de ``NOMBRES_VARIABLES`` a partir de la observación cruda."""
    x, y = float(obs[0]), float(obs[1])
    lleva = float(obs[8])
    objetos = np.asarray(obs[2:8], dtype=float).reshape(3, 2)

    relativos = (objetos - (x, y)) / ESCALA
    dzx, dzy = vector_a_zona(x, y)
    distancias = np.hypot(objetos[:, 0] - x, objetos[:, 1] - y)
    puede_coger = float(lleva == 0 and (distancias <= ALCANCE_COGER).any())
    sensores = [distancia_libre(x, y, ux, uy) / ALCANCE_SENSOR for ux, uy in DIRECCIONES]

    return np.array(
        [
            x / ESCALA,
            y / ESCALA,
            lleva,
            *relativos.ravel(),
            dzx / ESCALA,
            dzy / ESCALA,
            puede_coger,
            float(en_zona_entrega(x, y)),
            *sensores,
        ],
        dtype=np.float32,
    )


def observacion_cruda(obs) -> np.ndarray:
    """Sin ingeniería: posiciones absolutas / 10 m y ``lleva_objeto``."""
    return np.array([*np.asarray(obs[0:8], dtype=float) / ESCALA, obs[8]], dtype=np.float32)


REPRESENTACIONES = {
    "ingenieria": (caracteristicas, NOMBRES_VARIABLES),
    "cruda": (observacion_cruda, NOMBRES_CRUDA),
}


class VariablesAlmacen(gym.ObservationWrapper):
    """Envuelve ``WarehouseEnv`` para que la observación sea el vector de variables.

    Es lo que ve la red durante el entrenamiento. El entorno de debajo no cambia
    (mismo ``step``, misma recompensa, mismos ``info``).
    """

    def __init__(self, env, representacion="ingenieria"):
        super().__init__(env)
        self.representacion = representacion
        self.transforma, nombres = REPRESENTACIONES[representacion]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(len(nombres),), dtype=np.float32
        )

    def observation(self, obs):
        return self.transforma(obs)
