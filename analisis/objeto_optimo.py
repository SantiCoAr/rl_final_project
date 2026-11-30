"""¿A qué objeto le conviene ir al agente? (análisis previo, sin RL)

Con recompensa -1 por paso, el agente óptimo va al objeto que minimiza los
pasos TOTALES del episodio. Este script lo calcula por búsqueda de caminos
mínimos sobre la rejilla de 0,25 m que puede recorrer el agente, y lo compara
con la regla intuitiva "ve al objeto más cercano".

* Entorno 1 (el episodio acaba al coger): coste_i(s) = d(s, P_i) + 1
* Entornos 2 y 3 (acaba al soltar en la zona):
      coste_i(s) = min_{p en P_i} [ d(s, p) + 1 + d(p, zona) + 1 ]

donde P_i son las posiciones desde las que se puede coger el objeto i y d es
el número mínimo de pasos sin chocar (Dijkstra sobre la rejilla).

Uso (desde la carpeta del proyecto):

    python analisis/objeto_optimo.py
"""

from __future__ import annotations

import heapq
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import (  # noqa: E402
    AGENT_STEP,
    FIXED_OBJECTS,
    HEIGHT,
    SHELVES,
    WIDTH,
    can_pick,
    draw_environment,
    in_delivery,
    is_collision,
)

MOVES = ((0, 1), (0, -1), (-1, 0), (1, 0))


def rejilla(offset):
    """Centros de la rejilla de 0,25 m desplazada ``offset`` y máscara de libres."""
    xs = np.arange(offset[0], WIDTH, AGENT_STEP)
    ys = np.arange(offset[1], HEIGHT, AGENT_STEP)
    libre = np.array([[not is_collision(x, y) for y in ys] for x in xs])
    return xs, ys, libre


def dijkstra(libre, fuentes):
    """Pasos mínimos desde cada celda hasta alguna fuente (con coste inicial).

    ``fuentes`` es un dict {(i, j): coste_inicial}. Los movimientos son
    reversibles, así que la distancia "desde" y "hasta" coincide.
    """
    nx, ny = libre.shape
    dist = np.full((nx, ny), np.inf)
    cola = []
    for (i, j), c in fuentes.items():
        if c < dist[i, j]:
            dist[i, j] = c
            heapq.heappush(cola, (c, i, j))
    while cola:
        c, i, j = heapq.heappop(cola)
        if c > dist[i, j]:
            continue
        for di, dj in MOVES:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and libre[a, b] and c + 1 < dist[a, b]:
                dist[a, b] = c + 1
                heapq.heappush(cola, (c + 1, a, b))
    return dist


def costes(xs, ys, libre, objetos):
    """Coste óptimo por objeto en el entorno 1 y en los entornos 2/3."""
    celdas = [(i, j) for i in range(len(xs)) for j in range(len(ys)) if libre[i, j]]
    zona = {(i, j): 0 for i, j in celdas if in_delivery(xs[i], ys[j])}
    d_zona = dijkstra(libre, zona)
    c1, c2 = [], []
    for obj in objetos:
        recogida = [(i, j) for i, j in celdas if can_pick((xs[i], ys[j]), obj)]
        # coger (+1); en 2/3, además llevarlo a la zona y soltar (+1)
        c1.append(dijkstra(libre, {p: 1 for p in recogida}))
        c2.append(dijkstra(libre, {p: d_zona[p] + 2 for p in recogida}))
    return np.array(c1), np.array(c2)


def mas_cercano(xs, ys, objetos):
    """Índice del objeto más cercano en línea recta a cada celda."""
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    d = np.stack([np.hypot(X - ox, Y - oy) for ox, oy in objetos])
    return d.argmin(axis=0)


def compara(coste, elegido, libre):
    """Fracción de salidas donde ``elegido`` no es óptimo y pasos que se pierden."""
    optimo = coste.min(axis=0)[libre]  # fuera de las celdas libres todo es inf
    del_elegido = np.take_along_axis(coste, elegido[None], axis=0)[0][libre]
    extra = del_elegido - optimo
    return float((extra > 0).mean()), float(extra[extra > 0].mean() if (extra > 0).any() else 0)


def objetos_aleatorios(rng):
    """Misma distribución que ``WarehouseEnv._sample_on_shelf``."""
    return [
        (sx + (0.25 if rng.uniform() < 0.5 else 0.75) * sw, rng.uniform(sy + 0.5, sy + sh - 0.5))
        for sx, sy, sw, sh in SHELVES
    ]


def figura(ruta):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    xs, ys, libre = rejilla((0.125, 0.125))
    c1, c2 = costes(xs, ys, libre, FIXED_OBJECTS)
    cerca = mas_cercano(xs, ys, FIXED_OBJECTS)
    cmap = ListedColormap(["#4C72B0", "#DD8452", "#55A868"])
    paneles = [
        ("Objeto más cercano (línea recta)", cerca),
        ("Óptimo en el entorno 1 (solo coger)", c1.argmin(axis=0)),
        ("Óptimo en el entorno 2 (coger y entregar)", c2.argmin(axis=0)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    for ax, (titulo, eleccion) in zip(axes, paneles):
        img = np.where(libre, eleccion, np.nan).T
        ax.imshow(img, origin="lower", extent=(0, WIDTH, 0, HEIGHT), cmap=cmap,
                  vmin=-0.5, vmax=2.5, alpha=0.55, interpolation="nearest")
        draw_environment(ax)
        for k, (ox, oy) in enumerate(FIXED_OBJECTS):
            ax.plot(ox, oy, "o", ms=11, mfc=cmap(k), mec="k")
            ax.annotate(str(k + 1), (ox, oy), xytext=(6, 6), textcoords="offset points",
                        fontsize=12, weight="bold")
        ax.set_title(titulo)
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    fig.suptitle("Color = objeto al que conviene ir desde cada posición de salida")
    fig.tight_layout()
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    print(f"Figura guardada en {ruta}")


def main():
    # Entornos 1 y 2: objetos fijos. Se promedia sobre 16 desplazamientos de
    # la rejilla porque la posición inicial es continua.
    stats = {k: [] for k in ("e1_cerca", "e2_cerca", "e2_e1", "max1", "max2")}
    for ox in np.arange(0, 0.25, 0.0625):
        for oy in np.arange(0, 0.25, 0.0625):
            xs, ys, libre = rejilla((ox, oy))
            c1, c2 = costes(xs, ys, libre, FIXED_OBJECTS)
            cerca = mas_cercano(xs, ys, FIXED_OBJECTS)
            stats["e1_cerca"].append(compara(c1, cerca, libre))
            stats["e2_cerca"].append(compara(c2, cerca, libre))
            stats["e2_e1"].append(compara(c2, c1.argmin(axis=0), libre))
            stats["max1"].append(c1.min(axis=0)[libre].max())
            stats["max2"].append(c2.min(axis=0)[libre].max())

    def linea(nombre, clave):
        frac, extra = np.mean(stats[clave], axis=0)
        print(f"  {nombre:<52} {100 * frac:5.1f} % de las salidas, "
              f"{extra:4.1f} pasos de más en ellas")

    print("Objetos fijos (entornos 1 y 2)")
    linea("E1: ir al más cercano en línea recta no es óptimo en", "e1_cerca")
    linea("E2: ir al más cercano en línea recta no es óptimo en", "e2_cerca")
    linea("E2: ir al más cercano andando (óptimo de E1) no es óptimo en", "e2_e1")
    print(f"  Episodio óptimo más largo: E1 = {max(stats['max1']):.0f} pasos, "
          f"E2 = {max(stats['max2']):.0f} pasos")
    xs, ys, libre = rejilla((0.125, 0.125))
    _, c2 = costes(xs, ys, libre, FIXED_OBJECTS)
    reparto = np.bincount(c2.argmin(axis=0)[libre], minlength=3) / libre.sum()
    print("  E2: objeto óptimo según la salida: "
          + ", ".join(f"objeto {k + 1} {100 * p:.0f} %" for k, p in enumerate(reparto)))

    # Entorno 3: objetos aleatorios.
    rng = np.random.default_rng(0)
    fr, ex, mx = [], [], []
    for _ in range(100):
        objetos = objetos_aleatorios(rng)
        _, c2 = costes(xs, ys, libre, objetos)
        f, e = compara(c2, mas_cercano(xs, ys, objetos), libre)
        fr.append(f)
        ex.append(e)
        mx.append(c2.min(axis=0)[libre].max())
    print("Objetos aleatorios (entorno 3, 100 configuraciones)")
    print(f"  E3: ir al más cercano en línea recta no es óptimo en "
          f"{100 * np.mean(fr):5.1f} % de las salidas (entre {100 * min(fr):.0f} % y "
          f"{100 * max(fr):.0f} % según la configuración), {np.mean(ex):4.1f} pasos de más")
    print(f"  Episodio óptimo más largo: {max(mx):.0f} pasos")

    figura(Path(__file__).with_name("objeto_optimo.png"))


if __name__ == "__main__":
    main()
