"""Estilo común de las figuras (entornos 2 y 3).

Paleta de referencia en modo claro: dos colores de serie (azul y naranja) que
se distinguen también con daltonismo, una rampa azul para los mapas de valor y
colores de estado (éxito, choque...) que siempre van con su etiqueta y un
marcador distinto, nunca solo por color.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from env import AGENT_RADIUS, DELIVERY_AREA, HEIGHT, PICKUP_DISTANCE, SHELVES, WIDTH  # noqa: E402

SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
TINTA_SUAVE = "#898781"
REJILLA = "#e1e0d9"
EJE = "#c3c2b7"

AZUL = "#2a78d6"
NARANJA = "#eb6834"
AGUAMARINA = "#1baf7a"
VIOLETA = "#6250d6"  # objetos
AZULES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
RAMPA_AZUL = LinearSegmentedColormap.from_list("azules", AZULES)

ESTANTERIA = "#c95c5c"
ESTANTERIA_BORDE = "#7a1f1f"
ZONA = "#bfe8c4"
ZONA_BORDE = "#2e8b3d"
PROHIBIDO = "#e1e0d9"

# Cómo acaba un episodio: color de estado + marcador + etiqueta
FINAL = {
    "exito": ("#0ca30c", "o", "Entrega correcta"),
    "choque": ("#d03b3b", "X", "Choca"),
    "entrega_fallida": ("#ec835a", "v", "Suelta fuera de la zona"),
    "sin llegar": ("#fab219", "s", "No termina (da vueltas)"),
}

plt.rcParams.update(
    {
        "figure.facecolor": SUPERFICIE,
        "axes.facecolor": SUPERFICIE,
        "savefig.facecolor": SUPERFICIE,
        "text.color": TINTA,
        "axes.labelcolor": TINTA_2,
        "axes.edgecolor": EJE,
        "axes.titlecolor": TINTA,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TINTA_SUAVE,
        "ytick.color": TINTA_SUAVE,
        "grid.color": REJILLA,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "font.size": 10,
        "lines.linewidth": 2,
    }
)


def guarda(fig, carpeta, nombre):
    ruta = Path(carpeta) / nombre
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {ruta.relative_to(RAIZ)}")


def dibuja_almacen(ax, objetos=None, radios=True, prohibido=False, numeros=True, ejes=True, zona_rellena=True):
    """Recinto, estanterías, zona de entrega y objetos (con su radio de recogida).

    Con ``zona_rellena=False`` la zona se dibuja solo con su borde, para no
    tapar un mapa de valores dibujado debajo.
    """
    import numpy as np

    from env import is_collision

    if prohibido:
        paso = 0.025
        xs = np.arange(paso / 2, WIDTH, paso)
        ys = np.arange(paso / 2, HEIGHT, paso)
        mascara = np.array([[is_collision(x, y) for x in xs] for y in ys], dtype=float)
        ax.imshow(
            np.ma.masked_where(mascara == 0, mascara),
            origin="lower",
            extent=(0, WIDTH, 0, HEIGHT),
            cmap=ListedColormap([PROHIBIDO]),
            zorder=0,
        )
    zx, zy, zw, zh = DELIVERY_AREA
    if zona_rellena:
        ax.add_patch(Rectangle((zx, zy), zw, zh, fc=ZONA, ec=ZONA_BORDE, lw=1.2, zorder=1))
    else:
        ax.add_patch(Rectangle((zx, zy), zw, zh, fc="none", ec=ZONA_BORDE, lw=2.2, ls="-", zorder=3))
    for sx, sy, sw, sh in SHELVES:
        ax.add_patch(Rectangle((sx, sy), sw, sh, fc=ESTANTERIA, ec=ESTANTERIA_BORDE, lw=1, zorder=2))
    if objetos is not None:
        for i, (ox, oy) in enumerate(objetos, start=1):
            if radios:
                ax.add_patch(
                    Circle(
                        (ox, oy),
                        PICKUP_DISTANCE + AGENT_RADIUS,
                        fc=VIOLETA,
                        alpha=0.10,
                        ec=VIOLETA,
                        ls="--",
                        lw=1,
                        zorder=2,
                    )
                )
            ax.add_patch(Circle((ox, oy), 0.15, fc=VIOLETA, ec="white", lw=1.5, zorder=6))
            if numeros:
                ax.annotate(f"{i}", (ox + 0.22, oy + 0.18), color=TINTA_2, fontsize=9, zorder=6)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_aspect("equal")
    if ejes:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def agente(ax, posicion, lleva=False, zorder=8, tam=AGENT_RADIUS):
    color = NARANJA if lleva else "#f2a33a"
    ax.add_patch(Circle(posicion, tam, fc=color, ec="white", lw=1.5, zorder=zorder))


def leyenda_almacen(objetos=True, prohibido=False, zona_texto="Zona de entrega"):
    h = []
    if objetos:
        h.append(Line2D([], [], marker="o", ls="", color=VIOLETA, markersize=8, label="Objeto"))
        h.append(
            Rectangle(
                (0, 0), 1, 1, fc=VIOLETA, alpha=0.15, ec=VIOLETA, ls="--",
                label="Alcance para coger (0,8 m)",
            )
        )
    h.append(Rectangle((0, 0), 1, 1, fc=ZONA, ec=ZONA_BORDE, label=zona_texto))
    h.append(Rectangle((0, 0), 1, 1, fc=ESTANTERIA, ec=ESTANTERIA_BORDE, label="Estantería"))
    if prohibido:
        h.append(Rectangle((0, 0), 1, 1, fc=PROHIBIDO, label="Centro del agente aquí = choque"))
    return h
