"""Figuras para entender el entorno 1 y lo que aprende el agente de tile coding.

Entrena SARSA y Q-learning con la configuración de referencia y guarda en esta
carpeta:

    01_entorno.png              el almacén, desde dónde se puede coger y qué ve el agente
    02_tile_coding.png          cómo se convierte (x, y) en las características x(s)
    03_curvas_aprendizaje.png   éxito, pasos y validación durante el entrenamiento
    04_valor_politica_*.png     max_a q̂(s, a) y acción greedy en cada punto
    05_trayectorias.png         recorridos de la política greedy desde varias salidas
    06_validacion.png           cómo acaba cada posición de validación y pasos frente al óptimo

Uso, desde la raíz del repositorio:

    python figuras/entorno1/genera_figuras.py
    python figuras/entorno1/genera_figuras.py --episodios 5000 --alpha 0.025
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from agente import AgenteLineal  # noqa: E402
from env import (  # noqa: E402
    AGENT_RADIUS,
    AGENT_STEP,
    ENTORNOS,
    FIXED_OBJECTS,
    HEIGHT,
    MOVES,
    PICK,
    PICKUP_DISTANCE,
    WIDTH,
    WarehouseEnv,
    can_pick,
    draw_environment,
    is_collision,
)
from evaluacion import evalua, posiciones_aleatorias  # noqa: E402
from q_learning import q_learning  # noqa: E402
from recompensa import RECOMPENSAS  # noqa: E402
from representacion import TileCoder  # noqa: E402
from sarsa import sarsa  # noqa: E402

SALIDA = Path(__file__).resolve().parent
ENTORNO = 1

# --- Estilo (paleta de referencia, modo claro) -------------------------------
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
TINTA_SUAVE = "#898781"
REJILLA = "#e1e0d9"
EJE = "#c3c2b7"
SERIE = {"sarsa": "#2a78d6", "q_learning": "#eb6834"}
NOMBRE = {"sarsa": "SARSA", "q_learning": "Q-learning"}
AZULES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
# Estado del final de un episodio: color + marcador (nunca solo color)
FINAL = {
    "exito": ("#0ca30c", "o", "Coge un objeto"),
    "sin llegar": ("#fab219", "s", "No llega (da vueltas)"),
    "choque": ("#d03b3b", "X", "Choca"),
}
OBJETO = "#6250d6"  # violeta: distinto de las dos series y de los estados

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


def guarda(fig, nombre):
    ruta = SALIDA / nombre
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {ruta.relative_to(RAIZ)}")


def obs_en(x, y):
    """Observación del entorno 1 con el agente en (x, y) y sin objeto cogido."""
    return np.array([x, y, *np.ravel(FIXED_OBJECTS), 0, 0, 0], dtype=float)


def dibuja_almacen(ax, radios=True):
    draw_environment(ax)
    for i, (ox, oy) in enumerate(FIXED_OBJECTS, start=1):
        if radios:
            ax.add_patch(
                Circle(
                    (ox, oy),
                    PICKUP_DISTANCE + AGENT_RADIUS,
                    facecolor=OBJETO,
                    alpha=0.12,
                    edgecolor=OBJETO,
                    linestyle="--",
                    linewidth=1,
                )
            )
        ax.add_patch(Circle((ox, oy), 0.15, facecolor=OBJETO, edgecolor="white", lw=1.5, zorder=5))
        ax.annotate(f"{i}", (ox + 0.25, oy + 0.15), color=TINTA_2, fontsize=9, zorder=6)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


# --- 01 · El entorno ----------------------------------------------------------
def figura_entorno():
    fig, ax = plt.subplots(figsize=(7.5, 7))
    # Zona prohibida para el centro del agente (chocaría)
    paso = 0.025
    xs = np.arange(paso / 2, WIDTH, paso)
    ys = np.arange(paso / 2, HEIGHT, paso)
    prohibida = np.array([[is_collision(x, y) for x in xs] for y in ys], dtype=float)
    ax.imshow(
        np.ma.masked_where(prohibida == 0, prohibida),
        origin="lower",
        extent=(0, WIDTH, 0, HEIGHT),
        cmap=matplotlib.colors.ListedColormap(["#e1e0d9"]),
        alpha=0.9,
        zorder=0,
    )
    dibuja_almacen(ax)
    # Un agente de ejemplo y lo que observa
    agente = (6.3, 2.8)
    ax.add_patch(Circle(agente, AGENT_RADIUS, facecolor="orange", edgecolor="white", lw=1.5, zorder=6))
    ax.annotate(
        "agente\nobs = [6.3, 2.8,  2, 3,  5, 2,  8, 4,  0, 0, 0]\n"
        "el agente solo usa obs[0:2] = (x, y)",
        agente,
        xytext=(5.4, 7.3),
        fontsize=9,
        color=TINTA,
        arrowprops={"arrowstyle": "-", "color": TINTA_SUAVE, "lw": 1},
        bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": EJE},
        zorder=7,
    )
    leyenda = [
        Line2D([], [], marker="o", ls="", color=OBJETO, markersize=8, label="Objeto (posición fija)"),
        Rectangle((0, 0), 1, 1, fc=OBJETO, alpha=0.15, ec=OBJETO, ls="--",
                  label=f"Desde aquí se puede coger (≤ {PICKUP_DISTANCE + AGENT_RADIUS:.1f} m del centro)"),
        Rectangle((0, 0), 1, 1, fc="#e1e0d9", label="El centro del agente aquí = choque"),
        Rectangle((0, 0), 1, 1, fc="indianred", ec="darkred", label="Estantería"),
        Rectangle((0, 0), 1, 1, fc="lightgreen", ec="green", alpha=0.6, label="Zona de entrega (no se usa en el entorno 1)"),
    ]
    ax.legend(handles=leyenda, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8.5)
    ax.set_title("Entorno 1: llegar a cualquier objeto y cogerlo")
    guarda(fig, "01_entorno.png")


# --- 02 · Tile coding ---------------------------------------------------------
def figura_tile_coding(coder):
    punto = (3.1, 3.6)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 1]})

    # Izquierda: un tiling y el tile activo
    ax = axes[0]
    dibuja_almacen(ax, radios=False)
    for k in range(coder.nx + 1):
        ax.axvline(k * coder.tile_width, color=TINTA_SUAVE, lw=0.6, zorder=1)
    for k in range(coder.ny + 1):
        ax.axhline(k * coder.tile_height, color=TINTA_SUAVE, lw=0.6, zorder=1)
    esquinas = coder.esquinas(*punto)
    x0, y0 = esquinas[0]
    ax.add_patch(Rectangle((x0, y0), coder.tile_width, coder.tile_height, fc=AZULES[3], alpha=0.45, zorder=2))
    ax.add_patch(Circle(punto, AGENT_RADIUS, facecolor="orange", edgecolor="white", lw=1.5, zorder=6))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_title(f"Un tiling: rejilla de {coder.nx}×{coder.ny} tiles de "
                 f"{coder.tile_width:g}×{coder.tile_height:g} m")

    # Derecha: los num_tilings tiles activos, desplazados
    ax = axes[1]
    dibuja_almacen(ax, radios=False)
    for k, (x0, y0) in enumerate(esquinas):
        color = AZULES[1 + k % (len(AZULES) - 1)]
        ax.add_patch(Rectangle((x0, y0), coder.tile_width, coder.tile_height,
                               fc=color, alpha=0.18, ec=color, lw=1.4, zorder=2))
    ax.add_patch(Circle(punto, AGENT_RADIUS, facecolor="orange", edgecolor="white", lw=1.5, zorder=6))
    zoom = 1.6
    ax.set_xlim(punto[0] - zoom, punto[0] + zoom)
    ax.set_ylim(punto[1] - zoom, punto[1] + zoom)
    ax.set_title(f"Los {coder.num_tilings} tiles activos en ({punto[0]}, {punto[1]}), uno por tiling")
    activos = coder.activos(*punto)
    ax.text(
        0.02, 0.02,
        f"x(s) tiene {coder.num_caracteristicas} componentes; {coder.num_tilings} valen 1:\n"
        f"{activos.tolist()}\n"
        "q̂(s, a) = suma de los pesos de esos tiles en la fila de la acción a",
        transform=ax.transAxes, fontsize=8.5, color=TINTA,
        bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": EJE}, zorder=7,
    )
    fig.suptitle("Qué ve el agente: la posición (x, y) convertida en tiles activos", fontweight="bold")
    guarda(fig, "02_tile_coding.png")


# --- 03 · Curvas de aprendizaje -----------------------------------------------
def media_movil(v, ventana):
    v = np.asarray(v, dtype=float)
    return np.convolve(v, np.ones(ventana) / ventana, mode="valid")


def figura_curvas(historiales, ventana=200):
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for nombre, h in historiales.items():
        c = SERIE[nombre]
        x = np.arange(len(h["exitos"]))[ventana - 1:] + 1
        exito = media_movil(h["exitos"], ventana) * 100
        pasos = media_movil(h["pasos"], ventana)
        axes[0].plot(x, exito, color=c, label=NOMBRE[nombre])
        axes[1].plot(x, pasos, color=c, label=NOMBRE[nombre])
        val = np.array(h["validacion"], dtype=float)
        axes[2].plot(val[:, 0], val[:, 1] * 100, color=c, marker="o", markersize=4,
                     label=f"{NOMBRE[nombre]} (final: {val[-1, 1]:.0%})")
    axes[0].set_ylabel("% éxito")
    axes[0].set_title(f"Entrenamiento (con exploración): % de episodios con éxito, media móvil de {ventana}")
    axes[1].set_ylabel("pasos")
    axes[1].set_yscale("log")
    axes[1].set_yticks([10, 20, 50, 100, 200])
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].set_title(f"Entrenamiento: pasos por episodio, media móvil de {ventana} (escala log)")
    axes[2].set_ylabel("% éxito")
    axes[2].set_title("Política greedy en las 100 posiciones de validación")
    axes[2].set_xlabel("episodio de entrenamiento")
    for ax in axes:
        ax.grid(True, axis="y")
        ax.legend(loc="lower right" if ax is not axes[1] else "upper right")
    axes[0].set_ylim(0, 102)
    axes[2].set_ylim(0, 102)
    fig.tight_layout()
    guarda(fig, "03_curvas_aprendizaje.png")


# --- 04 · Valor y política ----------------------------------------------------
def figura_valor_politica(nombre, agente, resolucion=0.1):
    xs = np.arange(resolucion / 2, WIDTH, resolucion)
    ys = np.arange(resolucion / 2, HEIGHT, resolucion)
    valor = np.full((len(ys), len(xs)), np.nan)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            if not is_collision(x, y):
                valor[i, j] = agente.q(obs_en(x, y)).max()

    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("azules", AZULES)
    im = ax.imshow(valor, origin="lower", extent=(0, WIDTH, 0, HEIGHT), cmap=cmap, zorder=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("max_a q̂(s, a)  ≈  −(pasos que faltan para coger)", color=TINTA_2)
    cb.outline.set_visible(False)
    dibuja_almacen(ax)
    flechas = np.arange(0.25, WIDTH, 0.5)
    for x in flechas:
        for y in flechas:
            if is_collision(x, y):
                continue
            accion = agente.accion_greedy(obs_en(x, y))
            if accion == PICK:
                ax.plot(x, y, marker="*", color="white", markeredgecolor=TINTA, markersize=9, zorder=4)
            else:
                u, v = MOVES[accion]
                ax.arrow(x - u * 0.6, y - v * 0.6, u * 1.2, v * 1.2, head_width=0.09,
                         head_length=0.08, length_includes_head=True, color=TINTA, lw=0.6, zorder=4)
    leyenda = [
        Line2D([], [], marker=r"$\rightarrow$", ls="", color=TINTA, markersize=10, label="Acción greedy: moverse"),
        Line2D([], [], marker="*", ls="", color="white", markeredgecolor=TINTA, markersize=10, label="Acción greedy: coger"),
        Line2D([], [], marker="o", ls="", color=OBJETO, markersize=8, label="Objeto"),
    ]
    ax.legend(handles=leyenda, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    ax.set_title(f"{NOMBRE[nombre]}: valor aprendido y política greedy")
    guarda(fig, f"04_valor_politica_{nombre}.png")


# --- 05 · Trayectorias --------------------------------------------------------
def recorre(agente, posicion, max_pasos=300):
    env = WarehouseEnv(**ENTORNOS[ENTORNO], recompensa=RECOMPENSAS[ENTORNO], max_steps=max_pasos)
    obs, _ = env.reset(seed=0, options={"posicion": posicion})
    camino = [tuple(env.agent_pos)]
    while True:
        obs, _, terminated, truncated, info = env.step(agente.accion_greedy(obs))
        camino.append(tuple(env.agent_pos))
        if terminated or truncated:
            break
    final = "choque" if info["evento"] == "choque" else "exito" if terminated else "sin llegar"
    return np.array(camino), final


def figura_trayectorias(agentes, posiciones):
    fig, axes = plt.subplots(1, len(agentes), figsize=(7 * len(agentes), 7))
    for ax, (nombre, agente) in zip(np.atleast_1d(axes), agentes.items()):
        dibuja_almacen(ax)
        for p in posiciones:
            camino, final = recorre(agente, p)
            color, marcador, _ = FINAL[final]
            ax.plot(camino[:, 0], camino[:, 1], color=SERIE[nombre], lw=1.5, alpha=0.8, zorder=3)
            ax.plot(*camino[0], marker="o", color=SERIE[nombre], markeredgecolor="white", markersize=7, zorder=4)
            ax.plot(*camino[-1], marker=marcador, color=color, markeredgecolor="white", markersize=10, zorder=5)
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, HEIGHT)
        ax.set_title(f"{NOMBRE[nombre]}: recorridos de la política greedy")
        leyenda = [Line2D([], [], marker="o", ls="", color=SERIE[nombre], markersize=7, label="Salida")]
        leyenda += [Line2D([], [], marker=m, ls="", color=c, markersize=9, label=f"Final: {t}")
                    for c, m, t in FINAL.values()]
        ax.legend(handles=leyenda, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    guarda(fig, "05_trayectorias.png")


# --- 06 · Validación frente al óptimo -----------------------------------------
def pasos_optimos(posicion, limite=80):
    """Pasos mínimos (moverse + coger) desde ``posicion``: búsqueda en anchura
    sobre la rejilla de 0,25 m que recorre el agente desde esa salida."""
    x0, y0 = posicion
    cola = deque([(0, 0, 0)])
    vistos = {(0, 0)}
    while cola:
        i, j, d = cola.popleft()
        x, y = x0 + i * AGENT_STEP, y0 + j * AGENT_STEP
        if any(can_pick((x, y), o) for o in FIXED_OBJECTS):
            return d + 1
        if d >= limite:
            continue
        for di, dj in ((0, 1), (0, -1), (-1, 0), (1, 0)):
            n = (i + di, j + dj)
            if n not in vistos and not is_collision(x0 + n[0] * AGENT_STEP, y0 + n[1] * AGENT_STEP):
                vistos.add(n)
                cola.append((*n, d + 1))
    return np.nan


def figura_validacion(agentes, posiciones):
    optimos = np.array([pasos_optimos(p) for p in posiciones])
    resultados = {n: evalua(a, posiciones, entorno=ENTORNO) for n, a in agentes.items()}

    fig, axes = plt.subplots(1, len(agentes) + 1, figsize=(6.2 * (len(agentes) + 1), 6.2))
    for ax, (nombre, r) in zip(axes, resultados.items()):
        dibuja_almacen(ax)
        for clave, (color, marcador, texto) in FINAL.items():
            sel = r["final"] == clave
            if sel.any():
                ax.scatter(posiciones[sel, 0], posiciones[sel, 1], c=color, marker=marcador,
                           s=45, edgecolors="white", linewidths=1, zorder=5,
                           label=f"{texto}: {sel.sum()}")
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, HEIGHT)
        ax.set_title(f"{NOMBRE[nombre]}: cómo acaba cada salida de validación")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)

    ax = axes[-1]
    tope = 0
    # Los pasos son enteros: desplazamos un poco cada serie para que no se tapen.
    desplaza = {"sarsa": -0.18, "q_learning": 0.18}
    for nombre, r in resultados.items():
        ok = r["final"] == "exito"
        extra = r["pasos"][ok] - optimos[ok]
        ax.scatter(optimos[ok] + desplaza[nombre], r["pasos"][ok], s=36, color=SERIE[nombre], alpha=0.75,
                   edgecolors="white", linewidths=1, zorder=4,
                   label=f"{NOMBRE[nombre]}: {extra.mean():+.1f} pasos de media sobre el óptimo")
        tope = max(tope, r["pasos"][ok].max(), np.nanmax(optimos))
    ax.plot([0, tope + 2], [0, tope + 2], color=TINTA_SUAVE, lw=1, ls="--", zorder=2)
    ax.annotate("óptimo (pasos agente = pasos mínimos)", (tope * 0.55, tope * 0.55),
                xytext=(10, -14), textcoords="offset points", fontsize=8.5, color=TINTA_SUAVE, rotation=38)
    ax.set_xlim(0, tope + 2)
    ax.set_ylim(0, tope + 2)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_xlabel("pasos mínimos (búsqueda en anchura)")
    ax.set_ylabel("pasos de la política greedy")
    ax.set_title("Episodios con éxito: pasos frente al óptimo")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1))
    guarda(fig, "06_validacion.png")
    return resultados, optimos


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodios", type=int, default=10000)
    parser.add_argument("--alpha", type=float, default=0.025)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n_tiles", type=int, nargs=2, default=(10, 10))
    parser.add_argument("--num_tilings", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    coder = TileCoder(n_tiles=args.n_tiles, num_tilings=args.num_tilings)
    print("Figuras del entorno:")
    figura_entorno()
    figura_tile_coding(coder)

    agentes, historiales = {}, {}
    for nombre, algoritmo in (("sarsa", sarsa), ("q_learning", q_learning)):
        print(f"Entrenando {NOMBRE[nombre]} ({args.episodios} episodios)...")
        env = WarehouseEnv(**ENTORNOS[ENTORNO], recompensa=RECOMPENSAS[ENTORNO])
        agente = AgenteLineal(
            TileCoder(n_tiles=args.n_tiles, num_tilings=args.num_tilings),
            num_acciones=env.action_space.n,
        )
        historiales[nombre] = algoritmo(
            env, agente, args.episodios, args.alpha, args.gamma,
            seed=args.seed, evalua_cada=max(1, args.episodios // 40),
        )
        agentes[nombre] = agente

    print("Figuras del aprendizaje:")
    figura_curvas(historiales)
    for nombre, agente in agentes.items():
        figura_valor_politica(nombre, agente)
    posiciones = posiciones_aleatorias(100)
    figura_trayectorias(agentes, posiciones[:15])
    resultados, optimos = figura_validacion(agentes, posiciones)

    print("\nResumen (100 posiciones de validación):")
    for nombre, r in resultados.items():
        ok = r["final"] == "exito"
        print(f"  {NOMBRE[nombre]:10s} éxito {r['tasa_exito']:.0%} · choques {r['tasa_choque']:.0%} · "
              f"pasos medios {r['pasos_medios']:.1f} · sobre el óptimo "
              f"{(r['pasos'][ok] - optimos[ok]).mean():+.1f}")


if __name__ == "__main__":
    main()
