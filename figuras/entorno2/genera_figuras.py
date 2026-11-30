"""Figuras del entorno 2 (DQN con ingeniería de variables y shaping por potencial).

Lee los resultados que deja ``entrena_dqn.py`` en ``resultados/entorno2/`` (no
entrena nada) y guarda en esta carpeta:

    Entorno y diseño
    01_entorno.png                la tarea y dos caminos óptimos
    02_variables.png              las 17 variables que ve la red, sobre un ejemplo
    03_recompensa.png             potencial (pasos que faltan) y qué cambia el shaping
    Modelo
    04_red_q.png                  arquitectura de la red Q
    05_bucle_dqn.png              cómo aprende la DQN (experience replay, red objetivo, n pasos)
    Entrenamiento
    06_curriculo.png              por qué hace falta empezar episodios con el objeto cogido
    07_entrenamiento.png          curvas de la configuración final (varias semillas)
    08_experimentos.png           qué aporta cada decisión de diseño
    Evaluación
    09_politica.png               valor y acción greedy sin objeto / con objeto
    10_trayectorias.png           recorridos de la política greedy
    11_evaluacion_test.png        resultados en 1000 posiciones de test frente al óptimo
    Explicación del entrenamiento con un ejemplo numérico
    12_entrenamiento_jugar.png    paso, episodio, ε-greedy, recompensa y memoria
    13_entrenamiento_aprender.png objetivo a 3 pasos, Huber, Adam, red objetivo
    video_entorno2.gif            vídeo de varios episodios

Uso, desde la raíz del repositorio:

    python figuras/entorno2/genera_figuras.py            # todas
    python figuras/entorno2/genera_figuras.py --solo 03 09 video
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402
from estilo import (  # noqa: E402
    AGUAMARINA,
    AZUL,
    AZULES,
    EJE,
    FINAL,
    NARANJA,
    RAIZ,
    RAMPA_AZUL,
    TINTA,
    TINTA_2,
    TINTA_SUAVE,
    VIOLETA,
    agente,
    dibuja_almacen,
    guarda,
    leyenda_almacen,
    plt,
)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from env import (  # noqa: E402
    ACTION_NAMES,
    AGENT_STEP,
    DELIVERY_AREA,
    DROP,
    ENTORNOS,
    FIXED_OBJECTS,
    HEIGHT,
    MOVES,
    PICK,
    WIDTH,
    WarehouseEnv,
    is_collision,
)
from evaluacion import (  # noqa: E402
    FINALES,
    NUM_TEST,
    SEMILLA_TEST,
    evalua,
    pasos_optimos,
    posiciones_aleatorias,
)
from recompensa import (  # noqa: E402
    VARIANTES_2,
    pasos_restantes,
    potencial,
    recompensa_2,
    recompensa_2_dispersa,
)
from variables import DIRECCIONES, NOMBRES_VARIABLES, caracteristicas, distancia_libre, vector_a_zona  # noqa: E402

SALIDA = Path(__file__).resolve().parent
RESULTADOS = RAIZ / "resultados" / "entorno2"
ENTORNO = 2
CONFIG_FINAL = "final"
OBJETOS = np.array(FIXED_OBJECTS, dtype=float)


def obs_de(x, y, lleva=False, objetos=OBJETOS):
    """Observación cruda del entorno 2 con el agente en (x, y)."""
    objetos = np.array(objetos, dtype=float)
    if lleva:
        objetos = objetos.copy()
        objetos[0] = (x, y)  # el objeto que lleva viaja con él (da igual cuál)
    return np.array([x, y, *objetos.ravel(), float(lleva), 0.0, 0.0])


def leyenda_abajo(ax, handles, ncol=3, y=-0.09, **kw):
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=8.5, **kw)


def dibuja_camino(ax, puntos, lw=2.2, alpha=1.0):
    """Camino (x, y, lleva) por tramos: azul sin objeto, naranja con objeto."""
    puntos = np.array([(x, y, float(l)) for x, y, l in puntos])
    inicio = 0
    for k in range(1, len(puntos) + 1):
        if k == len(puntos) or puntos[k, 2] != puntos[inicio, 2]:
            tramo = puntos[max(inicio - 1, 0):k]  # se une con el tramo anterior
            if len(tramo) >= 2:
                color = NARANJA if puntos[inicio, 2] else AZUL
                ax.plot(tramo[:, 0], tramo[:, 1], color=color, lw=lw, alpha=alpha, zorder=4,
                        solid_capstyle="round")
            inicio = k
    return puntos


# --------------------------------------------------------------------- 01
def figura_entorno():
    fig, ax = plt.subplots(figsize=(8, 8))
    dibuja_almacen(ax, OBJETOS, prohibido=True)
    for salida in ((9.1, 1.2), (0.6, 7.6)):
        pasos, camino = pasos_optimos(salida, camino=True)
        p = dibuja_camino(ax, camino)
        coger = np.flatnonzero(np.diff(p[:, 2]) > 0)[0] + 1
        agente(ax, salida)
        ax.plot(*p[coger, :2], marker="*", color="white", markeredgecolor=TINTA, markersize=15, zorder=9)
        ax.plot(*p[-1, :2], marker="v", color="white", markeredgecolor=TINTA, markersize=11, zorder=9)
        ax.annotate(f"{pasos} pasos\nmínimos", salida, xytext=(14, -22) if salida[0] > 5 else (14, 6),
                    textcoords="offset points", fontsize=8.5, color=TINTA_2, ha="left" if salida[0] < 5 else "left")
    zx, zy = 2.5, 9.0
    ax.annotate("Soltar aquí = éxito\n(el centro del agente\ndentro de la zona)", (5.0, 9.4), xytext=(5.0, 7.7),
                ha="center", fontsize=8.5, color=TINTA_2,
                arrowprops={"arrowstyle": "-", "color": TINTA_SUAVE, "lw": 0.8})
    h = leyenda_almacen(prohibido=True)
    h += [
        Line2D([], [], color=AZUL, lw=2.2, label="Camino óptimo sin objeto"),
        Line2D([], [], color=NARANJA, lw=2.2, label="Camino óptimo con objeto"),
        Line2D([], [], marker="*", ls="", color="white", markeredgecolor=TINTA, markersize=12, label="Coger (acción 4)"),
        Line2D([], [], marker="v", ls="", color="white", markeredgecolor=TINTA, markersize=9, label="Soltar (acción 5)"),
    ]
    leyenda_abajo(ax, h, ncol=3)
    ax.set_title("Entorno 2: coger un objeto y entregarlo en la zona")
    guarda(fig, SALIDA, "01_entorno.png")


# --------------------------------------------------------------------- 02
GRUPOS = (
    ("Posición", 0, 2),
    ("Fase", 2, 3),
    ("Objetos", 3, 9),
    ("Zona", 9, 11),
    ("Indicadores", 11, 13),
    ("Sensores", 13, 17),
)


def figura_variables():
    x, y = 4.45, 2.5
    obs = obs_de(x, y)
    f = caracteristicas(obs)
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.05, 1]})

    dibuja_almacen(ax, OBJETOS, prohibido=True)
    for i, (ox, oy) in enumerate(OBJETOS, start=1):
        ax.add_patch(FancyArrowPatch((x, y), (ox, oy), arrowstyle="-|>", mutation_scale=12,
                                     color=VIOLETA, lw=1.4, zorder=7, shrinkA=6, shrinkB=6))
    dzx, dzy = vector_a_zona(x, y)
    ax.add_patch(FancyArrowPatch((x, y), (x + dzx, y + dzy), arrowstyle="-|>", mutation_scale=12,
                                 color="#2e8b3d", lw=1.6, zorder=7, shrinkA=6, shrinkB=0))
    for ux, uy in DIRECCIONES:
        d = distancia_libre(x, y, ux, uy)
        ax.plot([x, x + ux * d], [y, y + uy * d], color=TINTA, lw=2.4, zorder=8, solid_capstyle="butt")
        ax.plot(x + ux * d, y + uy * d, marker="|" if ux else "_", color=TINTA, markersize=9, mew=2, zorder=8)
    agente(ax, (x, y))
    ax.annotate("sensor derecha:\nestantería a 0,25 m", (x + 0.25, y), xytext=(6.0, 1.0), fontsize=8.5,
                color=TINTA_2, arrowprops={"arrowstyle": "-", "color": TINTA_SUAVE, "lw": 0.8})
    ax.annotate("vector a la zona", (x, 6.0), xytext=(x - 2.4, 6.4), fontsize=8.5, color="#2e8b3d")
    ax.annotate("vectores a\nlos objetos", (3.2, 2.75), xytext=(2.5, 0.35), fontsize=8.5, color=VIOLETA,
                arrowprops={"arrowstyle": "-", "color": VIOLETA, "lw": 0.8})
    h = [
        Line2D([], [], color=VIOLETA, lw=1.4, marker=">", label="dx, dy a cada objeto"),
        Line2D([], [], color="#2e8b3d", lw=1.6, marker=">", label="dx, dy a la zona"),
        Line2D([], [], color=TINTA, lw=2.4, label="Sensores (hasta 1 m)"),
    ]
    leyenda_abajo(ax, h, ncol=3)
    ax.set_title(f"Agente en ({x}, {y}), sin objeto")

    ypos = np.arange(len(f))[::-1]
    axb.barh(ypos, f, color=AZUL, height=0.62, zorder=3)
    axb.axvline(0, color=EJE, lw=1)
    for yy, v in zip(ypos, f):
        axb.text(v + (0.03 if v >= 0 else -0.03), yy, f"{v:+.2f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.5, color=TINTA_2)
    axb.set_yticks(ypos)
    axb.set_yticklabels(NOMBRES_VARIABLES, fontsize=9)
    axb.set_xlim(-1.15, 1.25)
    axb.grid(True, axis="x")
    for nombre, a, b in GRUPOS:
        y0, y1 = ypos[b - 1] - 0.45, ypos[a] + 0.45
        if a:
            axb.axhline(ypos[a] + 0.5, color=EJE, lw=0.8, ls=":")
        axb.text(1.29, (y0 + y1) / 2, nombre, ha="left", va="center", fontsize=9, color=TINTA_SUAVE,
                 fontweight="bold", clip_on=False)
    axb.set_xlabel("valor (todas en [-1, 1])")
    axb.set_title("Las 17 variables de entrada de la red")
    fig.suptitle("Ingeniería de variables: de 11 números crudos a 17 variables con significado",
                 fontweight="bold", y=0.98)
    guarda(fig, SALIDA, "02_variables.png")


# --------------------------------------------------------------------- 03
def mapa_pasos(lleva, resolucion=0.05):
    xs = np.arange(resolucion / 2, WIDTH, resolucion)
    ys = np.arange(resolucion / 2, HEIGHT, resolucion)
    z = np.full((len(ys), len(xs)), np.nan)
    for i, yy in enumerate(ys):
        for j, xx in enumerate(xs):
            if not is_collision(xx, yy):
                z[i, j] = pasos_restantes(obs_de(xx, yy, lleva))
    return z


def figura_recompensa():
    fig = plt.figure(figsize=(16, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95], wspace=0.28)
    vmax = 60
    for k, (lleva, titulo) in enumerate(((False, "Sin objeto"), (True, "Con objeto"))):
        ax = fig.add_subplot(gs[k])
        z = mapa_pasos(lleva)
        im = ax.imshow(z, origin="lower", extent=(0, WIDTH, 0, HEIGHT), cmap=RAMPA_AZUL, vmin=0, vmax=vmax, zorder=0)
        cs = ax.contour(np.linspace(0.025, WIDTH - 0.025, z.shape[1]), np.linspace(0.025, HEIGHT - 0.025, z.shape[0]),
                        z, levels=[10, 20, 30, 40, 50], colors="white", linewidths=0.7, zorder=1)
        ax.clabel(cs, fontsize=7, fmt="%d")
        dibuja_almacen(ax, None if lleva else OBJETOS, radios=not lleva, zona_rellena=False)
        ax.set_title(f"{titulo}")
    cb = fig.colorbar(im, ax=fig.axes[:2], shrink=0.78, pad=0.02)
    cb.set_label("pasos que faltan para entregar  =  −Φ(s)", color=TINTA_2)
    cb.outline.set_visible(False)

    # Qué recompensa recibe cada acción en un estado concreto
    ax = fig.add_subplot(gs[2])
    s = obs_de(3.5, 7.0, lleva=True)
    acciones = ["arriba\n(hacia la zona)", "abajo", "izquierda", "derecha", "coger\n(no hace nada)"]
    base, shaped = [], []
    for a in range(5):
        if a in MOVES:
            dx, dy = MOVES[a]
            s2 = s.copy()
            s2[0] += dx
            s2[1] += dy
            s2[2:4] = s2[0:2]
            ev = "movimiento"
        else:
            s2, ev = s.copy(), "sin_efecto"
        base.append(recompensa_2_dispersa(s, a, s2, ev))
        shaped.append(recompensa_2(s, a, s2, ev))
    yy = np.arange(len(acciones))[::-1]
    ax.barh(yy + 0.19, base, height=0.36, color=NARANJA, label="Solo resultado", zorder=3)
    ax.barh(yy - 0.19, shaped, height=0.36, color=AZUL, label="Resultado + progreso (la que se usa)", zorder=3)
    for y0, b, sh in zip(yy, base, shaped):
        ax.text(min(b, 0) - 0.05, y0 + 0.19, f"{b:+.2f}", va="center", ha="right", fontsize=8, color=TINTA_2)
        ax.text(min(sh, 0) - 0.05 if sh < 0 else sh + 0.05, y0 - 0.19, f"{sh:+.2f}", va="center",
                ha="right" if sh < 0 else "left", fontsize=8, color=TINTA_2)
    ax.axvline(0, color=EJE, lw=1)
    ax.set_yticks(yy)
    ax.set_yticklabels(acciones, fontsize=9)
    ax.set_xlim(-2.6, 0.6)
    ax.grid(True, axis="x")
    ax.set_xlabel("recompensa del paso")
    ax.set_title("Lleva el objeto en (3,5; 7): recompensa por acción")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.11), fontsize=8.5, ncol=1)
    ax.text(0.0, -0.27, "Soltar aquí (fuera de la zona) o chocar: −100 en los dos casos.\n"
            "Solo con el resultado todas las direcciones valen −1: la recompensa\n"
            "no dice hacia dónde ir. Con el progreso, acercarse = 0 y alejarse = −2.",
            transform=ax.transAxes, fontsize=8.5, color=TINTA_2, va="top")
    fig.suptitle("Recompensa del entorno 2:  r' = r + Φ(s') − Φ(s),  con Φ(s) = −(pasos que faltan, estimados)",
                 fontweight="bold", y=0.98)
    guarda(fig, SALIDA, "03_recompensa.png")


# --------------------------------------------------------------------- 04
def caja(ax, x, y, w, h, texto, fc="white", ec=EJE, fontsize=9, color=TINTA, lw=1.2, weight="normal", ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=lw,
                                zorder=3))
    tx = x + w / 2 if ha == "center" else x + 0.015
    ax.text(tx, y + h / 2, texto, ha=ha, va="center", fontsize=fontsize, color=color, zorder=4, fontweight=weight)


def flecha(ax, a, b, color=TINTA_SUAVE, texto=None, lw=1.4, rad=0.0, fontsize=8.5, desplaza=(0, 0.015), estilo="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=estilo, mutation_scale=14, color=color, lw=lw, zorder=6,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    if texto:
        ax.text((a[0] + b[0]) / 2 + desplaza[0], (a[1] + b[1]) / 2 + desplaza[1], texto, ha="center",
                va="bottom", fontsize=fontsize, color=TINTA_2, zorder=5)


def figura_red(config):
    capas = config["hiperparametros"]["policy_kwargs"]["net_arch"]
    n_in, n_out = len(NOMBRES_VARIABLES), 6
    tam = [n_in, *capas, n_out]
    parametros = sum(a * b + b for a, b in zip(tam[:-1], tam[1:]))
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    xs = [0.30, 0.47, 0.64, 0.80]
    visibles = [n_in, 10, 10, n_out]
    posiciones = []
    for k, (x, nv) in enumerate(zip(xs, visibles)):
        ys = np.linspace(0.86, 0.14, nv)
        posiciones.append(ys)
    # conexiones (tenues)
    for k in range(3):
        for y0 in posiciones[k]:
            for y1 in posiciones[k + 1]:
                ax.plot([xs[k], xs[k + 1]], [y0, y1], color=EJE, lw=0.35, alpha=0.55, zorder=1)
    colores = [AZUL, AZULES[3], AZULES[3], NARANJA]
    for k, (x, ys) in enumerate(zip(xs, posiciones)):
        for j, yy in enumerate(ys):
            if k in (1, 2) and j == 5:
                ax.text(x, yy, "⋮", ha="center", va="center", fontsize=16, color=TINTA_SUAVE, zorder=4)
                continue
            ax.scatter([x], [yy], s=130, color=colores[k], edgecolors="white", linewidths=1, zorder=3)
    # etiquetas de entrada
    for nombre, yy in zip(NOMBRES_VARIABLES, posiciones[0]):
        ax.text(xs[0] - 0.02, yy, nombre, ha="right", va="center", fontsize=8.2, color=TINTA_2)
    for (grupo, a, b) in GRUPOS:
        y0, y1 = posiciones[0][a], posiciones[0][b - 1]
        ax.plot([0.125, 0.125], [y1 - 0.012, y0 + 0.012], color=TINTA_SUAVE, lw=1.2)
        ax.text(0.118, (y0 + y1) / 2, grupo, ha="right", va="center", fontsize=8.5, color=TINTA_SUAVE, fontweight="bold")
    nombres_acc = [f"q̂(s, {a})" for a in ACTION_NAMES]
    for nombre, yy in zip(nombres_acc, posiciones[3]):
        ax.text(xs[3] + 0.02, yy, nombre, ha="left", va="center", fontsize=9, color=TINTA)
    ax.add_patch(FancyArrowPatch((0.905, 0.5), (0.955, 0.5), arrowstyle="-|>", mutation_scale=14, color=TINTA_SUAVE))
    ax.text(0.958, 0.5, "argmax\n= acción", ha="left", va="center", fontsize=9, color=TINTA)
    titulos = [
        f"Entrada\n{n_in} variables",
        f"Capa oculta 1\n{capas[0]} neuronas · ReLU",
        f"Capa oculta 2\n{capas[1]} neuronas · ReLU",
        f"Salida\n{n_out} valores q̂ (lineal)",
    ]
    for x, t in zip(xs, titulos):
        ax.text(x, 0.95, t, ha="center", va="center", fontsize=9.5, color=TINTA, fontweight="bold")
    ax.text(0.55, 0.035,
            f"Perceptrón multicapa totalmente conectado: {parametros:,} parámetros".replace(",", ".")
            + ".  Una sola red para toda la tarea: «lleva_objeto» es una entrada más, no un interruptor.",
            ha="center", fontsize=9.5, color=TINTA_2)
    ax.set_title("La red Q: estado (17 variables) → valor de cada acción", fontsize=13)
    guarda(fig, SALIDA, "04_red_q.png")


# --------------------------------------------------------------------- 05
def miles(n):
    return f"{n:,}".replace(",", ".")


def figura_bucle(config):
    hp = config["hiperparametros"]
    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    gris = "#f3f2ee"
    azul_claro = "#e6f0fc"
    naranja_claro = "#fdebe3"

    caja(ax, 0.03, 0.70, 0.22, 0.16, "Entorno\nWarehouseEnv + 17 variables\nrecompensa con progreso\n50 % de inicios con objeto",
         fc=gris, fontsize=9.5)
    caja(ax, 0.38, 0.70, 0.22, 0.16, f"Red Q\n(la que aprende)\nε-greedy: ε de {hp['exploration_initial_eps']:g} a "
         f"{hp['exploration_final_eps']:g}", fc=azul_claro, ec=AZUL, fontsize=9.5)
    flecha(ax, (0.25, 0.80), (0.38, 0.80), texto="estado s", desplaza=(0, 0.01))
    flecha(ax, (0.38, 0.74), (0.25, 0.74), texto="acción a", desplaza=(0, -0.045))

    caja(ax, 0.03, 0.36, 0.22, 0.20,
         f"Memoria de repetición\n(experience replay)\n{miles(hp['buffer_size'])} transiciones\n(s, a, r, s', fin)",
         fc=naranja_claro, ec=NARANJA, fontsize=9.5)
    flecha(ax, (0.14, 0.70), (0.14, 0.56), texto="guarda cada transición", desplaza=(0.075, -0.01))

    caja(ax, 0.38, 0.38, 0.22, 0.16, f"Minilote al azar\n{hp['batch_size']} transiciones\n(una vez cada "
         f"{hp['train_freq']} pasos)", fc="white", fontsize=9.5)
    flecha(ax, (0.25, 0.46), (0.38, 0.46), texto="muestrea", desplaza=(0, 0.01))

    n = hp.get("n_steps", 1)
    caja(ax, 0.70, 0.62, 0.27, 0.22,
         f"Red objetivo\n(copia congelada de la red Q,\nse actualiza cada {miles(hp['target_update_interval'])} pasos)",
         fc=gris, ec=TINTA_SUAVE, fontsize=9.5)
    caja(ax, 0.70, 0.30, 0.27, 0.22,
         "Objetivo a %d pasos:\ny = r₁ + γr₂ + γ²r₃ + γ³·maxₐ' q̂ₒᵦⱼ(s₄, a')\n(0 tras max si el episodio terminó)" % n,
         fc="white", ec=TINTA_SUAVE, fontsize=9.5)
    flecha(ax, (0.835, 0.62), (0.835, 0.52), texto="maxₐ' q̂ₒᵦⱼ", desplaza=(0.05, -0.02))
    flecha(ax, (0.60, 0.46), (0.70, 0.41))

    caja(ax, 0.44, 0.06, 0.30, 0.16,
         f"Pérdida de Huber( q̂(s, a) − y )\n→ gradiente, Adam (lr = {hp['learning_rate']:g}),\nrecorte de la norma a {hp['max_grad_norm']:g}",
         fc=azul_claro, ec=AZUL, fontsize=9.5)
    flecha(ax, (0.835, 0.30), (0.74, 0.17), texto="y", desplaza=(0.025, -0.01))
    flecha(ax, (0.55, 0.38), (0.55, 0.22), texto="q̂(s, a)", desplaza=(0.035, -0.01))
    flecha(ax, (0.645, 0.22), (0.645, 0.70), color=AZUL)
    ax.text(0.652, 0.30, "actualiza\nlos pesos\nde la red Q", fontsize=8.5, color=AZUL, va="center")
    flecha(ax, (0.60, 0.80), (0.70, 0.76), color=TINTA_SUAVE, texto="copia", desplaza=(0, 0.01), estilo="-|>")

    ax.text(0.03, 0.31,
            "Por qué cada pieza:\n"
            "• Memoria: los pasos seguidos de un episodio se parecen mucho;\n"
            "  aprender de minilotes al azar los descorrelaciona y reutiliza\n"
            "  cada experiencia muchas veces.\n"
            "• Red objetivo: el objetivo y no cambia con cada actualización,\n"
            "  así la red no persigue un blanco que se mueve.\n"
            "• n pasos: la recompensa viaja n pasos hacia atrás de una vez\n"
            "  (idea de las trazas de elegibilidad / λ-retorno).",
            fontsize=8.8, color=TINTA_2, va="top")
    ax.set_title("Cómo aprende la DQN (stable-baselines3)", fontsize=13)
    guarda(fig, SALIDA, "05_bucle_dqn.png")


# ----------------------------------------------------------------- datos
# Experimentos de diseño: cada uno cambia UNA cosa respecto a "final"
EXPERIMENTOS_RECOMPENSA = (
    ("final", "Resultado + progreso (final)", AZUL),
    ("potencial", "Resultado + potencial clásico (γ)", NARANJA),
    ("premio_coger", "Resultado + premio de +50 al coger", AGUAMARINA),
    ("sin_shaping", "Solo resultado (−1 / −100 / +100)", "#eda100"),
)
EXPERIMENTOS_OTROS = (
    ("final", "Final (currículo + 17 variables)", AZUL),
    ("sin_curriculo", "Sin currículo de inicios con objeto", NARANJA),
    ("cruda", "Observación cruda (9 valores)", VIOLETA),
)


def carga_historiales(nombre):
    """Historiales de todas las semillas de una configuración."""
    historiales = {}
    for sub in sorted((RESULTADOS / nombre).glob("semilla_*")):
        if (sub / "historial.npz").exists():
            with np.load(sub / "historial.npz", allow_pickle=False) as d:
                historiales[sub.name] = {k: d[k] for k in d.files}
    return historiales


def config_final():
    candidatos = sorted((RESULTADOS / CONFIG_FINAL).glob("semilla_*/config.json"))
    if not candidatos:
        return {"hiperparametros": __import__("agente_dqn").HIPERPARAMETROS}
    return json.loads(candidatos[0].read_text())


def fin_exploracion(config):
    hp = config["hiperparametros"]
    return hp["exploration_fraction"] * config.get("pasos", 400_000)


def mejor_semilla():
    """Semilla de la configuración final con mejor validación (más éxito, menos pasos)."""
    mejor, puntuacion = None, None
    for semilla, h in carga_historiales(CONFIG_FINAL).items():
        exito = h["validacion_exito"]
        pasos = np.nan_to_num(h["validacion_pasos_medios"], nan=1e9)
        k = int(np.argmax(exito - 1e-6 * pasos))
        p = (exito[k], -pasos[k])
        if puntuacion is None or p > puntuacion:
            mejor, puntuacion = semilla, p
    return mejor


def agente_final(semilla=None):
    from agente_dqn import AgenteDQN

    semilla = semilla or mejor_semilla()
    return AgenteDQN.carga(RESULTADOS / CONFIG_FINAL / semilla / "mejor_modelo.zip"), semilla


def resultados_test():
    """Evaluación de test (1000 posiciones) de cada semilla final, con caché en disco."""
    cache = RESULTADOS / "test_final.npz"
    semillas = sorted(carga_historiales(CONFIG_FINAL))
    if cache.exists():
        with np.load(cache, allow_pickle=False) as d:
            datos = {k: d[k] for k in d.files}
        if list(datos["semillas"]) == semillas:
            return datos
    print("  Evaluando en test (1000 posiciones) y calculando el óptimo de cada una...")
    posiciones = posiciones_aleatorias(NUM_TEST, seed=SEMILLA_TEST)
    datos = {"semillas": np.array(semillas), "posiciones": posiciones}
    datos["optimos"] = np.array([pasos_optimos(p) for p in posiciones], dtype=float)
    for semilla in semillas:
        agente, _ = agente_final(semilla)
        r = evalua(agente, posiciones, entorno=ENTORNO, seed=SEMILLA_TEST, recompensa=recompensa_2_dispersa)
        datos[f"{semilla}_pasos"] = r["pasos"]
        datos[f"{semilla}_final"] = r["final"]
        datos[f"{semilla}_retornos"] = r["retornos"]
    np.savez_compressed(cache, **datos)
    return datos


def suaviza(x, y, ventana):
    """Media móvil de ``y`` en ventanas de ``ventana`` pasos de entrenamiento."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    centros = np.arange(ventana, x.max() + 1, ventana / 4)
    medias = np.array([np.nanmean(y[(x > c - ventana) & (x <= c)]) if ((x > c - ventana) & (x <= c)).any()
                       else np.nan for c in centros])
    return centros, medias


def eje_pasos(ax):
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_xlabel("pasos de entrenamiento")


# --------------------------------------------------------------------- 06
def mapa_soltar(agente, resolucion=0.1, sostenido=2):
    """q̂(s, soltar) llevando un objeto, en cada punto del almacén."""
    xs = np.arange(resolucion / 2, WIDTH, resolucion)
    ys = np.arange(resolucion / 2, HEIGHT, resolucion)
    estados, indices = [], []
    for i, yy in enumerate(ys):
        for j, xx in enumerate(xs):
            if not is_collision(xx, yy):
                o = OBJETOS.copy()
                o[sostenido] = (xx, yy)
                estados.append(np.array([xx, yy, *o.ravel(), 1.0, 0, 0]))
                indices.append((i, j))
    q = agente.valores_q(np.array(estados))
    z = np.full((len(ys), len(xs)), np.nan)
    for (i, j), v in zip(indices, q[:, DROP]):
        z[i, j] = v
    return z


def figura_curriculo():
    from matplotlib.colors import TwoSlopeNorm

    from agente_dqn import AgenteDQN, InicioConObjeto

    fig = plt.figure(figsize=(18, 6.4))
    gs = fig.add_gridspec(1, 3, wspace=0.22)

    ax = fig.add_subplot(gs[0])
    dibuja_almacen(ax, OBJETOS, radios=False, numeros=False)
    env = InicioConObjeto(WarehouseEnv(**ENTORNOS[ENTORNO], recompensa=recompensa_2_dispersa), 0.5)
    env.reset(seed=3)
    for _ in range(160):
        obs, _ = env.reset()
        if obs[8]:
            ax.plot(obs[0], obs[1], "o", color=NARANJA, markersize=6.5, markeredgecolor=VIOLETA, mew=1.6, zorder=6)
        else:
            ax.plot(obs[0], obs[1], "o", color="#f2a33a", markersize=6, markeredgecolor="white", alpha=0.8, zorder=5)
    ax.set_title("Salidas de entrenamiento")
    leyenda_abajo(ax, [
        Line2D([], [], marker="o", ls="", color="#f2a33a", markersize=7, label="Normal (como en la evaluación)"),
        Line2D([], [], marker="o", ls="", color=NARANJA, markeredgecolor=VIOLETA, mew=1.6, markersize=7,
               label="Con el objeto ya cogido (50 %)"),
    ], ncol=1)

    norma = TwoSlopeNorm(vcenter=0.0, vmin=-110, vmax=110)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", ["#b3261e", "#e88c84", "#f0efec", "#86b6ef", "#184f95"])
    # Dos entrenamientos idénticos (semilla 0, mismo calendario de ε) que solo
    # se diferencian en el currículo, comparados a los 100 000 pasos
    for k, (nombre, titulo) in enumerate((("sin", "Sin currículo"), ("con", "Con currículo"))):
        ax = fig.add_subplot(gs[k + 1])
        ruta = RESULTADOS / "curriculo_100k" / nombre / "modelo_final.zip"
        if not ruta.exists():
            ax.set_title(f"{titulo}: sin resultados")
            continue
        agente = AgenteDQN.carga(ruta)
        titulo = f"{titulo} · 100 000 pasos"
        z = mapa_soltar(agente)
        im = ax.imshow(z, origin="lower", extent=(0, WIDTH, 0, HEIGHT), cmap=cmap, norm=norma, zorder=0)
        dibuja_almacen(ax, np.delete(OBJETOS, 2, axis=0), radios=False, numeros=False, zona_rellena=False)
        ax.set_title(titulo)
        if k == 1:
            cb = fig.colorbar(im, ax=fig.axes[1:3], shrink=0.8, pad=0.02)
            cb.set_label("q̂(s, soltar): lo que la red cree que vale soltar aquí", color=TINTA_2)
            cb.outline.set_visible(False)
    fig.text(0.5, -0.03,
             "Lo correcto: ≈ +100 dentro de la zona (azul) y ≈ −100 fuera (rojo). Dos entrenamientos idénticos "
             "(misma semilla y mismo ε) salvo el currículo. Sin él, a los 100 000 pasos el agente\napenas ha llegado "
             "a la zona con un objeto y la red generaliza «soltar = desastre» también a la zona; con él ya ha "
             "aprendido el +100. Sin currículo también acaba aprendiéndolo, pero más tarde (08_experimentos).",
             ha="center", fontsize=9.5, color=TINTA_2)
    fig.suptitle("Currículo de inicios exploratorios: por qué la mitad de los episodios empiezan con el objeto cogido\n"
                 "(mapas: lo que la red cree que vale soltar en cada punto, llevando el objeto 3; borde verde = zona)",
                 fontweight="bold", y=1.0)
    guarda(fig, SALIDA, "06_curriculo.png")


# --------------------------------------------------------------------- 07
def figura_entrenamiento():
    historiales = carga_historiales(CONFIG_FINAL)
    config = config_final()
    corte = fin_exploracion(config)
    optimo_val = np.mean([pasos_optimos(p) for p in posiciones_aleatorias(100)])
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    ventana = 20_000

    # (a) cómo acaban los episodios de entrenamiento (todas las semillas juntas)
    ax = axes[0, 0]
    t = np.concatenate([h["episodio_t"] for h in historiales.values()])
    f = np.concatenate([h["episodio_final"] for h in historiales.values()])
    bordes = np.arange(0, t.max() + ventana / 2, ventana / 2)
    centros = (bordes[:-1] + bordes[1:]) / 2
    fracciones = []
    for clave in FINALES:
        fr = []
        for a, b in zip(bordes[:-1], bordes[1:]):
            sel = (t > a) & (t <= b)
            fr.append((f[sel] == clave).mean() * 100 if sel.any() else np.nan)
        fracciones.append(fr)
    ax.stackplot(centros, *fracciones, colors=[FINAL[k][0] for k in FINALES], alpha=0.85,
                 labels=[FINAL[k][2] if k != "sin llegar" else f"Truncado ({config.get('max_pasos', 200)} pasos)"
                         for k in FINALES],
                 edgecolor="white", linewidth=0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% de episodios")
    ax.set_title("Episodios de entrenamiento: cómo acaban\n(la mitad empiezan con el objeto cogido)", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)

    # (b) validación: éxito de la política greedy
    ax = axes[0, 1]
    for semilla, h in historiales.items():
        ax.plot(h["validacion_t"], h["validacion_exito"] * 100, color=AZUL, lw=1, alpha=0.35)
    tv = list(historiales.values())[0]["validacion_t"]
    m = np.mean([h["validacion_exito"] for h in historiales.values()], axis=0) * 100
    ax.plot(tv, m, color=AZUL, lw=2.4, label=f"media de las {len(historiales)} semillas")
    ax.plot([], [], color=AZUL, lw=1, alpha=0.35, label="cada semilla")
    ax.set_ylim(0, 102)
    ax.set_ylabel("% de éxito")
    ax.set_title("Validación (política greedy, 100 salidas)")
    ax.legend(loc="lower right", fontsize=8.5)

    # (c) validación: pasos de las entregas frente al óptimo
    ax = axes[0, 2]
    for semilla, h in historiales.items():
        ax.plot(h["validacion_t"], h["validacion_pasos_medios"], color=AZUL, lw=1, alpha=0.35)
    mp = np.nanmean([h["validacion_pasos_medios"] for h in historiales.values()], axis=0)
    ax.plot(tv, mp, color=AZUL, lw=2.4, label="pasos medios de las entregas")
    ax.axhline(optimo_val, color=TINTA_SUAVE, ls="--", lw=1.2, label=f"óptimo medio ({optimo_val:.1f})")
    ax.set_ylim(0, max(120, np.nanmax(mp) * 1.05 if np.isfinite(mp).any() else 120))
    ax.set_ylabel("pasos por episodio")
    ax.set_title("Validación: pasos de las entregas")
    ax.legend(loc="upper right", fontsize=8.5)

    # (d) retorno y (e) duración de los episodios de entrenamiento
    for ax, clave, titulo, etiqueta in (
        (axes[1, 0], "episodio_retorno", "Retorno de los episodios de entrenamiento", "retorno (recompensa con progreso)"),
        (axes[1, 1], "episodio_duracion", "Duración de los episodios de entrenamiento", "pasos por episodio"),
    ):
        curvas = []
        for h in historiales.values():
            c, y = suaviza(h["episodio_t"], h[clave], ventana)
            curvas.append(y)
            ax.plot(c, y, color=AZUL, lw=1, alpha=0.35)
        ax.plot(c, np.nanmean(curvas, axis=0), color=AZUL, lw=2.4)
        ax.set_title(titulo)
        ax.set_ylabel(etiqueta)
        ax.text(0.98, 0.95, f"media móvil de {ventana // 1000}k pasos", transform=ax.transAxes, ha="right",
                va="top", fontsize=8.5, color=TINTA_SUAVE)

    # (f) pérdida
    ax = axes[1, 2]
    for h in historiales.values():
        ax.plot(h["validacion_t"], h["validacion_perdida"], color=AZUL, lw=1, alpha=0.35)
    ax.plot(tv, np.nanmean([h["validacion_perdida"] for h in historiales.values()], axis=0), color=AZUL, lw=2.4)
    ax.set_yscale("log")
    ax.set_title("Pérdida de Huber (media cada 10k pasos)")
    ax.set_ylabel("pérdida")

    for ax in axes.flat:
        eje_pasos(ax)
        ax.grid(True, axis="y")
        ax.axvline(corte, color=TINTA_SUAVE, lw=1, ls=":")
    eps_final = config["hiperparametros"]["exploration_final_eps"]
    axes[0, 1].annotate(f"ε llega a {eps_final:g}".replace(".", ","), (corte, 4), xytext=(6, 0),
                        textcoords="offset points", fontsize=8.5, color=TINTA_SUAVE)
    fig.suptitle("Entrenamiento de la DQN en el entorno 2 (configuración final)", fontweight="bold", y=1.0)
    fig.tight_layout()
    guarda(fig, SALIDA, "07_entrenamiento.png")


# --------------------------------------------------------------------- 08
def curva_media(ax, nombre, etiqueta, color):
    historiales = carga_historiales(nombre)
    if not historiales:
        return
    tv = list(historiales.values())[0]["validacion_t"]
    exito = np.array([h["validacion_exito"] for h in historiales.values()]) * 100
    ax.fill_between(tv, exito.min(axis=0), exito.max(axis=0), color=color, alpha=0.15, lw=0)
    final = exito[:, -5:].mean()
    ax.plot(tv, exito.mean(axis=0), color=color, lw=2.2,
            label=f"{etiqueta}: {final:.0f} % al final ({len(historiales)} semillas)")


def test_experimentos():
    """Éxito en test (1000 salidas) del mejor modelo de cada experimento y semilla (con caché)."""
    from agente_dqn import AgenteDQN

    cache = RESULTADOS / "test_experimentos.json"
    datos = json.loads(cache.read_text()) if cache.exists() else {}
    posiciones = None
    nombres = {k for k, _, _ in (*EXPERIMENTOS_RECOMPENSA, *EXPERIMENTOS_OTROS)}
    for nombre in sorted(nombres):
        for ruta in sorted((RESULTADOS / nombre).glob("semilla_*/mejor_modelo.zip")):
            clave = f"{nombre}/{ruta.parent.name}"
            if clave in datos:
                continue
            if posiciones is None:
                posiciones = posiciones_aleatorias(NUM_TEST, seed=SEMILLA_TEST)
            print(f"  test de {clave}...")
            r = evalua(AgenteDQN.carga(ruta), posiciones, entorno=ENTORNO, seed=SEMILLA_TEST)
            datos[clave] = {k: r[k] for k in ("tasa_exito", "tasa_choque", "tasa_sin_llegar", "pasos_medios")}
            cache.write_text(json.dumps(datos, indent=1))
    return datos


def figura_experimentos():
    test = test_experimentos()
    fig = plt.figure(figsize=(19, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.85], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    for clave, etiqueta, color in EXPERIMENTOS_RECOMPENSA:
        curva_media(ax, clave, etiqueta, color)
    ax.set_title("¿Qué recompensa? (todo lo demás igual)")
    ax.set_ylabel("% de éxito en validación (política greedy)")
    ax2 = fig.add_subplot(gs[1], sharey=ax)
    for clave, etiqueta, color in EXPERIMENTOS_OTROS:
        curva_media(ax2, clave, etiqueta, color)
    ax2.set_title("¿Hacen falta el currículo y las variables?")
    for a in (ax, ax2):
        eje_pasos(a)
        a.set_ylim(0, 102)
        a.grid(True, axis="y")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9, ncol=1)

    # Resultado en test de cada experimento: barra = media de semillas, puntos = cada semilla
    ax3 = fig.add_subplot(gs[2])
    orden = [("final", "Final", AZUL), ("potencial", "Potencial clásico", NARANJA),
             ("sin_curriculo", "Sin currículo", NARANJA), ("premio_coger", "Premio al coger", AGUAMARINA),
             ("cruda", "Observación cruda", VIOLETA), ("sin_shaping", "Solo resultado", "#eda100")]
    etiquetas, medias = [], []
    for k, (clave, etiqueta, color) in enumerate(orden):
        valores = [v["tasa_exito"] * 100 for c, v in test.items() if c.split("/")[0] == clave]
        if not valores:
            continue
        y = len(orden) - 1 - k
        media = float(np.mean(valores))
        ax3.barh(y, media, color=color if clave == "final" else "#c3c2b7", height=0.6, zorder=2)
        ax3.scatter(valores, [y] * len(valores), color=TINTA, s=18, zorder=3)
        ax3.text(max(media, max(valores)) + 2, y, f"{media:.0f} %", va="center", fontsize=9.5, color=TINTA)
        etiquetas.append((y, f"{etiqueta} ({len(valores)})"))
    ax3.set_yticks([y for y, _ in etiquetas])
    ax3.set_yticklabels([e for _, e in etiquetas], fontsize=9.5)
    ax3.set_xlim(0, 112)
    ax3.set_xlabel("% de éxito en test (1000 salidas)")
    ax3.set_title("Resultado en test del mejor modelo")
    ax3.grid(True, axis="x")
    ax3.text(0, -0.17, "Barra: media de las semillas (entre paréntesis) · punto: cada semilla",
             transform=ax3.transAxes, fontsize=8.5, color=TINTA_SUAVE)
    fig.text(0.37, -0.2, "Curvas: media de las semillas · banda: mínimo y máximo · «al final»: media de las 5 "
             "últimas validaciones", ha="center", fontsize=8.5, color=TINTA_SUAVE)
    fig.suptitle("Experimentos de diseño en el entorno 2: cada uno cambia una sola cosa respecto a la configuración final",
                 fontweight="bold")
    guarda(fig, SALIDA, "08_experimentos.png")


# --------------------------------------------------------------------- 09
def objeto_mas_cogido(agente, n=60):
    """Qué objeto suele coger la política (para dibujar el mapa "con objeto")."""
    cuenta = np.zeros(3, int)
    env = WarehouseEnv(**ENTORNOS[ENTORNO], recompensa=recompensa_2_dispersa, max_steps=300)
    for p in posiciones_aleatorias(n, seed=5):
        obs, _ = env.reset(seed=0, options={"posicion": p})
        while True:
            obs, _, term, trunc, info = env.step(agente.accion_greedy(obs))
            if info["evento"] == "recogida":
                cuenta[env.held] += 1
            if term or trunc:
                break
    return cuenta


def figura_politica():
    agente, semilla = agente_final()
    cuenta = objeto_mas_cogido(agente)
    resolucion = 0.1
    xs = np.arange(resolucion / 2, WIDTH, resolucion)
    ys = np.arange(resolucion / 2, HEIGHT, resolucion)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.4))
    for ax, lleva in zip(axes, (False, True)):
        sostenido = int(np.argmax(cuenta))
        estados, indices = [], []
        for i, yy in enumerate(ys):
            for j, xx in enumerate(xs):
                if not is_collision(xx, yy):
                    o = OBJETOS.copy()
                    if lleva:
                        o[sostenido] = (xx, yy)
                    estados.append(np.array([xx, yy, *o.ravel(), float(lleva), 0, 0]))
                    indices.append((i, j))
        q = agente.valores_q(np.array(estados))
        valor = np.full((len(ys), len(xs)), np.nan)
        for (i, j), v in zip(indices, q.max(axis=1)):
            valor[i, j] = v
        im = ax.imshow(valor, origin="lower", extent=(0, WIDTH, 0, HEIGHT), cmap=RAMPA_AZUL, zorder=0)
        cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.02)
        cb.set_label("maxₐ q̂(s, a)", color=TINTA_2)
        cb.outline.set_visible(False)
        objetos = np.delete(OBJETOS, sostenido, axis=0) if lleva else OBJETOS
        dibuja_almacen(ax, objetos, radios=not lleva, numeros=False, zona_rellena=False)
        rejilla = np.arange(0.25, WIDTH, 0.5)
        for xx in rejilla:
            for yy in rejilla:
                if is_collision(xx, yy):
                    continue
                o = OBJETOS.copy()
                if lleva:
                    o[sostenido] = (xx, yy)
                a = agente.accion_greedy(np.array([xx, yy, *o.ravel(), float(lleva), 0, 0]))
                if a == PICK:
                    ax.plot(xx, yy, marker="*", color="white", markeredgecolor=TINTA, markersize=10, zorder=5)
                elif a == DROP:
                    ax.plot(xx, yy, marker="v", color="white", markeredgecolor=TINTA, markersize=7, zorder=5)
                else:
                    u, v = MOVES[a]
                    ax.add_patch(FancyArrowPatch((xx - u * 0.55, yy - v * 0.55), (xx + u * 0.55, yy + v * 0.55),
                                                 arrowstyle="-|>", mutation_scale=7, color=TINTA, lw=0.8, zorder=5))
        ax.set_title("Sin objeto: ir a por uno" if not lleva else f"Con objeto (el {sostenido + 1}): ir a la zona")
    h = [
        Line2D([], [], marker=r"$\rightarrow$", ls="", color=TINTA, markersize=11, label="Moverse"),
        Line2D([], [], marker="*", ls="", color="white", markeredgecolor=TINTA, markersize=11, label="Coger"),
        Line2D([], [], marker="v", ls="", color="white", markeredgecolor=TINTA, markersize=8, label="Soltar"),
        Line2D([], [], marker="o", ls="", color=VIOLETA, markersize=8, label="Objeto"),
    ]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=9.5)
    fig.suptitle("La misma red, dos comportamientos: la acción greedy depende de «lleva_objeto»",
                 fontweight="bold", y=0.98)
    guarda(fig, SALIDA, "09_politica.png")


# --------------------------------------------------------------------- 10
def recorre(agente, posicion, max_pasos=300):
    env = WarehouseEnv(**ENTORNOS[ENTORNO], recompensa=recompensa_2_dispersa, max_steps=max_pasos)
    obs, _ = env.reset(seed=0, options={"posicion": posicion})
    puntos = [(*env.agent_pos, False)]
    acciones = []
    while True:
        a = agente.accion_greedy(obs)
        llevaba = env.agent_has_object
        obs, _, term, trunc, info = env.step(a)
        acciones.append(a)
        # al soltar, el último punto aún es "con objeto" (lo llevaba al llegar)
        puntos.append((*env.agent_pos, env.agent_has_object or (llevaba and a == DROP)))
        if term or trunc:
            break
    from evaluacion import clasifica_final

    return puntos, acciones, clasifica_final(info["evento"], term)


def figura_trayectorias():
    agente, _ = agente_final()
    salidas = posiciones_aleatorias(12, seed=SEMILLA_TEST + 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
    for ax, grupo in zip(axes, (salidas[:6], salidas[6:])):
        dibuja_almacen(ax, OBJETOS)
        for p in grupo:
            puntos, acciones, final = recorre(agente, p)
            arr = dibuja_camino(ax, puntos, lw=1.8, alpha=0.9)
            ax.plot(*p, marker="o", color="#f2a33a", markeredgecolor="white", markersize=9, zorder=7)
            if PICK in acciones and arr[:, 2].any():
                k = int(np.argmax(arr[:, 2] > 0))
                ax.plot(*arr[k, :2], marker="*", color="white", markeredgecolor=TINTA, markersize=12, zorder=8)
            color, marcador, _ = FINAL[final]
            ax.plot(*arr[-1, :2], marker=marcador, color=color, markeredgecolor="white", markersize=11, zorder=9)
    h = [
        Line2D([], [], marker="o", ls="", color="#f2a33a", markersize=9, label="Salida"),
        Line2D([], [], color=AZUL, lw=2, label="Sin objeto"),
        Line2D([], [], color=NARANJA, lw=2, label="Con objeto"),
        Line2D([], [], marker="*", ls="", color="white", markeredgecolor=TINTA, markersize=12, label="Coge"),
    ] + [Line2D([], [], marker=m, ls="", color=c, markersize=10, label=f"Final: {t}") for c, m, t in FINAL.values()]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=9.5)
    fig.suptitle("Recorridos de la política greedy desde 12 salidas de test", fontweight="bold", y=0.97)
    guarda(fig, SALIDA, "10_trayectorias.png")


# --------------------------------------------------------------------- 11
def figura_evaluacion():
    datos = resultados_test()
    _, semilla = agente_final()
    pos, opt = datos["posiciones"], datos["optimos"]
    final, pasos, ret = datos[f"{semilla}_final"], datos[f"{semilla}_pasos"], datos[f"{semilla}_retornos"]
    fig = plt.figure(figsize=(17, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.28)

    ax = fig.add_subplot(gs[0])
    dibuja_almacen(ax, OBJETOS, radios=False, numeros=False)
    for clave in ("exito", "sin llegar", "entrega_fallida", "choque"):
        sel = final == clave
        if sel.any():
            color, marcador, texto = FINAL[clave]
            ax.scatter(pos[sel, 0], pos[sel, 1], s=14 if clave == "exito" else 50, c=color, marker=marcador,
                       edgecolors="white", linewidths=0.6, zorder=5, label=f"{texto}: {sel.sum()}")
    ax.set_title("Cómo acaba cada una de las 1000 salidas")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)

    ax = fig.add_subplot(gs[1])
    ok = final == "exito"
    extra = pasos[ok] - opt[ok]
    bins = np.arange(-0.5, max(12, extra.max() + 1.5), 1)
    ax.hist(extra, bins=bins, color=AZUL, edgecolor="white", linewidth=1, zorder=3)
    ax.axvline(extra.mean(), color=TINTA, lw=1.2, ls="--")
    ax.annotate(f"media {extra.mean():+.1f} pasos", (extra.mean(), ax.get_ylim()[1] * 0.92), xytext=(6, 0),
                textcoords="offset points", fontsize=9, color=TINTA)
    ax.set_xlabel("pasos de la política − pasos mínimos (búsqueda en anchura)")
    ax.set_ylabel("episodios con éxito")
    ax.set_title("¿Cuánto se aleja del camino óptimo?")
    ax.grid(True, axis="y")
    ax.text(0.98, 0.70, f"{(extra == 0).mean():.0%} exactamente óptimos\n{(extra <= 2).mean():.0%} con ≤ 2 pasos de más",
            transform=ax.transAxes, ha="right", fontsize=9, color=TINTA_2)

    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    semillas = list(datos["semillas"])
    filas = []
    for s in semillas:
        f = datos[f"{s}_final"]
        ok_s = f == "exito"
        filas.append([s.replace("semilla_", "semilla "), f"{ok_s.mean():.1%}", f"{(f == 'choque').mean():.1%}",
                      f"{(f == 'entrega_fallida').mean():.1%}", f"{(f == 'sin llegar').mean():.1%}",
                      f"{datos[f'{s}_pasos'][ok_s].mean():.1f}"])
    tabla = ax.table(cellText=filas, colLabels=["", "éxito", "choque", "suelta\nfuera", "da\nvueltas", "pasos"],
                     loc="upper center", cellLoc="center", bbox=[0, 0.52, 1, 0.42])
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    for (r, c), celda in tabla.get_celld().items():
        celda.set_edgecolor(EJE)
        if r == 0:
            celda.set_text_props(fontweight="bold", color=TINTA_2)
        if r > 0 and semillas[r - 1] == semilla:
            celda.set_facecolor("#e6f0fc")
    ax.text(0.0, 0.98, "Las 3 semillas en test (1000 salidas)", fontsize=11, fontweight="bold", va="top")
    resumen = (
        f"Agente presentado ({semilla.replace('_', ' ')}, la mejor en validación):\n"
        f"• éxito {ok.mean():.1%}, choques {(final == 'choque').mean():.1%}\n"
        f"• {pasos[ok].mean():.1f} pasos por entrega (óptimo {opt[ok].mean():.1f})\n"
        f"• retorno medio {ret.mean():.1f} (recompensa sin shaping:\n"
        f"  +100 entregar, −100 fallar, −1 por paso)"
    )
    ax.text(0.0, 0.44, resumen, fontsize=9.5, color=TINTA, va="top", linespacing=1.5)
    fig.suptitle("Evaluación en 1000 posiciones de test (no usadas para entrenar ni para elegir el modelo)",
                 fontweight="bold", y=1.0)
    guarda(fig, SALIDA, "11_evaluacion_test.png")


# -------------------------------------------------------------------- vídeo
def video(n_episodios=4, fps=10):
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle

    agente, _ = agente_final()
    episodios = [recorre(agente, p) for p in posiciones_aleatorias(n_episodios, seed=SEMILLA_TEST + 2)]
    fotogramas = [(e, k) for e, (puntos, _, _) in enumerate(episodios) for k in range(len(puntos))]
    fotogramas += [fotogramas[-1]] * fps  # pausa al final
    fig, ax = plt.subplots(figsize=(5.6, 6.0), dpi=90)

    def dibuja(i):
        e, k = fotogramas[i]
        puntos, acciones, final = episodios[e]
        ax.clear()
        lleva = bool(puntos[k][2])
        objetos = OBJETOS.copy()
        if lleva:
            # el objeto cogido es el más cercano al punto donde se cogió
            kc = next(j for j, p in enumerate(puntos) if p[2])
            sost = int(np.argmin(np.hypot(*(OBJETOS - np.array(puntos[kc][:2])).T)))
            objetos = np.delete(OBJETOS, sost, axis=0)
        dibuja_almacen(ax, objetos, radios=True, numeros=False, ejes=False)
        dibuja_camino(ax, puntos[: k + 1], lw=2)
        ax.add_patch(Circle(puntos[k][:2], 0.2, fc=NARANJA if lleva else "#f2a33a", ec="white", lw=1.5, zorder=8))
        if lleva:
            ax.add_patch(Circle(puntos[k][:2], 0.09, fc=VIOLETA, ec="white", lw=1, zorder=9))
        texto = ACTION_NAMES[acciones[k - 1]] if k else "salida"
        estado = "lleva objeto" if lleva else "sin objeto"
        if k == len(puntos) - 1:
            texto = {"exito": "¡entregado!", "choque": "choque", "entrega_fallida": "soltado fuera",
                     "sin llegar": "sin terminar"}[final]
        ax.set_title(f"Episodio {e + 1} · paso {k} · {estado} · {texto}", fontsize=10)

    anim = FuncAnimation(fig, dibuja, frames=len(fotogramas))
    ruta = SALIDA / "video_entorno2.gif"
    anim.save(ruta, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  {ruta.relative_to(RAIZ)}")


# ----------------------------------------------------------------- 12 y 13
# Explicación del entrenamiento con un ejemplo numérico pequeño: un episodio
# de 6 pasos que empieza con el objeto cogido a 3 movimientos de la zona. Las
# recompensas son las reales (``recompensa_2``); los valores q̂ son de ejemplo.

EJEMPLO_X = 5.0
EJEMPLO_PASOS = (  # (y antes del paso, acción, número del sorteo de ε-greedy)
    (8.25, "arriba", 0.63),
    (8.50, "abajo", 0.04),
    (8.25, "arriba", 0.71),
    (8.50, "arriba", 0.38),
    (8.75, "arriba", 0.90),
    (9.00, "soltar", 0.55),
)
EJEMPLO_EPS = 0.1
EJEMPLO_FILA = 52_301  # número de fila de la memoria del primer paso (de ejemplo)
EJEMPLO_Q_PASO1 = {"arriba": 60, "abajo": 55, "izquierda": 57, "derecha": 57, "coger": 50, "soltar": -90}
EJEMPLO_Q_OBJ_S4 = {"arriba": 88, "abajo": 86, "izquierda": 89, "derecha": 89, "coger": 87, "soltar": 95}


def episodio_ejemplo():
    """Filas (s, a, r, s', fin) del episodio de ejemplo, con la recompensa real."""
    filas = []
    for y, accion, sorteo in EJEMPLO_PASOS:
        obs = obs_de(EJEMPLO_X, y, lleva=True)
        faltan = int(round(-potencial(obs)))
        if accion == "soltar":
            r, y2, fin = recompensa_2(obs, DROP, obs, "entrega"), None, True
        else:
            y2 = y + (AGENT_STEP if accion == "arriba" else -AGENT_STEP)
            r = recompensa_2(obs, ACTION_NAMES.index(accion), obs_de(EJEMPLO_X, y2, lleva=True), "movimiento")
            fin = False
        faltan2 = 0 if fin else int(round(-potencial(obs_de(EJEMPLO_X, y2, lleva=True))))
        filas.append(dict(y=y, accion=accion, sorteo=sorteo, r=r, fin=fin, faltan=faltan, faltan2=faltan2, y2=y2))
    return filas


def num(v, dec=0, signo=False):
    """Número con coma decimal y signo menos tipográfico."""
    s = f"{v:+.{dec}f}" if signo else f"{v:.{dec}f}"
    return s.replace("-", "−").replace(".", ",")


def circulo(ax, x, y, texto, color, r=280, fontsize=9.5):
    ax.scatter([x], [y], s=r, color=color, edgecolors="white", linewidths=1.2, zorder=7, clip_on=False)
    ax.text(x, y, texto, ha="center", va="center", fontsize=fontsize, color="white", fontweight="bold", zorder=8)


def circulo_ejes(ax, x, y, texto, color):
    """Número en un círculo, en coordenadas del eje (para ejes con datos)."""
    ax.text(x, y, texto, transform=ax.transAxes, ha="center", va="center", fontsize=9.5, color="white",
            fontweight="bold", clip_on=False, zorder=8,
            bbox=dict(boxstyle="circle,pad=0.3", fc=color, ec="white", lw=1.2))


def figura_jugar():
    filas = episodio_ejemplo()
    azul_claro, naranja_claro, gris = "#e6f0fc", "#fdebe3", "#f3f2ee"
    fig = plt.figure(figsize=(17, 11.5))
    fig.suptitle("Entrenamiento (1/2) · JUGAR: cómo se genera la experiencia, paso a paso",
                 fontsize=15, fontweight="bold", y=0.985)

    # --- definiciones
    ax = fig.add_axes([0.03, 0.855, 0.95, 0.095])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    caja(ax, 0.005, 0.08, 0.31, 0.84,
         "PASO  = una fila de la tabla de abajo:\nel agente ve el estado s → elige una acción a →\n"
         "el entorno le devuelve la recompensa r, el nuevo estado s' y si terminó",
         fc=azul_claro, ec=AZUL, fontsize=9.6)
    caja(ax, 0.345, 0.08, 0.31, 0.84,
         "EPISODIO  = todos los pasos desde que el agente aparece\nhasta que termina: entrega, choca, suelta fuera\n"
         "o se agota el tiempo (200 pasos). Este ejemplo: 6 pasos",
         fc=azul_claro, ec=AZUL, fontsize=9.6)
    caja(ax, 0.685, 0.08, 0.31, 0.84,
         "ENTRENAMIENTO  = 400.000 pasos seguidos (≈ 11.000 episodios).\nCuando un episodio termina, empieza otro:\n"
         "50 % como en la evaluación, 50 % ya con un objeto cogido (currículo)",
         fc=azul_claro, ec=AZUL, fontsize=9.6)

    # --- mini mapa
    ax = fig.add_axes([0.015, 0.40, 0.19, 0.43])
    zx, zy, zw, zh = DELIVERY_AREA
    ax.add_patch(Rectangle((zx, zy), zw, zh, fc="#bfe8c4", ec="#2e8b3d", lw=1.5, zorder=1))
    ax.text(5.0, 9.38, "zona de entrega", ha="center", fontsize=9, color="#2e8b3d", fontweight="bold")
    for y, f in ((8.25, 4), (8.5, 3), (8.75, 2), (9.0, 1)):
        ax.plot([4.35, 5.65], [y, y], color=EJE, lw=0.8, ls=":", zorder=0)
        ax.text(4.32, y + 0.04, f"y = {num(y, 2)}", ha="right", va="bottom", fontsize=8.5, color=TINTA_2)
        ax.text(5.68, y + 0.04, f"faltan {f}", ha="left", va="bottom", fontsize=8.5, color=TINTA_2)
    tramos = [(4.72, 8.25, 8.5, AZUL, -0.11), (4.98, 8.5, 8.25, NARANJA, -0.11), (5.24, 8.25, 8.5, AZUL, 0.11),
              (5.24, 8.5, 8.75, AZUL, 0.11), (5.24, 8.75, 9.0, AZUL, 0.11)]
    for k, (x, y0, y1, c, dx) in enumerate(tramos, start=1):
        ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=13, color=c, lw=2,
                                     shrinkA=6, shrinkB=4, zorder=4, ls="--" if c == NARANJA else "-"))
        circulo(ax, x + dx, (y0 + y1) / 2, str(k), c, r=170, fontsize=8.5)
    agente(ax, (4.72, 8.25), lleva=True, tam=0.06)
    ax.text(4.98, 8.10, "salida (con el objeto)", ha="center", va="top", fontsize=8.5, color=TINTA_2)
    ax.scatter([5.24], [9.0], marker="*", s=300, color="#0ca30c", zorder=6, edgecolors="white")
    circulo(ax, 5.40, 9.08, "6", "#0ca30c", r=170, fontsize=8.5)
    ax.text(5.40, 9.17, "soltar", ha="center", fontsize=9, color="#0ca30c", fontweight="bold")
    ax.set_xlim(4.05, 5.95)
    ax.set_ylim(7.95, 9.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("El episodio en el mapa\n(zoom bajo la zona, x = 5)", fontsize=10.5)

    # --- tabla del episodio
    ax = fig.add_axes([0.215, 0.365, 0.775, 0.465])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    cols = [0.0, 0.055, 0.20, 0.445, 0.535, 0.765, 0.865]
    cab = ["Paso", "Estado s", f"¿Cómo elige la acción?  (ε = {num(EJEMPLO_EPS, 1)})", "Acción a",
           "Recompensa r  =  −1 + progreso", "¿Fin?", "Se guarda en\nla memoria como"]
    for x, t in zip(cols, cab):
        ax.text(x + 0.004, 0.95, t, fontsize=9.6, fontweight="bold", color=TINTA, va="center")
    ax.plot([0, 1], [0.905, 0.905], color=EJE, lw=1)
    alto = 0.122
    for i, f in enumerate(filas):
        yc = 0.84 - i * alto
        al_azar = f["sorteo"] < EJEMPLO_EPS
        if al_azar:
            ax.add_patch(Rectangle((0, yc - alto / 2 + 0.006), 1, alto - 0.012, fc=naranja_claro, ec="none", zorder=0))
        color = NARANJA if al_azar else ("#0ca30c" if f["fin"] else AZUL)
        circulo(ax, 0.022, yc, str(i + 1), color, r=210, fontsize=9)
        estado = f"y = {num(f['y'], 2)} · faltan {f['faltan']}" + ("\n(dentro de la zona)" if f["faltan"] == 1 else "")
        ax.text(cols[1] + 0.004, yc, estado, fontsize=9.3, va="center", color=TINTA)
        if al_azar:
            elige = f"sorteo {num(f['sorteo'], 2)} < ε  →  acción AL AZAR\n(explorar)"
        else:
            elige = f"sorteo {num(f['sorteo'], 2)} ≥ ε  →  la de mayor q̂\n(aprovechar lo aprendido)"
        ax.text(cols[2] + 0.004, yc, elige, fontsize=9.0, va="center", color=NARANJA if al_azar else TINTA_2,
                fontweight="bold" if al_azar else "normal")
        simbolo = {"arriba": "↑ arriba", "abajo": "↓ abajo", "soltar": "soltar"}[f["accion"]]
        ax.text(cols[3] + 0.004, yc, simbolo, fontsize=9.8, va="center", color=TINTA, fontweight="bold")
        if f["fin"]:
            rec = f"+100 (entrega) + (1 − 0)  =  {num(f['r'], signo=True)}"
        else:
            rec = f"−1 + ({f['faltan']} − {f['faltan2']})  =  {num(f['r'], signo=f['r'] != 0)}"
        ax.text(cols[4] + 0.004, yc, rec, fontsize=9.6, va="center", color=TINTA,
                fontweight="bold")
        ax.text(cols[5] + 0.004, yc, "SÍ: entrega" if f["fin"] else "no", fontsize=9.4, va="center",
                color="#0ca30c" if f["fin"] else TINTA_2, fontweight="bold" if f["fin"] else "normal")
        ax.text(cols[6] + 0.004, yc, f"fila {miles(EJEMPLO_FILA + i)}", fontsize=9.2, va="center", color=NARANJA)
    retorno = sum(f["r"] for f in filas)
    yt = 0.84 - len(filas) * alto + 0.02
    ax.plot([0, 1], [yt + 0.045, yt + 0.045], color=EJE, lw=1)
    ax.text(0.004, yt,
            f"Suma del episodio (retorno) = 0 − 2 + 0 + 0 + 0 + 101 = {num(retorno)}.    "
            "Comprobación: 5 pasos × (−1) + 100 por entregar = 95, más el progreso total (faltaban 4 al salir, 0 al "
            "acabar) = +4  →  99.\nEl paso 2 (al azar, hacia abajo) costó −2 y el paso 3 deshizo el camino con 0: el "
            "rodeo sale 2 puntos más caro que ir directo (retorno 101). Por eso conviene el camino más corto.",
            fontsize=9.0, color=TINTA_2, va="top")

    # --- q̂ del paso 1
    ax = fig.add_axes([0.06, 0.135, 0.17, 0.17])
    nombres = list(EJEMPLO_Q_PASO1)
    vals = [EJEMPLO_Q_PASO1[n] for n in nombres]
    mejor = int(np.argmax(vals))
    ax.barh(range(6), vals, color=[AZUL if k == mejor else AZULES[1] for k in range(6)], height=0.65)
    for k, v in enumerate(vals):
        ax.text(v + (3 if v >= 0 else -3), k, num(v), va="center", ha="left" if v >= 0 else "right", fontsize=8.5,
                color=TINTA)
    ax.set_yticks(range(6), nombres, fontsize=8.8)
    ax.invert_yaxis()
    ax.axvline(0, color=EJE, lw=1)
    ax.set_xlim(-130, 95)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Paso 1: lo que dice la red, q̂(s, ·)\n→ la mayor es «arriba»", fontsize=10)

    # --- memoria
    ax = fig.add_axes([0.30, 0.115, 0.68, 0.215])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.97, "La memoria (experience replay): cada paso se apunta como una fila (s, a, r, s', fin)",
            fontsize=10.5, fontweight="bold", color=TINTA, va="top")
    filas_mem = [("…", "filas de episodios anteriores …", None)]
    for i, f in enumerate(filas):
        s2 = "— (terminó)" if f["fin"] else f"y = {num(f['y2'], 2)}, faltan {f['faltan2']}"
        filas_mem.append((f"fila {miles(EJEMPLO_FILA + i)}",
                          f"s: y = {num(f['y'], 2)}, faltan {f['faltan']}  |  a: {f['accion']}  |  "
                          f"r: {num(f['r'], signo=f['r'] != 0)}  |  s': {s2}  |  fin: {'sí' if f['fin'] else 'no'}", i))
    filas_mem.append(("…", "aquí seguirán las filas de los episodios siguientes …", None))
    h = 0.098
    for k, (idx, texto, i) in enumerate(filas_mem):
        y = 0.80 - k * h
        fc = naranja_claro if i is not None else gris
        ax.add_patch(Rectangle((0.0, y - h / 2 + 0.006), 0.66, h - 0.012, fc=fc, ec="white", lw=1))
        ax.text(0.008, y, idx, fontsize=8.4, va="center", color=NARANJA if i is not None else TINTA_SUAVE)
        ax.text(0.095, y, texto, fontsize=8.4, va="center", color=TINTA if i is not None else TINTA_SUAVE)
    ax.text(0.68, 0.80,
            "• Caben las últimas 100.000 filas. Cuando se llena,\n  la fila nueva sustituye a la más antigua.\n\n"
            "• Las filas no se usan ahora, en orden: la red aprende\n  sacando 128 filas AL AZAR de toda la memoria\n"
            "  (figura 2/2). Así cada fila se repasa unas 32 veces\n  y se mezclan episodios distintos.\n\n"
            "• En la memoria se guarda lo que pasó DE VERDAD,\n  también los pasos al azar como el 2.",
            fontsize=9.2, color=TINTA_2, va="top")

    # --- línea de tiempo del entrenamiento
    ax = fig.add_axes([0.06, 0.03, 0.40, 0.07])
    pasos = np.array([0, 40_000, 400_000])
    ax.plot(pasos / 1000, [1.0, 0.02, 0.02], color=NARANJA, lw=2.2)
    ax.axvspan(0, 5, color=gris, zorder=0)
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.02, 1], ["0,02", "1"], fontsize=8)
    ax.set_xticks([0, 40, 100, 200, 300, 400], ["0", "40k", "100k", "200k", "300k", "400k"], fontsize=8)
    ax.set_xlabel("pasos del entrenamiento", fontsize=8.5)
    ax.set_ylabel("ε", fontsize=10, rotation=0, labelpad=8)
    ax.text(45, 0.55, "ε (probabilidad de acción al azar): de 1 a 0,02 en los primeros 40.000 pasos;\n"
            "los primeros 5.000 (gris) son todo al azar y la red aún no aprende (solo llena la memoria)",
            fontsize=8.5, color=TINTA_2, va="center")
    ax = fig.add_axes([0.52, 0.015, 0.46, 0.09])
    ax.axis("off")
    ax.text(0, 1.0, "Lo que pasa además, mientras se juega:", fontsize=9.8, fontweight="bold", color=TINTA, va="top")
    ax.text(0, 0.72,
            "• cada 4 pasos: la red APRENDE con 128 filas al azar de la memoria  →  figura 2/2\n"
            "• cada 2.000 pasos: se copia la red Q en la red objetivo  →  figura 2/2\n"
            "• cada 10.000 pasos: examen sin azar en 100 salidas fijas; si es el mejor hasta ahora, se guarda",
            fontsize=9.2, color=TINTA_2, va="top")
    guarda(fig, SALIDA, "12_entrenamiento_jugar.png")


def figura_aprender():
    filas = episodio_ejemplo()
    gamma = 0.99
    azul_claro, naranja_claro, gris, verde_claro = "#e6f0fc", "#fdebe3", "#f3f2ee", "#e3f4e5"
    fig = plt.figure(figsize=(17, 11.5))
    fig.suptitle("Entrenamiento (2/2) · APRENDER: cómo se corrige la red con la memoria (cada 4 pasos)",
                 fontsize=15, fontweight="bold", y=0.985)

    # --- 1: sacar 128 filas al azar
    ax = fig.add_axes([0.01, 0.43, 0.22, 0.52])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    circulo(ax, 0.05, 0.965, "1", AZUL)
    ax.text(0.11, 0.965, "Sacar 128 filas AL AZAR\nde la memoria (100.000 filas)", fontsize=10.5, fontweight="bold",
            va="center", color=TINTA)
    rng = np.random.default_rng(3)
    n_vis = 22
    elegidas = set(rng.choice(n_vis, 7, replace=False).tolist()) | {9, 14}
    for k in range(n_vis):
        y = 0.88 - k * 0.036
        es = k in elegidas
        etiqueta = {9: f"fila {miles(EJEMPLO_FILA + 2)}  → ejemplo A", 14: f"fila {miles(EJEMPLO_FILA + 5)}  → ejemplo B"}
        ax.add_patch(Rectangle((0.08, y - 0.015), 0.42, 0.03, fc=naranja_claro if es else gris,
                               ec=NARANJA if es else "white", lw=1.2 if es else 0.8))
        if k in etiqueta:
            ax.text(0.52, y, etiqueta[k], fontsize=8.8, va="center", color=NARANJA, fontweight="bold")
        elif es:
            ax.text(0.52, y, "elegida", fontsize=8, va="center", color=NARANJA)
    ax.text(0.08, 0.06, "Son filas de cualquier momento y episodio\n(no las últimas). Cada fila se calcula\n"
            "por separado (pasos 2 a 4) y luego\nse juntan las 128 (paso 5).", fontsize=9, color=TINTA_2, va="center")

    # --- 2 y 3: ejemplos A y B
    ax = fig.add_axes([0.25, 0.43, 0.74, 0.52])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    circulo(ax, 0.015, 0.965, "2", AZUL)
    ax.text(0.04, 0.965, "Para cada fila, calcular el OBJETIVO y:  lo que pasó de verdad (3 recompensas de la memoria)"
            "  +  lo que estima la red objetivo para después", fontsize=10.5, fontweight="bold", va="center",
            color=TINTA)
    # ejemplo A
    a = filas[2:5]
    s4 = filas[4]["y2"]
    q_obj = EJEMPLO_Q_OBJ_S4
    max_q = max(q_obj.values())
    y_a = a[0]["r"] + gamma * a[1]["r"] + gamma**2 * a[2]["r"] + gamma**3 * max_q
    q_a = 60.0
    ax.add_patch(FancyBboxPatch((0.005, 0.05), 0.58, 0.86, boxstyle="round,pad=0.005,rounding_size=0.015",
                                fc="white", ec=EJE, lw=1.2))
    ax.text(0.015, 0.875, f"Ejemplo A · fila {miles(EJEMPLO_FILA + 2)}  (paso 3 del episodio)", fontsize=10.5,
            fontweight="bold", color=NARANJA, va="center")
    ax.text(0.015, 0.815, f"s: y = {num(a[0]['y'], 2)}, faltan {a[0]['faltan']}      a: arriba      "
            "¿cuánto vale de verdad hacer «arriba» aquí?", fontsize=9.6, color=TINTA, va="center")
    # cadena de pasos
    xs = [0.03, 0.17, 0.31, 0.45]
    etiquetas_s = [f"s\ny = {num(a[0]['y'], 2)}", f"y = {num(a[1]['y'], 2)}", f"y = {num(a[2]['y'], 2)}",
                   f"s₄\ny = {num(s4, 2)}\n(en zona)"]
    for k, (x, t) in enumerate(zip(xs, etiquetas_s)):
        caja(ax, x, 0.60, 0.095, 0.13, t, fc=verde_claro if k == 3 else gris, fontsize=8.8)
    for k in range(3):
        flecha(ax, (xs[k] + 0.095, 0.665), (xs[k + 1], 0.665), color=AZUL, lw=1.6)
        ax.text((xs[k] + 0.095 + xs[k + 1]) / 2, 0.70, f"↑   r{'₁₂₃'[k]} = {num(a[k]['r'])}", ha="center",
                fontsize=9.2, color=AZUL, fontweight="bold")
    ax.text(0.03, 0.545, "Lo que pasó de verdad: las filas siguientes de la memoria (pasos 3, 4 y 5 del episodio)",
            fontsize=8.8, color=TINTA_2)
    ax.annotate("", xy=(0.497, 0.60), xytext=(0.497, 0.50),
                arrowprops=dict(arrowstyle="<|-", color=TINTA_SUAVE, lw=1.3))
    txt_q = "  ·  ".join(f"{n} {v}" for n, v in q_obj.items())
    ax.text(0.03, 0.455, f"Lo que falta lo ESTIMA la red objetivo en s₄:\n{txt_q}\n"
            f"→ max = {max_q} (soltar): la mejor acción desde s₄ (suponemos que a partir de ahí juega bien).",
            fontsize=8.8, color=TINTA_2, va="center")
    ax.text(0.015, 0.33,
            f"y  =  r₁ + 0,99·r₂ + 0,99²·r₃ + 0,99³·max q̂ₒᵦⱼ(s₄)\n"
            f"    =  0 + 0,99·0 + 0,98·0 + 0,97·{max_q}  =  {num(y_a, 1)}",
            fontsize=10.8, color=TINTA, va="center", fontweight="bold")
    caja(ax, 0.02, 0.08, 0.55, 0.15,
         f"       Comparar con lo que dice AHORA la red Q:  q̂(s, arriba) = {num(q_a)}\n"
         f"       error = y − q̂ = {num(y_a, 1)} − {num(q_a)} = {num(y_a - q_a, 1)}  →  se queda corta: hay que subir ese valor",
         fc=azul_claro, ec=AZUL, fontsize=9.4, ha="left")
    circulo(ax, 0.045, 0.155, "3", AZUL)
    # ejemplo B
    b = filas[5]
    q_b = 40.0
    ax.add_patch(FancyBboxPatch((0.605, 0.05), 0.385, 0.86, boxstyle="round,pad=0.005,rounding_size=0.015",
                                fc="white", ec=EJE, lw=1.2))
    ax.text(0.64, 0.875, f"Ejemplo B · fila {miles(EJEMPLO_FILA + 5)}  (paso 6)", fontsize=10.5,
            fontweight="bold", color=NARANJA, va="center")
    ax.text(0.64, 0.815, f"s: y = {num(b['y'], 2)}, en la zona      a: soltar", fontsize=9.6, color=TINTA,
            va="center")
    caja(ax, 0.65, 0.60, 0.095, 0.13, f"s\ny = {num(b['y'], 2)}\n(en zona)", fc=verde_claro, fontsize=8.8)
    caja(ax, 0.84, 0.60, 0.13, 0.13, "FIN\n(entregó)", fc="#d6f0d6", ec="#0ca30c", fontsize=9.2, weight="bold")
    flecha(ax, (0.745, 0.665), (0.84, 0.665), color="#0ca30c", lw=1.6)
    ax.text(0.7925, 0.70, f"r₁ = {num(b['r'], signo=True)}", ha="center", fontsize=9.2, color="#0ca30c",
            fontweight="bold")
    ax.text(0.64, 0.46, "El episodio terminó en este paso: no hay\n«después», así que no se usa la red objetivo\n"
            "(no hay r₂, r₃ ni max).", fontsize=8.8, color=TINTA_2, va="center")
    ax.text(0.64, 0.33, f"y  =  r₁  =  {num(b['r'])}", fontsize=10.8, color=TINTA, va="center", fontweight="bold")
    caja(ax, 0.62, 0.08, 0.355, 0.15,
         f"       La red Q dice ahora: q̂(s, soltar) = {num(q_b)}\n       error = {num(b['r'])} − {num(q_b)} = "
         f"{num(b['r'] - q_b)}  →  hay que subirlo",
         fc=azul_claro, ec=AZUL, fontsize=9.4, ha="left")
    circulo(ax, 0.645, 0.155, "3", AZUL)

    # --- Huber
    ax = fig.add_axes([0.05, 0.08, 0.24, 0.26])
    e = np.linspace(-40, 40, 400)
    huber = np.where(np.abs(e) <= 1, 0.5 * e**2, np.abs(e) - 0.5)
    ax.plot(e, 0.5 * e**2, color=TINTA_SUAVE, lw=1.6, ls="--", label="cuadrática  ½·error²")
    ax.plot(e, huber, color=AZUL, lw=2.4, label="Huber (la que se usa)")
    ea = y_a - q_a
    ha_ = abs(ea) - 0.5
    ax.scatter([ea], [ha_], color=NARANJA, zorder=5, s=40)
    ax.annotate(f"ejemplo A: error {num(ea, 1)}\nHuber = {num(ha_, 1)}\n(cuadrática: {num(0.5 * ea**2)})",
                (ea, ha_), xytext=(4, 120), fontsize=8.6, color=TINTA,
                arrowprops=dict(arrowstyle="-", color=NARANJA, lw=1))
    ax.set_ylim(0, 300)
    ax.set_xlim(-40, 40)
    ax.set_xlabel("error = y − q̂(s, a)")
    ax.set_ylabel("pérdida")
    ax.legend(fontsize=8.4, loc="upper left")
    ax.grid(alpha=0.6)
    ax.set_title("      Medir el error: pérdida de Huber", fontsize=10.5, loc="left")
    circulo_ejes(ax, 0.02, 1.045, "4", AZUL)
    ax.text(0.0, -0.22, "Con errores pequeños (|error| < 1) es como el error cuadrático;\n"
            "con errores grandes crece en línea recta. Así un objetivo raro\nno provoca un cambio enorme en la red.",
            transform=ax.transAxes, fontsize=8.8, color=TINTA_2, va="top")

    # --- 5 y 6: Adam y red objetivo
    ax = fig.add_axes([0.33, 0.02, 0.33, 0.37])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    caja(ax, 0.0, 0.53, 1.0, 0.42,
         "       Corregir la red (un paso de Adam)\n\n"
         "• Se hace la media de la pérdida de las 128 filas.\n"
         "• El gradiente dice cómo mover cada uno de los 19.590 pesos\n   para que esa media baje (recortado a norma 10).\n"
         "• Adam mueve los pesos UN POCO (tasa de aprendizaje 0,0005).\n"
         "  Ej. A: q̂(s, arriba) pasa de 60 a ≈ 60,4 (ilustrativo), no a 92,2.\n"
         "• Se repite cada 4 pasos: 100.000 correcciones en total.",
         fc=azul_claro, ec=AZUL, fontsize=9.3, ha="left")
    caja(ax, 0.0, 0.03, 1.0, 0.42,
         "       ¿Por qué una «red objetivo» aparte?\n\n"
         "• El max de q̂(s₄) lo calcula una COPIA congelada de la red Q.\n"
         "• Cada 2.000 pasos se vuelve a copiar la red Q en ella.\n"
         "• Si lo calculara la misma red que se corrige, al subir q̂(s, arriba)\n"
         "  también cambiaría el objetivo: perseguiría algo que se mueve.",
         fc=gris, ec=TINTA_SUAVE, fontsize=9.3, ha="left")
    circulo(ax, 0.035, 0.885, "5", AZUL)
    circulo(ax, 0.035, 0.385, "6", AZUL)

    # --- 7: por qué 3 pasos (propagación idealizada)
    ax = fig.add_axes([0.70, 0.10, 0.285, 0.27])
    k_max, rondas = 12, 4

    def propaga(n):
        v = np.zeros(k_max + 1)  # v[k]: valor a k pasos de terminar (k = 1: soltar)
        filas_v = []
        for _ in range(rondas):
            nuevo = v.copy()
            for k in range(1, k_max + 1):
                nuevo[k] = gamma ** (k - 1) * 101 if k <= n else gamma**n * v[k - n]
            v = nuevo
            filas_v.append(v[1:].copy())
        return np.array(filas_v)

    datos = np.vstack([propaga(1), np.full((1, k_max), np.nan), propaga(3)])
    ax.imshow(np.ma.masked_invalid(datos), cmap=RAMPA_AZUL, vmin=0, vmax=110, aspect="auto")
    for i in range(datos.shape[0]):
        for j in range(k_max):
            if np.isfinite(datos[i, j]):
                v = datos[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.4,
                        color="white" if v > 60 else TINTA_2)
    ax.set_xticks(range(k_max), [str(k) for k in range(1, k_max + 1)], fontsize=8)
    ax.set_yticks([0, 1, 2, 3, 5, 6, 7, 8], [f"ronda {r}" for r in range(1, 5)] * 2, fontsize=8)
    ax.set_xlabel("pasos que faltan para entregar")
    ax.text(-0.6, -0.75, "1 paso real (Q-learning básico)", fontsize=8.8, color=TINTA, fontweight="bold")
    ax.text(-0.6, 4.3, "3 pasos reales (lo que usamos)", fontsize=8.8, color=TINTA, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("      Por qué 3 pasos: el +101 de entregar viaja hacia atrás", fontsize=10.5, loc="left", pad=16)
    circulo_ejes(ax, 0.015, 1.115, "7", AZUL)
    ax.text(0.0, -0.22, "Valor aprendido en cada casilla tras cada ronda de correcciones (idealizado: en cada ronda\n"
            "cada estado se corrige una vez). Con 1 paso, la información avanza 1 casilla por ronda;\n"
            "con 3 pasos, 3 casillas. Es la idea de las trazas de elegibilidad.",
            transform=ax.transAxes, fontsize=8.6, color=TINTA_2, va="top")
    guarda(fig, SALIDA, "13_entrenamiento_aprender.png")


FIGURAS = {
    "01": figura_entorno,
    "02": figura_variables,
    "03": figura_recompensa,
    "04": lambda: figura_red(config_final()),
    "05": lambda: figura_bucle(config_final()),
    "06": figura_curriculo,
    "07": figura_entrenamiento,
    "08": figura_experimentos,
    "09": figura_politica,
    "10": figura_trayectorias,
    "11": figura_evaluacion,
    "12": figura_jugar,
    "13": figura_aprender,
    "video": video,
}


def main():
    parser = argparse.ArgumentParser(description="Figuras del entorno 2.")
    parser.add_argument("--solo", nargs="+", default=None, help="Claves de figura, p. ej. 03 08 video.")
    args = parser.parse_args()
    for clave, f in FIGURAS.items():
        if args.solo is None or clave in args.solo:
            f()


if __name__ == "__main__":
    main()
