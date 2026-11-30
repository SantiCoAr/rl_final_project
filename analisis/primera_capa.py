"""¿A qué variables "escucha" la primera capa de la red Q, en el E2 y en el E3?

Las 17 variables son las *entradas*; la primera capa tiene 128 neuronas. Para
cada variable i se mide cuánto mueve a las neuronas de la primera capa que
están activas:

    c_i = media sobre estados de  sum_j 1[z_j > 0] · |W1[j, i] · x_i|,   z = W1 x + b1

(la contribución de la variable a las preactivaciones de las neuronas que
pasan la ReLU). Se compara en reparto (% del total de cada red) para que no
influya la escala global de los pesos. Los estados son los mismos para las
tres redes: salidas del E3 sin objeto cogido (la fase de ir a por él, donde
está la diferencia entre E2 y E3), con los objetos sorteados.

Además, para el modelo afinado, cuánto ha cambiado la columna de pesos de
cada variable durante el afinado: ||W1_E3[:, i] - W1_E2[:, i]|| / ||W1_E2[:, i]||.

    python analisis/primera_capa.py      # tabla en pantalla + analisis/primera_capa.png
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import torch as th

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "figuras"))
warnings.filterwarnings("ignore")

from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from agente_dqn import AgenteDQN  # noqa: E402
from env import ENTORNOS, WarehouseEnv  # noqa: E402
from estilo import RAMPA_AZUL, TINTA, TINTA_2, TINTA_SUAVE, plt  # noqa: E402
from variables import NOMBRES_VARIABLES, caracteristicas  # noqa: E402

MODELOS = {
    "E2 (modelo de partida)": "resultados/entorno2/final/semilla_1/mejor_modelo.zip",
    "E3 afinado (s1)": "resultados/entorno3/afinado/semilla_1/mejor_modelo.zip",
    "E3 desde cero (s1)": "resultados/entorno3/desde_cero/semilla_1/mejor_modelo.zip",
}
E2, AFINADO = "E2 (modelo de partida)", "E3 afinado (s1)"

# Orden de la figura: horizontal, vertical, zona, fase y reglas, sensores
GRUPOS = [
    ("Horizontal", ["x", "dx_obj1", "dx_obj2", "dx_obj3"]),
    ("Vertical", ["y", "dy_obj1", "dy_obj2", "dy_obj3"]),
    ("Zona", ["dx_zona", "dy_zona"]),
    ("Fase y reglas", ["lleva_objeto", "puede_coger", "en_zona"]),
    ("Sensores", ["libre_arriba", "libre_abajo", "libre_izquierda", "libre_derecha"]),
]
ORDEN = [v for _, vs in GRUPOS for v in vs]
ETIQUETA = {
    "x": "$x$", "y": "$y$", "lleva_objeto": "lleva", "puede_coger": "puede\ncoger", "en_zona": "en\nzona",
    **{f"d{e}_obj{k}": f"$d{e}_{{obj{k}}}$" for e in "xy" for k in (1, 2, 3)},
    "dx_zona": "$dx_{zona}$", "dy_zona": "$dy_{zona}$",
    "libre_arriba": "libre\n↑", "libre_abajo": "libre\n↓", "libre_izquierda": "libre\n←", "libre_derecha": "libre\n→",
}
NARANJAS = LinearSegmentedColormap.from_list("naranjas", ["#fde3d6", "#f6b294", "#eb6834", "#b8461c", "#7d2d0f"])
DIVERGENTE = LinearSegmentedColormap.from_list(
    "rojo_azul", ["#b8302f", "#e34948", "#f2a3a2", "#f0efec", "#9ec5f4", "#2a78d6", "#184f95"]
)


def estados_e3(n=3000, seed=7):
    env = WarehouseEnv(**ENTORNOS[3], recompensa=lambda *a: 0.0)
    env.reset(seed=seed)
    return np.array([caracteristicas(env.reset()[0]) for _ in range(n)], dtype=np.float32)


def primera_capa(ruta):
    capa = AgenteDQN.carga(RAIZ / ruta).modelo.q_net.q_net[0]
    return capa.weight.detach().numpy(), capa.bias.detach().numpy()


def contribucion(W, b, X):
    """c_i: contribución media de cada variable a las neuronas activas de la primera capa."""
    activa = (X @ W.T + b) > 0  # (estados, 128)
    return np.einsum("sj,ji,si->i", activa, np.abs(W), np.abs(X)) / len(X)


def main():
    X = estados_e3()
    capas = {nombre: primera_capa(ruta) for nombre, ruta in MODELOS.items()}
    reparto = {}
    for nombre, (W, b) in capas.items():
        c = contribucion(W, b, X)
        reparto[nombre] = 100 * c / c.sum()
    idx = [NOMBRES_VARIABLES.index(v) for v in ORDEN]
    delta = reparto[AFINADO] - reparto[E2]
    W2, WA = capas[E2][0], capas[AFINADO][0]
    cambio = 100 * np.linalg.norm(WA - W2, axis=0) / np.linalg.norm(W2, axis=0)

    print(f"{'variable':16s}{'E2 %':>8s}{'E3 afin %':>11s}{'E3 cero %':>11s}{'Δ afin−E2':>11s}{'cambio W':>10s}")
    for v in ORDEN:
        i = NOMBRES_VARIABLES.index(v)
        print(f"{v:16s}{reparto[E2][i]:8.1f}{reparto[AFINADO][i]:11.1f}{reparto['E3 desde cero (s1)'][i]:11.1f}"
              f"{delta[i]:+11.1f}{cambio[i]:9.0f}%")
    print("\nPor grupos (% del total):")
    for g, vs in GRUPOS:
        ii = [NOMBRES_VARIABLES.index(v) for v in vs]
        print(f"  {g:14s}" + "".join(f"{reparto[m][ii].sum():9.1f}" for m in MODELOS))

    # ---------------------------------------------------------------- figura
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(14, 7.6), gridspec_kw={"height_ratios": [3, 1.15, 1.15], "hspace": 0.62}
    )
    M = np.array([reparto[m][idx] for m in MODELOS])
    im1 = ax1.imshow(M, cmap=RAMPA_AZUL, aspect="auto", vmin=0, vmax=M.max())
    for (r, c), val in np.ndenumerate(M):
        ax1.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=9,
                 color="white" if val > 0.55 * M.max() else TINTA)
    ax1.set_yticks(range(len(MODELOS)), list(MODELOS), color=TINTA_2)
    ax1.set_title("Reparto de la primera capa entre las 17 variables (% de la contribución a las neuronas activas)",
                  loc="left", pad=28)
    D = delta[idx][None, :]
    lim = np.abs(D).max()
    im2 = ax2.imshow(D, cmap=DIVERGENTE, aspect="auto", vmin=-lim, vmax=lim)
    for c, val in enumerate(D[0]):
        ax2.text(c, 0, f"{val:+.1f}", ha="center", va="center", fontsize=9,
                 color="white" if abs(val) > 0.6 * lim else TINTA)
    ax2.set_yticks([0], ["E3 afinado − E2"], color=TINTA_2)
    ax2.set_title("Cambio con el afinado (puntos porcentuales): azul = la red la usa más, rojo = menos", loc="left")

    C = cambio[idx][None, :]
    im3 = ax3.imshow(C, cmap=NARANJAS, aspect="auto", vmin=0, vmax=C.max())
    for c, val in enumerate(C[0]):
        ax3.text(c, 0, f"{val:.0f} %", ha="center", va="center", fontsize=9,
                 color="white" if val > 0.55 * C.max() else TINTA)
    ax3.set_yticks([0], ["$\\|\\Delta W_{:,i}\\| \\,/\\, \\|W^{E2}_{:,i}\\|$"], color=TINTA_2)
    ax3.set_title("Cuánto han cambiado los pesos de cada variable al afinar (sobre su tamaño en el E2)", loc="left")

    limites = np.cumsum([len(vs) for _, vs in GRUPOS])[:-1] - 0.5
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(range(len(ORDEN)), [ETIQUETA[v] for v in ORDEN], fontsize=9, color=TINTA)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for x in limites:
            ax.axvline(x, color="white", lw=4)
    inicio = 0
    for g, vs in GRUPOS:
        ax1.text(inicio + (len(vs) - 1) / 2, -0.75, g, ha="center", va="bottom", fontsize=9.5,
                 color=TINTA_SUAVE, fontweight="bold")
        inicio += len(vs)
    for im, ax, etiqueta in ((im1, ax1, "% del total"), (im2, ax2, "p.p."), (im3, ax3, "% de cambio")):
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=TINTA_SUAVE, labelsize=8, length=0)
        cb.set_label(etiqueta, color=TINTA_SUAVE, fontsize=8)
    fig.text(0.01, -0.03,
             "Mismos 3000 estados para las tres redes: salidas del E3 sin objeto cogido, objetos sorteados. "
             "«lleva», «puede coger» y «en zona» valen 0 en casi todos\nesos estados, así que su contribución "
             "sale ≈ 0 por construcción (no porque la red las ignore).", fontsize=8.5, color=TINTA_SUAVE)
    ruta = Path(__file__).with_suffix(".png")
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    print(f"\nFigura: {ruta.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
