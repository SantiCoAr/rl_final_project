"""Evalúa un agente lineal guardado con ``main.py --guarda``.

Carga el ``.npz`` (pesos y diseño del tile coding) y lo evalúa con su política
greedy en posiciones aleatorias del entorno en el que se entrenó:

    python evalua_agente.py agentes/e1_sarsa.npz
    python evalua_agente.py agentes/e1_sarsa.npz --n 1000 --seed 5
"""

from __future__ import annotations

import argparse

import numpy as np

from agente import AgenteLineal
from evaluacion import SEMILLA_VALIDACION, evalua, posiciones_aleatorias


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa un agente guardado con su política greedy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("fichero", help="Fichero .npz guardado con main.py --guarda")
    parser.add_argument("--n", type=int, default=100, help="Número de posiciones.")
    parser.add_argument("--seed", type=int, default=SEMILLA_VALIDACION)
    args = parser.parse_args()

    agente = AgenteLineal.carga(args.fichero)
    with np.load(args.fichero, allow_pickle=False) as datos:
        metadatos = {
            k: datos[k].item()
            for k in datos.files
            if k not in ("w", "n_tiles", "num_tilings")
        }
    print(f"{args.fichero}: {agente.coder}")
    print(f"Metadatos: {metadatos}")

    entorno = int(metadatos.get("entorno", 1))
    resultado = evalua(
        agente, posiciones_aleatorias(args.n, seed=args.seed), entorno=entorno
    )
    finales = dict(zip(*np.unique(resultado["final"], return_counts=True)))
    print(
        f"Entorno {entorno}: éxito en {resultado['exitos']} de {args.n} "
        f"({resultado['tasa_exito']:.1%}) · pasos medios de los éxitos "
        f"{resultado['pasos_medios']:.2f}"
    )
    print(f"Finales: {finales}")


if __name__ == "__main__":
    main()
