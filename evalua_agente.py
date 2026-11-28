"""Evalúa un agente guardado con su política greedy.

* ``.npz``: agente lineal de tile coding guardado con ``main.py --guarda``
  (entorno 1).
* ``.zip``: DQN guardada por ``entrena_dqn.py`` (entornos 2 y 3); el entorno y
  la representación se leen de su ``config.json``.

Lo evalúa en posiciones aleatorias del entorno en el que se entrenó:

    python evalua_agente.py agentes/e1_sarsa.npz
    python evalua_agente.py resultados/entorno2/potencial_ingenieria/semilla_0/mejor_modelo.zip
    python evalua_agente.py <fichero> --n 1000 --seed 2026     # posiciones de test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluacion import SEMILLA_VALIDACION, evalua, posiciones_aleatorias


def carga(fichero):
    """Devuelve ``(agente, entorno, descripción)`` según la extensión."""
    ruta = Path(fichero)
    if ruta.suffix == ".zip":
        from agente_dqn import AgenteDQN

        config = json.loads((ruta.parent / "config.json").read_text())
        agente = AgenteDQN.carga(ruta)
        descripcion = (
            f"DQN · recompensa {config['recompensa']} · variables {config['representacion']} · "
            f"semilla {config['seed']} · {config['pasos']} pasos"
        )
        return agente, int(config["entorno"]), descripcion

    from agente import AgenteLineal

    agente = AgenteLineal.carga(ruta)
    with np.load(ruta, allow_pickle=False) as datos:
        metadatos = {k: datos[k].item() for k in datos.files if k not in ("w", "n_tiles", "num_tilings")}
    return agente, int(metadatos.get("entorno", 1)), f"{agente.coder} · {metadatos}"


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa un agente guardado con su política greedy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("fichero", help="Agente guardado (.npz lineal o .zip DQN)")
    parser.add_argument("--n", type=int, default=100, help="Número de posiciones.")
    parser.add_argument("--seed", type=int, default=SEMILLA_VALIDACION)
    args = parser.parse_args()

    agente, entorno, descripcion = carga(args.fichero)
    print(f"{args.fichero}\n  {descripcion}")
    resultado = evalua(
        agente, posiciones_aleatorias(args.n, seed=args.seed), entorno=entorno, seed=args.seed
    )
    finales = dict(zip(*np.unique(resultado["final"], return_counts=True)))
    print(
        f"Entorno {entorno}: éxito en {resultado['exitos']} de {args.n} "
        f"({resultado['tasa_exito']:.1%}) · choques {resultado['tasa_choque']:.1%} · "
        f"pasos medios de los éxitos {resultado['pasos_medios']:.2f}"
    )
    print(f"Finales: { {str(k): int(v) for k, v in finales.items()} }")


if __name__ == "__main__":
    main()
