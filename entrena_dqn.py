"""Entrena una DQN (stable-baselines3) en el almacén y guarda todo lo necesario.

    python entrena_dqn.py --entorno 2 --seed 0 --salida resultados/entorno2/final/semilla_0

Por defecto usa la configuración final del entorno 2 (recompensa "progreso",
17 variables, 50 % de inicios con objeto, ``agente_dqn.HIPERPARAMETROS``,
400 000 pasos). Opciones para los experimentos de diseño:

    --recompensa progreso|dispersa|potencial|premio_coger   (recompensa.VARIANTES_2)
    --representacion ingenieria|cruda                       (variables.REPRESENTACIONES)
    --inicio_con_objeto 0                                    (sin currículo)

y para cambiar hiperparámetros sin tocar ``agente_dqn.HIPERPARAMETROS``:
``--lr``, ``--lr_final``, ``--n_steps``, ``--gamma``, ``--red 128 128``,
``--exploracion``, ``--eps_inicial``, ``--eps_final``, ``--target``, ``--doble``...

Entorno 3 (los objetos cambian de sitio en cada episodio): la misma
configuración con ``--entorno 3``. Para afinar el modelo del entorno 2 en vez
de empezar de cero:

    python entrena_dqn.py --entorno 3 --desde resultados/entorno2/final/semilla_1/mejor_modelo.zip \\
        --eps_inicial 0.2 --salida resultados/entorno3/afinado/semilla_0

``--desde`` copia los pesos de la red (misma entrada de 17 variables, mismas 6
acciones). ``--eps_inicial`` baja la exploración inicial, porque la política
de partida ya es razonable: con epsilon = 1 se tiraría el principio del
entrenamiento en acciones al azar.

En la carpeta de salida quedan:

* ``config.json``: argumentos, hiperparámetros, versiones y duración;
* ``historial.npz``: episodios de entrenamiento y validaciones periódicas
  (lo leen los scripts de figuras);
* ``mejor_modelo.zip``: el modelo con mejor validación (el que se evalúa);
* ``modelo_final.zip``: el modelo al terminar (no se sube al repositorio).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import gymnasium
import numpy as np
import stable_baselines3
import torch as th
from stable_baselines3 import DQN

from agente_dqn import (
    DOBLE,
    HIPERPARAMETROS,
    INICIO_CON_OBJETO,
    MAX_PASOS_ENTRENAMIENTO,
    RegistroEntrenamiento,
    crea_dqn,
    crea_entorno,
)
from recompensa import VARIANTES_2
from variables import REPRESENTACIONES

# El entorno 3 usa las mismas recompensas que el 2: el potencial lee la
# posición de los objetos de la observación, así que vale igual cuando cambian.
VARIANTES_RECOMPENSA = {2: VARIANTES_2, 3: VARIANTES_2}


def copia_pesos(modelo, ruta):
    """Copia en ``modelo`` los pesos de la red de una DQN ya entrenada (``.zip``).

    Copia la red Q y la red objetivo. El resto es de esta ejecución: los
    hiperparámetros, el buffer de experiencia (empieza vacío: no se guarda en
    el ``.zip``) y el estado de Adam (empieza de cero).
    """
    previo = DQN.load(ruta, device="cpu")
    if previo.observation_space.shape != modelo.observation_space.shape:
        raise SystemExit(
            f"{ruta} espera {previo.observation_space.shape[0]} variables de entrada y este "
            f"entrenamiento usa {modelo.observation_space.shape[0]}: revisa --representacion"
        )
    modelo.policy.load_state_dict(previo.policy.state_dict())


class TasaLineal:
    """Tasa de aprendizaje que baja linealmente de ``inicial`` a ``final``.

    stable-baselines3 la llama con la fracción de entrenamiento que queda
    (1 al principio, 0 al final).
    """

    def __init__(self, inicial, final):
        self.inicial, self.final = float(inicial), float(final)

    def __call__(self, queda):
        return self.final + (self.inicial - self.final) * queda

    def __repr__(self):
        return f"lineal {self.inicial:g} -> {self.final:g}"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Entrena una DQN en el almacén.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--entorno", type=int, choices=sorted(VARIANTES_RECOMPENSA), default=2)
    parser.add_argument("--pasos", type=int, default=400_000, help="Pasos de entorno.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--recompensa", default="progreso", help="Variante de recompensa.")
    parser.add_argument("--representacion", choices=sorted(REPRESENTACIONES), default="ingenieria")
    parser.add_argument("--max_pasos", type=int, default=MAX_PASOS_ENTRENAMIENTO)
    parser.add_argument("--evalua_cada", type=int, default=10_000)
    parser.add_argument("--inicio_con_objeto", type=float, default=INICIO_CON_OBJETO,
                        help="Fracción de episodios de entrenamiento que empiezan con un objeto cogido.")
    parser.add_argument("--salida", required=True, help="Carpeta de resultados.")
    parser.add_argument("--desde", default=None,
                        help="DQN entrenada (.zip) cuyos pesos son el punto de partida (afinar).")
    # Hiperparámetros (None = los de agente_dqn.HIPERPARAMETROS)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr_final", type=float, default=None,
                        help="Si se da, la tasa de aprendizaje baja linealmente de --lr a esta.")
    parser.add_argument("--n_steps", type=int, default=None)
    parser.add_argument("--red", type=int, nargs="+", default=None)
    parser.add_argument("--exploracion", type=float, default=None, help="exploration_fraction")
    parser.add_argument("--eps_inicial", type=float, default=None, help="exploration_initial_eps")
    parser.add_argument("--eps_final", type=float, default=None, help="exploration_final_eps")
    parser.add_argument("--buffer", type=int, default=None)
    parser.add_argument("--target", type=int, default=None, help="target_update_interval")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None,
                        help="Descuento; cambia también el γ del shaping (deben coincidir).")
    parser.add_argument("--doble", action=argparse.BooleanOptionalAction, default=None,
                        help="Double DQN (por defecto, el valor de agente_dqn.DOBLE)")
    return parser


def cambios_de(args):
    cambios = {}
    for arg, clave in (
        ("lr", "learning_rate"),
        ("n_steps", "n_steps"),
        ("exploracion", "exploration_fraction"),
        ("eps_inicial", "exploration_initial_eps"),
        ("eps_final", "exploration_final_eps"),
        ("buffer", "buffer_size"),
        ("target", "target_update_interval"),
        ("batch", "batch_size"),
        ("gamma", "gamma"),
    ):
        if getattr(args, arg) is not None:
            cambios[clave] = getattr(args, arg)
    if args.red is not None:
        cambios["policy_kwargs"] = {"net_arch": list(args.red)}
    if args.lr_final is not None:
        inicial = cambios.get("learning_rate", HIPERPARAMETROS["learning_rate"])
        cambios["learning_rate"] = TasaLineal(inicial, args.lr_final)
    return cambios


def main():
    args = build_parser().parse_args()
    variantes = VARIANTES_RECOMPENSA[args.entorno]
    if args.recompensa not in variantes:
        raise SystemExit(f"--recompensa debe ser una de {sorted(variantes)}")
    th.set_num_threads(1)  # red pequeña: un hilo es más rápido y deja lanzar varios a la vez
    if args.gamma is not None:
        # La variante "potencial" (shaping clásico) usa el γ del agente: se
        # cambian los dos a la vez para que coincidan.
        import recompensa

        recompensa.GAMMA = args.gamma
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    env = crea_entorno(
        args.entorno, variantes[args.recompensa], args.representacion, args.max_pasos, args.inicio_con_objeto
    )
    cambios = cambios_de(args)
    doble = DOBLE if args.doble is None else args.doble
    modelo = crea_dqn(env, seed=args.seed, doble=doble, **cambios)
    if args.desde:
        copia_pesos(modelo, args.desde)
    registro = RegistroEntrenamiento(args.entorno, args.representacion, salida, args.evalua_cada)
    print(
        f"Entorno {args.entorno} · recompensa {args.recompensa} · variables "
        f"{args.representacion} · semilla {args.seed} · {args.pasos} pasos · "
        f"{'Double DQN' if doble else 'DQN'} · "
        f"{'pesos de ' + args.desde if args.desde else 'desde cero'}\n"
        f"Red: {modelo.q_net}",
        flush=True,
    )

    inicio = time.time()
    modelo.learn(total_timesteps=args.pasos, callback=registro)
    duracion = time.time() - inicio

    modelo.save(salida / "modelo_final")
    registro.guarda(salida / "historial.npz")
    hiper = {**HIPERPARAMETROS, **cambios}
    config = {
        **vars(args),
        "doble": doble,
        "hiperparametros": hiper,
        "duracion_s": round(duracion, 1),
        "episodios": len(registro.episodios["t"]),
        "versiones": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": th.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
        },
    }
    (salida / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, default=repr))
    v = registro.validacion
    mejor = int(np.argmax(np.array(v["exito"]) - 1e-6 * np.nan_to_num(v["pasos_medios"], nan=1e9)))
    print(
        f"Terminado en {duracion / 60:.1f} min ({config['episodios']} episodios). "
        f"Mejor validación en {v['t'][mejor]} pasos: éxito {v['exito'][mejor]:.0%}, "
        f"pasos {v['pasos_medios'][mejor]:.1f}. Resultados en {salida}/",
        flush=True,
    )


if __name__ == "__main__":
    main()
