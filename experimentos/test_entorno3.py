"""Test del entorno 3: el mejor modelo de cada experimento y semilla.

    python experimentos/test_entorno3.py

Evalúa cada ``resultados/entorno3/<experimento>/semilla_<n>/mejor_modelo.zip``
(el checkpoint con mejor validación) y escribe
``resultados/entorno3/test_experimentos.json``. Para cada modelo guarda:

* **Test en el E3**, en las 1000 salidas de test (``SEMILLA_TEST``, que fija
  también la posición de los objetos de cada episodio):
  * ``tasa_exito``, ``tasa_choque`` y ``tasa_sin_llegar`` (bucle: 300 pasos
    sin terminar);
  * ``pasos_medios``: pasos medios, solo de los episodios con éxito;
  * ``duracion_media``: pasos medios de todos los episodios;
  * ``recompensa_media``: retorno sin descontar con la recompensa sin término
    de progreso (``recompensa_2_dispersa``: -1 por paso, -100 al fallar,
    +100 al entregar).
* **Generalización y fases:**
  * ``exito_en_e2``: el mismo modelo en las 1000 salidas de test del E2;
  * ``cogio``: proporción de episodios del E3 en los que coge un objeto;
  * ``entrega_si_coge``: de esos episodios, proporción que acaba en entrega.
* **Curva de validación** (``historial.npz``: 100 salidas cada 10 000 pasos):
  * ``val_mejor`` y ``t_mejor``: la validación del checkpoint guardado y su
    paso (mismo criterio que el entrenamiento: más éxito y, a igualdad, menos
    pasos);
  * ``t_90``: primer paso con al menos un 90 % de éxito (``null`` si nunca);
  * ``val_ultimas5``: media de las 5 últimas validaciones.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
warnings.filterwarnings("ignore")  # aviso de SB3 al cargar con n_steps

from agente_dqn import AgenteDQN  # noqa: E402
from evaluacion import NUM_TEST, SEMILLA_TEST, evalua, posiciones_aleatorias  # noqa: E402
from recompensa import recompensa_2_dispersa  # noqa: E402

RESULTADOS = RAIZ / "resultados" / "entorno3"


def resumen_validacion(historial):
    t, exito = historial["validacion_t"], historial["validacion_exito"]
    pasos = np.nan_to_num(historial["validacion_pasos_medios"], nan=1e9)
    mejor = 0
    for k in range(1, len(t)):  # el primero estrictamente mejor, como al guardar
        if (exito[k], -pasos[k]) > (exito[mejor], -pasos[mejor]):
            mejor = k
    llega = np.flatnonzero(exito >= 0.9)
    return {
        "val_mejor": float(exito[mejor]),
        "t_mejor": int(t[mejor]),
        "t_90": int(t[llega[0]]) if len(llega) else None,
        "val_ultimas5": float(exito[-5:].mean()),
    }


def main():
    posiciones = posiciones_aleatorias(NUM_TEST, seed=SEMILLA_TEST)
    datos = {}
    for ruta in sorted(RESULTADOS.glob("*/semilla_*/mejor_modelo.zip")):
        clave = f"{ruta.parent.parent.name}/{ruta.parent.name}"
        agente = AgenteDQN.carga(ruta)
        r3 = evalua(agente, posiciones, entorno=3, seed=SEMILLA_TEST, recompensa=recompensa_2_dispersa)
        r2 = evalua(agente, posiciones, entorno=2, seed=SEMILLA_TEST)
        cogio = r3["cogio"]
        with np.load(ruta.parent / "historial.npz") as h:
            validacion = resumen_validacion(h)
        datos[clave] = {
            **{k: r3[k] for k in ("tasa_exito", "tasa_choque", "tasa_sin_llegar", "pasos_medios")},
            "duracion_media": float(r3["pasos"].mean()),
            "recompensa_media": r3["retorno_medio"],
            "exito_en_e2": r2["tasa_exito"],
            "cogio": float(cogio.mean()),
            "entrega_si_coge": float((r3["final"][cogio] == "exito").mean()) if cogio.any() else None,
            **validacion,
        }
        d = datos[clave]
        print(f"{clave:24s} éxito {d['tasa_exito']:6.1%} · choque {d['tasa_choque']:5.1%} · "
              f"bucle {d['tasa_sin_llegar']:5.1%} · duración {d['duracion_media']:5.1f} · "
              f"recompensa {d['recompensa_media']:6.1f} · E2 {d['exito_en_e2']:6.1%}", flush=True)
    (RESULTADOS / "test_experimentos.json").write_text(json.dumps(datos, indent=1))
    print("\nMedias por experimento:")
    for nombre in sorted({k.split("/")[0] for k in datos}):
        filas = [d for k, d in datos.items() if k.startswith(nombre + "/")]
        exitos = [d["tasa_exito"] for d in filas]
        print(f"  {nombre:14s} éxito {np.mean(exitos):.1%} ({min(exitos):.1%}-{max(exitos):.1%}) · "
              f"choque {np.mean([d['tasa_choque'] for d in filas]):.1%} · "
              f"recompensa {np.mean([d['recompensa_media'] for d in filas]):.1f}")


if __name__ == "__main__":
    main()
