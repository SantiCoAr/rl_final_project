#!/usr/bin/env bash
# Lanza todos los entrenamientos del entorno 2, varios a la vez. Cada uno deja
# sus resultados en resultados/entorno2/<experimento>/semilla_<n>/ y su log en
# resultados/entorno2/logs/<experimento>_s<n>.log.
#
#   experimentos/entorno2.sh                # todo (13 entrenamientos)
#   PARALELO=3 experimentos/entorno2.sh
#
# Experimentos (todos con la misma DQN y 400 000 pasos; cada uno cambia UNA
# cosa respecto a la configuración final):
#   final          recompensa "progreso" + 17 variables + 50 % de inicios con
#                  objeto (3 semillas: la que se evalúa y presenta)
#   sin_curriculo  todos los episodios empiezan como en la evaluación
#   sin_shaping    solo el resultado: -1 / -100 / +100 (recompensa "dispersa")
#   potencial      shaping por potencial clásico (γ del agente) en vez de progreso
#   premio_coger   +50 al coger en vez del término de progreso
#   cruda          observación cruda (9 valores) en vez de las 17 variables
set -euo pipefail
cd "$(dirname "$0")/.."
PARALELO=${PARALELO:-6}
mkdir -p resultados/entorno2/logs

{
  for s in 0 1 2; do echo "final $s"; done
  for s in 0 1; do
    echo "sin_curriculo $s --inicio_con_objeto 0"
    echo "sin_shaping $s --recompensa dispersa"
    echo "potencial $s --recompensa potencial"
    echo "premio_coger $s --recompensa premio_coger"
    echo "cruda $s --representacion cruda"
  done
} | xargs -P "$PARALELO" -L 1 sh -c '
  nombre=$0; semilla=$1; shift
  echo "Empieza $nombre semilla $semilla"
  .venv/bin/python entrena_dqn.py --entorno 2 --seed "$semilla" "$@" \
    --salida "resultados/entorno2/$nombre/semilla_$semilla" \
    > "resultados/entorno2/logs/${nombre}_s$semilla.log" 2>&1
  echo "Termina $nombre semilla $semilla: $(tail -1 resultados/entorno2/logs/${nombre}_s$semilla.log | cut -c1-90)"
'
