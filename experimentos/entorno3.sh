#!/usr/bin/env bash
# Lanza los entrenamientos del entorno 3, varios a la vez. Cada uno deja sus
# resultados en resultados/entorno3/<experimento>/semilla_<n>/ y su log en
# resultados/entorno3/logs/<experimento>_s<n>.log.
#
#   experimentos/entorno3.sh                # todo (9 entrenamientos)
#   PASOS=800000 PARALELO=3 experimentos/entorno3.sh
#
# Los dos usan la configuración final del entorno 2 (recompensa "progreso",
# 17 variables, 50 % de inicios con objeto, misma DQN) y el mismo número de
# pasos; solo cambia el punto de partida de la red:
#   afinado     pesos del modelo presentado del entorno 2 (semilla 1, 98,8 % en
#               test) y epsilon inicial 0,2 en vez de 1
#   desde_cero  pesos al azar, como en el entorno 2
#   afinado_doble  como afinado, pero con Double DQN (--doble)
# 3 semillas de cada uno: en el entorno 2 la semilla movió el éxito del 85 al 99 %.
set -euo pipefail
cd "$(dirname "$0")/.."
PARALELO=${PARALELO:-6}
PASOS=${PASOS:-600000}
DESDE=resultados/entorno2/final/semilla_1/mejor_modelo.zip
mkdir -p resultados/entorno3/logs

{
  for s in 0 1 2; do
    echo "afinado $s --desde $DESDE --eps_inicial 0.2"
    echo "desde_cero $s"
    echo "afinado_doble $s --desde $DESDE --eps_inicial 0.2 --doble"
  done
} | PASOS=$PASOS xargs -P "$PARALELO" -L 1 sh -c '
  nombre=$0; semilla=$1; shift
  echo "Empieza $nombre semilla $semilla"
  .venv/bin/python -W ignore entrena_dqn.py --entorno 3 --pasos "$PASOS" --seed "$semilla" "$@" \
    --salida "resultados/entorno3/$nombre/semilla_$semilla" \
    > "resultados/entorno3/logs/${nombre}_s$semilla.log" 2>&1
  echo "Termina $nombre semilla $semilla: $(tail -1 resultados/entorno3/logs/${nombre}_s$semilla.log | cut -c1-90)"
'
