# Práctica final · Aprendizaje por Refuerzo (IMAT)

Práctica 3 · Sesión 2: un agente que se mueve por un almacén y aprende a coger
objetos de las estanterías y a entregarlos en una zona de entrega.

- Enunciado: [docs/P3S2_RL_IMAT_2627.pdf](docs/P3S2_RL_IMAT_2627.pdf)
- Pautas del proyecto (qué se evalúa, presentación y cuaderno):
  [docs/P3_pautas_proyecto_2627.pdf](docs/P3_pautas_proyecto_2627.pdf)

## Entorno

Un recinto de 10 × 10 m con tres estanterías y una zona de entrega. El agente
es un círculo que se mueve 0,25 m por acción.

| Entorno | Objetos  | Acción soltar | Termina con éxito al...          |
|---------|----------|---------------|----------------------------------|
| 1       | fijos    | no            | coger un objeto                  |
| 2       | fijos    | sí            | soltar un objeto en la zona      |
| 3       | aleatorios | sí          | soltar un objeto en la zona      |

En los tres el episodio termina con fracaso si el agente choca contra una pared
o una estantería.

## Estructura

```
.
├── env.py              # WarehouseEnv (Gymnasium). NO se modifica.
├── recompensa.py       # Recompensas de cada entorno (RECOMPENSAS[n]) y variantes del 2
├── evaluacion.py       # Evaluación greedy (los 3 entornos) + pasos óptimos (búsqueda en anchura)
├── evalua_agente.py    # Evalúa un agente guardado (.npz lineal o .zip DQN)
│
│   # Entorno 1: tile coding + SARSA / Q-learning lineal (código de la sesión 1)
├── representacion.py   # TileCoder: (x, y) -> índices de tiles activos
├── agente.py           # AgenteLineal: q̂(s, a) = w_a · x(s)
├── sarsa.py            # semi-gradient SARSA
├── q_learning.py       # semi-gradient Q-learning
├── entrenamiento.py    # bucle común de entrenamiento + es_exito
├── main.py             # CLI: entrenar, evaluar, mapas, render (--entorno)
├── influencia.py       # (sesión 1) área de influencia del tile coding
│
│   # Entornos 2 y 3: ingeniería de variables + DQN (stable-baselines3)
├── variables.py        # obs (11 valores) -> 17 variables para la red
├── agente_dqn.py       # hiperparámetros, currículo, adaptador AgenteDQN, registro
├── entrena_dqn.py      # CLI: entrenar una DQN y guardar modelo + historial
├── experimentos/       # lanzadores de todos los entrenamientos (entorno2.sh, entorno3.sh)
├── resultados/         # modelos, historiales y logs de cada experimento
│
├── figuras/            # figuras de cada entorno + scripts que las generan
├── presentacion/       # contenido de la presentación, un archivo por parte
├── CUADERNO.md         # cuaderno de laboratorio (diseño, experimentos, resultados)
└── docs/               # enunciado y pautas del proyecto
```

## Puesta en marcha

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Comprobación rápida del entorno (añade --render para verlo)
python env.py
```

Entorno 1 con tile coding (código de la sesión 1 adaptado):

```bash
python main.py --entorno 1 --algoritmo ambos --alpha 0.025 --episodios 10000
python main.py --entorno 1 --algoritmo sarsa --alpha 0.025 --mapa --render 3

# Figuras del entorno 1 (entrena SARSA y Q-learning, < 1 min)
python figuras/entorno1/genera_figuras.py
```

Entorno 2 con DQN (PyTorch CPU + stable-baselines3, ver `requirements.txt`):

```bash
# Un entrenamiento con la configuración final (≈ 15-25 min en CPU)
python entrena_dqn.py --entorno 2 --seed 0 --salida resultados/entorno2/final/semilla_0
# Todos los experimentos del entorno 2 (13 entrenamientos en paralelo)
experimentos/entorno2.sh
# Evaluar un modelo guardado en las 1000 posiciones de test
python evalua_agente.py resultados/entorno2/final/semilla_0/mejor_modelo.zip --n 1000 --seed 2026
# Figuras y vídeo del entorno 2 (lee resultados/, no entrena)
python figuras/entorno2/genera_figuras.py
```

Entorno 3, afinando la DQN del entorno 2:

```bash
# Los 9 entrenamientos del entorno 3: afinado, desde cero y afinado con Double DQN (en paralelo)
experimentos/entorno3.sh
# Test de todos los modelos del entorno 3 -> resultados/entorno3/test_experimentos.json
python experimentos/test_entorno3.py
# Evaluar el modelo a presentar en las 1000 posiciones de test
python evalua_agente.py resultados/entorno3/afinado/semilla_1/mejor_modelo.zip --n 1000 --seed 2026
```

Uso directo del entorno:

```python
from env import WarehouseEnv, ENTORNOS
from recompensa import recompensa

env = WarehouseEnv(**ENTORNOS[2], recompensa=recompensa)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Estado

Los entornos se resuelven en orden (1 → 2 → 3), con un único agente por entorno
(no se permite ensamblar agentes ni separar los pesos por fases de la tarea).

- [x] **Entorno 1**: tile coding 10×10×8 + SARSA / Q-learning, 10 000 episodios,
  α = 0,025, γ = 0,99. Política greedy en 100 posiciones de validación: 98 %
  (SARSA) y 99 % (Q-learning) de éxito, 0 % de choques, +1,4 pasos sobre el
  óptimo de media. Figuras en `figuras/entorno1/`.
- [x] **Entorno 2**: 17 variables + DQN (stable-baselines3) + recompensa
  con término de progreso + currículo de inicios con objeto, 400 000 pasos.
  Test (1000 salidas): 98,8 % de éxito con el modelo presentado (92,9 % de
  media en 3 semillas), 0,5 % de choques, +3,3 pasos sobre el óptimo.
  Diseño, experimentos y diagnósticos en `CUADERNO.md`; figuras y vídeo en
  `figuras/entorno2/`.
- [x] **Entorno 3**: se afina la DQN del entorno 2, con las mismas variables,
  la misma recompensa y el mismo currículo, ε inicial 0,2 y 600 000 pasos.
  Test (1000 salidas): 95,2 % de éxito de media en 3 semillas (96,0 % el
  modelo a presentar, elegido por validación), frente al 77,1 % entrenando
  desde cero con el mismo presupuesto. Double DQN no mejora (93,7 %).
  Resultados en `resultados/entorno3/`.
- [ ] Cuaderno de laboratorio y presentación (8 min). Falta la sección del
  entorno 3 en el cuaderno y sus figuras. El contenido de la presentación se
  reúne en `presentacion/`, un archivo por parte.
