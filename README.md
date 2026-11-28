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
├── recompensa.py       # Recompensas de cada entorno (RECOMPENSAS[n])
│
│   # Entorno 1: tile coding + SARSA / Q-learning lineal (código de la sesión 1)
├── representacion.py   # TileCoder: (x, y) -> índices de tiles activos
├── agente.py           # AgenteLineal: q̂(s, a) = w_a · x(s)
├── sarsa.py            # semi-gradient SARSA
├── q_learning.py       # semi-gradient Q-learning
├── entrenamiento.py    # bucle común de entrenamiento + es_exito
├── main.py             # CLI: entrenar, evaluar, mapas, render (--entorno)
│
├── evaluacion.py       # evaluación de la política greedy (vale para los 3 entornos)
├── evalua_agente.py    # evalúa un agente guardado (.npz)
├── influencia.py       # (sesión 1) área de influencia del tile coding
├── figuras/entorno1/   # figuras del entorno 1 + script que las genera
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
- [ ] Entorno 2: ingeniería de variables + aproximación no lineal
- [ ] Entorno 3
- [ ] Cuaderno de laboratorio y presentación (8 min)
