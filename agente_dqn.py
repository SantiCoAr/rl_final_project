"""DQN (stable-baselines3) para los entornos 2 y 3.

La red recibe el vector de variables de ``variables.py`` y devuelve un valor
q̂(s, a) por acción. El algoritmo es la DQN de stable-baselines3 (Mnih et al.,
2015), que es Q-learning con una red neuronal más tres mecanismos que lo hacen
estable:

* **Experience replay** (memoria de repetición): cada transición
  (s, a, r, s', terminal) se guarda en un buffer y la red aprende de
  minilotes sacados al azar de él. Rompe la correlación entre pasos seguidos
  y reutiliza cada experiencia muchas veces.
* **Red objetivo** (target network): el objetivo de Q-learning
  r + γ·max_a' q̂(s', a') se calcula con una copia de la red que solo se
  actualiza cada ``target_update_interval`` pasos, para no perseguir un
  blanco que se mueve con cada actualización.
* **Retornos a n pasos** (``n_steps``): el objetivo usa n recompensas reales
  antes de apoyarse en la estimación, r_t + γ r_t+1 + ... + γ^n max q̂. Es la
  versión "hacia delante" de las trazas de elegibilidad (el λ-retorno es una
  media de retornos a n pasos): la recompensa llega antes a los pasos previos.

Además, pérdida de Huber (menos sensible a errores grandes que la cuadrática),
optimizador Adam, recorte del gradiente y exploración epsilon-greedy con
epsilon decreciente lineal.

Fuera del algoritmo, el entrenamiento usa un **currículo de inicios
exploratorios** (``InicioConObjeto``): la mitad de los episodios empiezan con
un objeto ya cogido en una posición al azar, para que el agente vea entregas
correctas desde el principio (ver el docstring de la clase y CUADERNO.md).

Aquí está la configuración (``HIPERPARAMETROS``), cómo se construye el entorno
de entrenamiento, el currículo, ``DobleDQN`` (Double DQN, probado y
descartado), el adaptador ``AgenteDQN`` (para evaluar la DQN con
``evaluacion.evalua`` igual que el agente lineal del entorno 1) y el registro
del entrenamiento (``RegistroEntrenamiento``).
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from env import ENTORNOS, PICK, WarehouseEnv, can_pick, is_collision
from evaluacion import (
    FINALES,
    NUM_VALIDACION,
    SEMILLA_VALIDACION,
    clasifica_final,
    evalua,
    posiciones_aleatorias,
)
from recompensa import GAMMA
from variables import ALCANCE_COGER, REPRESENTACIONES, VariablesAlmacen

# Pasos máximos de un episodio de entrenamiento. El entorno trunca a 20 000 por
# defecto; el camino óptimo más largo del entorno 2 son 56 pasos, así que con
# 200 no se corta nada útil y se evita que un episodio en bucle llene el
# buffer de experiencia repetida. Truncar no es terminar: la DQN sigue
# estimando el valor de ese estado (SB3 lo distingue con "TimeLimit.truncated").
MAX_PASOS_ENTRENAMIENTO = 200

# Fracción de episodios de entrenamiento que empiezan con un objeto cogido en
# una posición al azar (currículo de inicios exploratorios, ``InicioConObjeto``).
INICIO_CON_OBJETO = 0.5

# Double DQN en lugar de la DQN original (ver ``DobleDQN``). Se probó y no
# mejoró en el entorno 2, así que la configuración final usa la DQN original.
DOBLE = False

HIPERPARAMETROS = {
    # Red: 2 capas ocultas de 128 neuronas ReLU (entrada 17, salida 6).
    "policy_kwargs": {"net_arch": [128, 128]},
    "learning_rate": 5e-4,  # Adam
    "buffer_size": 100_000,  # transiciones que recuerda el experience replay
    "learning_starts": 5_000,  # pasos al azar antes de empezar a aprender
    "batch_size": 128,  # transiciones por minilote
    "gamma": GAMMA,  # el mismo que usa el shaping de recompensa.py
    "train_freq": 4,  # una actualización de la red cada 4 pasos de entorno
    "gradient_steps": 1,
    "target_update_interval": 2_000,  # copia de la red objetivo cada 2000 pasos
    "tau": 1.0,  # copia completa (no promedio)
    "n_steps": 3,  # retornos a 3 pasos
    # epsilon baja de 1 a 0,02 en el 10 % inicial. Bajarlo pronto importa: las
    # acciones al azar casi solo sirven para chocar o soltar fuera, y el término
    # de progreso ya orienta a la política greedy.
    "exploration_initial_eps": 1.0,
    "exploration_final_eps": 0.02,
    "exploration_fraction": 0.1,
    "max_grad_norm": 10.0,
}


class InicioConObjeto(gym.Wrapper):
    """Currículo de inicios exploratorios (solo para entrenar).

    Con probabilidad ``prob``, el episodio empieza en un estado al azar de la
    segunda fase de la tarea: **con un objeto ya cogido y en una posición libre
    cualquiera del almacén** (también dentro o cerca de la zona de entrega).
    El resto de episodios empiezan como siempre. La evaluación usa siempre
    salidas normales.

    Por qué: "soltar" vale -100 en casi todo el mapa y +100 solo dentro de la
    zona. Con salidas normales el agente casi nunca llega a la zona llevando
    un objeto, la red generaliza "soltar = desastre" también a la zona y nunca
    descubre el +100. Es la idea de los inicios exploratorios (exploring
    starts, Sutton y Barto §5.3): que todos los estados tengan probabilidad de
    ser el inicio de un episodio.

    Cómo, sin modificar ``env.py``: ``reset`` junto a un objeto, la acción
    coger (su recompensa no la recibe el agente) y se coloca al agente en la
    posición elegida. El objeto cogido viaja con el agente (en ``env.py`` su
    posición es la del agente), así que el estado es uno alcanzable del MDP.
    """

    def __init__(self, env, prob):
        super().__init__(env)
        self.prob = float(prob)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped
        rng = base.np_random
        if options is not None or rng.uniform() >= self.prob:
            return obs, info
        objetos = np.asarray(obs[2:8]).reshape(3, 2)
        for _ in range(50):
            ox, oy = objetos[rng.integers(3)]
            angulo, radio = rng.uniform(0, 2 * np.pi), rng.uniform(0.3, ALCANCE_COGER - 0.02)
            x, y = ox + radio * np.cos(angulo), oy + radio * np.sin(angulo)
            if is_collision(x, y):
                continue
            obs, info = self.env.reset(options={"posicion": (x, y)})
            if not any(can_pick((x, y), o) for o in np.asarray(obs[2:8]).reshape(3, 2)):
                continue
            obs, _, _, _, info = self.env.step(PICK)
            # Posición libre al azar, con la misma distribución que reset()
            base.agent_pos = base._sample_free_position()
            base.steps = 0
            return base._get_obs(), info
        return obs, info


def crea_entorno(
    entorno,
    recompensa,
    representacion="ingenieria",
    max_pasos=MAX_PASOS_ENTRENAMIENTO,
    inicio_con_objeto=0.0,
):
    """WarehouseEnv -> [currículo] -> variables (lo que ve la red) -> Monitor."""
    env = WarehouseEnv(**ENTORNOS[entorno], recompensa=recompensa, max_steps=max_pasos)
    if inicio_con_objeto > 0:
        env = InicioConObjeto(env, inicio_con_objeto)
    return Monitor(VariablesAlmacen(env, representacion))


class DobleDQN(DQN):
    """Double DQN (van Hasselt, Guez y Silver, 2016) sobre la DQN de SB3.

    En la DQN el objetivo usa max_a' q̂_obj(s', a'): la misma red elige y valora
    la acción, y el máximo de estimaciones con ruido sale sesgado hacia arriba
    (sobrestimación). Double DQN separa las dos cosas: la red Q elige
    a* = argmax_a' q̂(s', a') y la red objetivo la valora, q̂_obj(s', a*).
    Es el único cambio respecto a ``DQN.train`` de stable-baselines3 2.9.
    """

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        perdidas = []
        for _ in range(gradient_steps):
            datos = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            descuentos = datos.discounts if datos.discounts is not None else self.gamma
            with th.no_grad():
                a_sig = self.q_net(datos.next_observations).argmax(dim=1, keepdim=True)
                q_sig = th.gather(self.q_net_target(datos.next_observations), 1, a_sig)
                objetivo = datos.rewards + (1 - datos.dones) * descuentos * q_sig
            q_actual = th.gather(self.q_net(datos.observations), 1, datos.actions.long())
            perdida = F.smooth_l1_loss(q_actual, objetivo)
            perdidas.append(perdida.item())
            self.policy.optimizer.zero_grad()
            perdida.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(perdidas))


def crea_dqn(env, seed=0, doble=False, **cambios):
    """La DQN de stable-baselines3 con ``HIPERPARAMETROS`` (``cambios`` los sobrescribe).

    Con ``doble=True``, Double DQN (``DobleDQN``).
    """
    parametros = {**HIPERPARAMETROS, **cambios}
    clase = DobleDQN if doble else DQN
    return clase("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **parametros)


class AgenteDQN:
    """Adaptador: una DQN entrenada con la interfaz de los agentes del proyecto.

    ``accion_greedy(obs)`` recibe la observación cruda de ``WarehouseEnv`` (11
    valores), calcula las variables y devuelve la acción de mayor q̂. Así
    ``evaluacion.evalua`` la evalúa exactamente igual que al agente lineal.
    """

    def __init__(self, modelo, representacion="ingenieria"):
        self.modelo = modelo
        self.representacion = representacion
        self.transforma, self.nombres = REPRESENTACIONES[representacion]
        self.num_acciones = int(modelo.action_space.n)

    def valores_q(self, observaciones) -> np.ndarray:
        """q̂(s, a) de todas las acciones para una o varias observaciones crudas."""
        obs = np.atleast_2d(np.asarray(observaciones, dtype=float))
        x = np.stack([self.transforma(o) for o in obs])
        with th.no_grad():
            q = self.modelo.q_net(th.as_tensor(x, dtype=th.float32))
        return q.numpy()

    def accion_greedy(self, obs) -> int:
        return int(np.argmax(self.valores_q(obs)[0]))

    @classmethod
    def carga(cls, ruta):
        """Carga un ``.zip`` guardado por ``entrena_dqn.py`` (lee su ``config.json``)."""
        ruta = Path(ruta)
        config = json.loads((ruta.parent / "config.json").read_text())
        modelo = DQN.load(ruta, device="cpu")
        return cls(modelo, config["representacion"])


class RegistroEntrenamiento(BaseCallback):
    """Registra lo necesario para analizar el aprendizaje y guarda el mejor modelo.

    * Por episodio de entrenamiento: paso en que acaba, retorno (con la
      recompensa usada para entrenar), duración, cómo acaba y epsilon.
    * Cada ``evalua_cada`` pasos: la política greedy en las posiciones de
      validación (tasas de éxito, choque, entrega fallida y bucle; pasos medios)
      y el valor medio de la pérdida desde la evaluación anterior.
    * Guarda ``mejor_modelo.zip`` cuando mejora la validación (más éxito; a
      igualdad, menos pasos).
    """

    def __init__(self, entorno, representacion, carpeta, evalua_cada=10_000, verbose=1):
        super().__init__(verbose)
        self.entorno = entorno
        self.representacion = representacion
        self.carpeta = Path(carpeta)
        self.evalua_cada = evalua_cada
        self.posiciones = posiciones_aleatorias(NUM_VALIDACION, seed=SEMILLA_VALIDACION)
        self.episodios = {"t": [], "retorno": [], "duracion": [], "final": [], "epsilon": []}
        self.validacion = {"t": [], "perdida": [], "pasos_medios": [], "q_medio": []}
        for f in FINALES:
            self.validacion[f] = []
        self._perdidas = []
        self._mejor = (-1.0, 0.0)

    def _on_training_start(self) -> None:
        # Validación antes de aprender nada: el punto de partida de la curva
        # (≈ 0 % desde cero; al afinar, lo que ya sabe el modelo de partida).
        self._valida()

    def _on_step(self) -> bool:
        for info, terminado in zip(self.locals["infos"], self.locals["dones"]):
            if terminado and "episode" in info:
                truncado = info.get("TimeLimit.truncated", False)
                self.episodios["t"].append(self.num_timesteps)
                self.episodios["retorno"].append(info["episode"]["r"])
                self.episodios["duracion"].append(info["episode"]["l"])
                self.episodios["final"].append(clasifica_final(info["evento"], not truncado))
                self.episodios["epsilon"].append(self.model.exploration_rate)
        perdida = self.model.logger.name_to_value.get("train/loss")
        if perdida is not None:
            self._perdidas.append(perdida)
        if self.num_timesteps % self.evalua_cada == 0:
            self._valida()
        return True

    def _valida(self):
        agente = AgenteDQN(self.model, self.representacion)
        r = evalua(agente, self.posiciones, entorno=self.entorno)
        v = self.validacion
        v["t"].append(self.num_timesteps)
        v["perdida"].append(float(np.mean(self._perdidas)) if self._perdidas else np.nan)
        v["pasos_medios"].append(r["pasos_medios"])
        # Valor medio de max_a q̂ en las posiciones de salida (cómo de bueno cree
        # la red que es empezar un episodio)
        obs0 = [
            np.array([*p, *np.ravel(o), 0.0, 0.0, 0.0])
            for p, o in zip(self.posiciones, r["objetos"])
        ]
        v["q_medio"].append(float(agente.valores_q(obs0).max(axis=1).mean()))
        for f in FINALES:
            v[f].append(float((r["final"] == f).mean()))
        self._perdidas = []
        puntuacion = (r["tasa_exito"], -np.nan_to_num(r["pasos_medios"], nan=1e9))
        if puntuacion > self._mejor:
            self._mejor = puntuacion
            self.model.save(self.carpeta / "mejor_modelo")
        if self.verbose:
            print(
                f"  {self.num_timesteps:8d} pasos · eps {self.model.exploration_rate:.2f} · "
                f"validación: éxito {r['tasa_exito']:6.1%} choque {r['tasa_choque']:6.1%} "
                f"fallida {r['tasa_entrega_fallida']:5.1%} bucle {r['tasa_sin_llegar']:5.1%} "
                f"pasos {r['pasos_medios']:5.1f} · pérdida {v['perdida'][-1]:.3f}",
                flush=True,
            )

    def guarda(self, ruta):
        """Guarda el historial en un ``.npz``."""
        datos = {f"episodio_{k}": np.asarray(v) for k, v in self.episodios.items()}
        datos.update({f"validacion_{k}": np.asarray(v, dtype=float) for k, v in self.validacion.items()})
        np.savez_compressed(ruta, **datos)
