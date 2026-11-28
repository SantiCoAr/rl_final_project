# Pruebas exploratorias del entorno 2 (registros)

Entrenamientos cortos (una semilla) hechos para encontrar el diseño final, en
orden cronológico. Se lanzaron con versiones intermedias del código, así que
algunos nombres de recompensa ya no existen en `recompensa.py`; aquí se
explica cada uno. El razonamiento completo está en `CUADERNO.md`.

Comunes salvo que se diga otra cosa: DQN de stable-baselines3, red 128×128,
lr 5·10⁻⁴, buffer 100 000, minilote 128, red objetivo cada 2 000 pasos,
retornos a 3 pasos, γ = 0,99, 17 variables. "Éxito" = mejor validación
(política greedy, 100 salidas).

Nombres de recompensa: **potencial** = −1/−100/+100 + shaping γ·Φ(s')−Φ(s)
con Φ = −(pasos que faltan) y Φ = 0 en todo estado terminal; **_noop** = coger
o soltar sin efecto cuesta −10; **potencial_v** = Φ en unidades de valor
(V̂*); **potencial_sr** = sin shaping en los pasos que acaban en fracaso;
**progreso** = la final (Φ(s')−Φ(s), γ = 1 en el shaping, sin shaping en los
fracasos). "cur" = currículo de inicios con objeto.

| Prueba | Qué cambia | Éxito |
|---|---|---|
| (intento 1, `../intento1_entrega0_s0.log`) | entregar = 0, ε en el 30 % | 0 % (240k) |
| base_s0, rapido_s0 | entregar = +100; ε en el 30 %; rapido: lr 10⁻³, objetivo cada 1 000 | 0 % (parados) |
| exp01 | ε en el 10 % | 47 % (130k), inestable |
| exp01_rapido | ε en el 10 %, lr 10⁻³, objetivo cada 1 000 | 0 % |
| pv01, pv01_doble | potencial_v (+ Double DQN) | 0 % |
| noopN, noopN_doble, noopV | coste −10 a acciones sin efecto, episodios de 200 pasos | 0 % |
| g98n5, g98n5_doble | + γ = 0,98, retornos a 5 pasos, objetivo cada 1 000 | 0 % |
| sr, sr_doble, sr_g98, sr_g98_doble | potencial_sr, ε final 0,02 | 0 % |
| cur, cur_g98 | potencial_sr + 50 % de episodios empezando **junto a un objeto** con él cogido | 12 % / 0 % |
| prog, prog_cur | progreso (sin currículo / currículo junto a los objetos) | 0 % |
| c_prog30, c_prog50 | progreso + currículo **en cualquier posición** (30 % / 50 %) | 62 % / **91 %** |
| c_sr30, c_pot30 | potencial_sr / potencial + currículo 30 % | 84 % / 94 % (inestables, caminos largos) |
| d_prog, d_pot, d_prog_doble | + lr lineal 5·10⁻⁴ → 5·10⁻⁵ (+ Double DQN) | 71 % / 90 % / 78 % |

Conclusión: lo decisivo fue el currículo con inicios en cualquier posición.
Sin él, ningún ajuste de recompensa o de hiperparámetros pasó del 47 %.
