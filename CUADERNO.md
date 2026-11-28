# Cuaderno de laboratorio · Práctica 3, sesión 2 (almacén)

Registro cronológico de lo que se ha hecho, por qué y con qué resultado,
incluidos los intentos que no funcionaron (lo piden las pautas, sección 3).
Las cifras de cada experimento salen de los ficheros de `resultados/` y de las
figuras de `figuras/`, que se regeneran con los scripts indicados.

Reglas que condicionan el diseño (enunciado y pautas):

- `env.py` no se modifica.
- Entornos en orden: 1 → 2 → 3, entrenando y evaluando cada uno.
- **Un único agente por entorno**: prohibido ensamblar agentes, es decir, usar
  un conjunto de pesos para ir a coger y otro para ir a entregar. Por la misma
  razón, tampoco se separan los pesos según la fase de la tarea (p. ej. tiles
  distintos según `agent_has_object`): sería el mismo ensamblado con un
  interruptor.
- No se puede usar la imagen del entorno como entrada; sí ingeniería de
  variables. Se recomienda aproximación no lineal y se valoran experience
  replay y trazas de elegibilidad. Se permiten librerías (stable-baselines3).

---

## Entorno 1 · objetos fijos, solo coger

**Enfoque.** Se reutiliza el agente lineal de la sesión 1 sin cambios: tile
coding de la posición `(x, y)` (10×10 tiles, 8 tilings, 968 características) y
semi-gradient SARSA / Q-learning. En el entorno 1 basta con `(x, y)`: los
objetos no se mueven y el episodio acaba al coger, así que el resto de la
observación es constante mientras el agente decide.

**Recompensa (`recompensa_1`).** La de la sesión 1 cambiando "llegar" por
"coger": −1 por paso, −100 al chocar, 0 al coger. Con `q0 = 0` y todas las
recompensas ≤ 0 la inicialización es optimista y el agente explora solo.

**Cambios en el código de la sesión 1.** `es_exito` (miraba `obs[3]`, que ahora
es la `y` del objeto 1), `evaluacion.py` reescrito para `WarehouseEnv`,
`main.py` con `--entorno`.

**Resultados** (α = 0,025, γ = 0,99, 100 posiciones de validación):

| Episodios | Tiles | SARSA | Q-learning |
|---|---|---|---|
| 2 000 | 10×10 | 88 % | 82 % |
| 5 000 | 10×10 | 96 % | 95 % |
| 10 000 | 10×10 | **98 %**, 13,9 pasos | **99 %**, 13,8 pasos |
| 5 000 | 20×20 | 74 % | 79 % |

0 % de choques; +1,4 pasos sobre el óptimo (búsqueda en anchura). Los fallos
son bucles. Tiles más finos generalizan menos y necesitan más episodios.
Figuras: `figuras/entorno1/`.

---

## Entorno 2 · objetos fijos, coger y entregar

### Por qué no basta con lo del entorno 1

La tarea tiene dos partes y en el mismo punto del mapa la acción correcta
depende de si se lleva el objeto. El agente necesita `agent_has_object`, pero
un modelo lineal no combina variables: con `(x, y)` y `lleva_objeto` por
separado, `lleva_objeto` solo suma una constante a cada acción en todo el mapa
y no puede cambiar *hacia dónde* ir en cada punto. Para eso habría que cruzar
posición y fase en los tiles, que es justo la separación de pesos prohibida.
Pensando ya en el entorno 3 (objetos que se mueven), el tile coding de todas
las posiciones sería inviable (10 tiles por dimensión y 8 dimensiones son 10⁸
tiles por tiling). Se pasa a **ingeniería de variables + red neuronal (DQN)**.

### Representación del estado: ingeniería de variables (`variables.py`)

La red no ve los 11 números crudos sino 17 variables calculadas a partir de
ellos y de la geometría pública del almacén (`env.py`). Todas en [−1, 1]
(las redes aprenden mal con entradas de escalas muy distintas).

| Grupo | Variables | Por qué |
|---|---|---|
| Posición | `x`, `y` (/10 m) | Paredes y estanterías son fijas en los 3 entornos: la posición absoluta dice dónde están. |
| Fase | `lleva_objeto` | Qué parte de la tarea toca. Es una entrada más de la **misma** red: no hay interruptor entre dos agentes (cumple las pautas). |
| Objetos | `dx_objK`, `dy_objK`, K = 1..3 (/10 m) | Vector del agente a cada objeto. Relativo: "el objeto está arriba a la izquierda" sirve igual esté donde esté → preparado para el entorno 3. El objeto que se lleva da (0, 0). Se dan los tres (no solo el más cercano) porque el mejor objeto depende también de lo lejos que quede de la zona. |
| Zona | `dx_zona`, `dy_zona` (/10 m) | Vector al punto más cercano de la zona de entrega. Se da siempre, también sin objeto: la red decide cuándo importa (no se elige "el objetivo actual" a mano, que sería un interruptor). |
| Indicadores | `puede_coger`, `en_zona` | 1 si "coger" / "soltar" tendría éxito ahora mismo. Son las reglas del enunciado (0,8 m; centro dentro de la zona); sin ellos la red tendría que descubrir un umbral circular exacto a partir de distancias. |
| Sensores | `libre_arriba/abajo/izquierda/derecha` | Distancia libre hasta pared o estantería en cada dirección, hasta 1 m (4 pasos). Chocar es lo más grave (−100) y estos sensores lo hacen local y evidente: ≤ 0,25 = moverse ahí es chocar. Comprobado contra `is_collision` en 71 672 casos: 0 discrepancias. |

No se incluyen `collision` ni `delivery` (`obs[9]`, `obs[10]`): cuando valen 1
el episodio ya ha terminado, así que en los estados donde el agente decide
siempre valen 0.

Alternativas descartadas: tile coding separado por fase (prohibido, ver
arriba); la observación cruda (se compara en un experimento); "vector al
objetivo actual" elegido según `lleva_objeto` (sería programar a mano el
cambio de subtarea).

### Algoritmo: DQN de stable-baselines3 (`agente_dqn.py`, `entrena_dqn.py`)

Q-learning con una red neuronal (MLP 17 → 128 → 128 → 6, ReLU, 19 590
parámetros) que aproxima q̂(s, a) para las 6 acciones. Implementación de
stable-baselines3 2.9: no hay agentes preentrenados para este entorno, se
entrena desde cero con nuestra recompensa y nuestras variables. Teoría que
incluye: **experience replay** (buffer de 100 000 transiciones, minilotes de
128 al azar), **red objetivo** (copia cada 2 000 pasos), **retornos a 3 pasos**
(la idea de las trazas de elegibilidad en versión "hacia delante": el
λ-retorno es una media de retornos a n pasos), pérdida de Huber, Adam
(lr 5·10⁻⁴) y exploración ε-greedy (ε de 1 a 0,02 en el primer 10 %).

Evaluación: política greedy (sin exploración) desde 100 posiciones fijas de
validación cada 10 000 pasos (para seguir el entrenamiento y guardar el mejor
modelo) y, al final, desde 1 000 posiciones de test con otra semilla (la cifra
que se presenta). Referencia: pasos mínimos de cada salida por búsqueda en
anchura (entorno 2: entre 23 y 56 pasos, 37,5 de media en validación).

Línea base: una política aleatoria no entrega **nunca** (0 de 2 000 episodios;
92,6 % choca, 7,3 % suelta fuera).

### Diario de experimentos del entorno 2

Registros de todas las pruebas en `resultados/entorno2/logs/` (resumen en
`resultados/entorno2/logs/sondeos/README.md`).

**1 · Recompensa "sesión 1" + shaping (entregar = 0).** −1 por paso, −100
choque / soltar fuera, 0 entregar, más shaping por potencial γ·Φ(s')−Φ(s) con
Φ = −(pasos que faltan). Resultado: 0 % de éxito y **100 % de bucles** en
validación hasta 240 000 pasos. En la sesión 1 "llegar = 0" funcionaba porque
los pesos empezaban en 0 con recompensas ≤ 0 (inicialización optimista); una
red no empieza optimista, así que terminar no atrae y "seguir vivo" parece
mejor que arriesgarse. → **+100 al entregar** (simétrico a fallar).

**2 · ε demasiado lento.** Con +100, los primeros 60 000 pasos dan exactamente
los mismos números: con ε alto el comportamiento es casi aleatorio y una
política aleatoria no entrega nunca. → **ε baja en el 10 %** del entrenamiento
(las acciones al azar casi solo sirven para chocar o soltar fuera).

**3 · Comprobaciones de código.** El adaptador de evaluación coincide con
`model.predict` en 300 de 300 estados; el buffer guarda bien terminales,
truncados y descuentos de los retornos a 3 pasos. No es un fallo de código.

**4 · Primer éxito, inestable.** Con ε en el 10 % (prueba `exp01`) empieza a
entregar a los 90 000 pasos y llega al 47 % a los 130 000, pero cae al 28 %.
De 38 episodios fallidos, 34 se quedan quietos pulsando coger/soltar sin
efecto. Una acción sin efecto lleva al mismo estado (Q(s,a) ← r + γ·Q(s,a)) y
con la red objetivo copiada cada 2 000 pasos su valor sobrestimado tarda mucho
en bajar.

**5 · Ajustes que no funcionaron** (0 % de éxito en todos):
- Coste −10 a las acciones sin efecto: la red generaliza "coger es malo"
  también donde sí se puede coger, y deja de coger.
- Φ en unidades de valor (Φ = V̂*, el potencial "ideal" de la teoría): el
  choque pasa a valer ≈ −185 y no mejora nada.
- γ = 0,98 con retornos a 5 pasos y red objetivo cada 1 000 (para corregir
  antes los valores de los bucles); Double DQN (contra la sobrestimación);
  ε final 0,02; episodios de entrenamiento de 200 pasos.

**6 · Diagnóstico de fondo.** Se entrena un modelo dentro de un script y se
mira q̂ en los estados en bucle:
- Los valores son coherentes con Bellman (q̂ ≈ r + γ·max q̂(s') con error < 1):
  la red ajusta bien; lo que falla es la experiencia que recibe.
- Junto a un objeto, q̂(coger) < q̂(moverse): la red cree que **llevar un
  objeto es peor** que no llevarlo. En el entrenamiento, quien lleva un
  objeto suele acabar soltándolo fuera (−100): entre los pasos 20 000 y
  80 000 de `exp01` hubo 86–98 entregas fallidas por 21–37 correctas.
- Las cuatro direcciones valen casi lo mismo (−39,5 ± 0,3). El shaping con el
  γ del agente equivale a inicializar q̂ con Φ (Wiewiora, 2003): si la red
  aprende valores "de bucle" (−100 + pasos que faltan), la ventaja de
  acercarse se cancela exactamente.
- Prueba de cordura en el **entorno 1** con la misma DQN: 80–85 % de éxito
  con shaping a los 20 000–60 000 pasos (3–15 % sin shaping). La DQN, las
  variables y el shaping funcionan; lo difícil es encadenar las dos fases.
- Entrenando **solo la segunda mitad** (todos los episodios empiezan con el
  objeto cogido junto a él), el mapa de q̂ sale **al revés**: baja según se
  acerca a la zona y **dentro de la zona q̂(soltar) ≈ −93**. "Soltar" vale
  −100 en casi todo el mapa y +100 solo en una franja; sin haber visto nunca
  una entrega, la red generaliza "soltar = desastre" también a la zona y no
  lo intenta. Sin el +100 no hay nada que atraiga hacia la zona.

**7 · La solución: currículo de inicios exploratorios.** La mitad de los
episodios de entrenamiento empiezan **con un objeto cogido y en una posición
libre al azar** (también dentro o cerca de la zona), para que toda la segunda
fase tenga probabilidad de ser visitada (exploring starts, Sutton y Barto
§5.3). La otra mitad empieza como en la evaluación. Con él, la subtarea
"llevar y soltar" pasa de 0 a 60 de 60 entregas, y la tarea completa llega
al 91 % (`c_prog50`). Empezar solo *junto a los objetos* no bastaba (12 %):
quedan a más de 16 pasos de la zona y nunca llegaban a soltar dentro.

**8 · Recompensa final: progreso en lugar de potencial con γ.** Con el
currículo, el término de progreso Φ(s')−Φ(s) (γ = 1 en el shaping) da caminos
casi óptimos (39,5 pasos frente a 37,5) y el shaping clásico con γ da caminos
más largos (47 pasos). Además, en los pasos que acaban en fracaso no se aplica
shaping: si no, fallar lejos "devolvería" el potencial pendiente (−100 + 25)
y soltar fuera parecería una salida mientras la red aún cree que llevar el
objeto es malo. La tasa de aprendizaje decreciente y Double DQN no mejoraron.

### Configuración final del entorno 2

| Pieza | Valor |
|---|---|
| Variables | 17 (`variables.py`) |
| Recompensa | −1 por paso, −100 choque / soltar fuera, +100 entregar, + progreso Φ(s')−Φ(s) salvo en los fracasos (`recompensa_2`) |
| Currículo | 50 % de episodios empiezan con un objeto cogido en una posición libre al azar (`InicioConObjeto`) |
| Red | MLP 17 → 128 → 128 → 6, ReLU |
| DQN | lr 5·10⁻⁴ (Adam), buffer 100 000, minilote 128, una actualización cada 4 pasos, red objetivo cada 2 000 pasos, retornos a 3 pasos, γ = 0,99, Huber, recorte de gradiente a 10 |
| Exploración | ε de 1 a 0,02 en el primer 10 % (40 000 pasos) |
| Entrenamiento | 400 000 pasos, episodios de como mucho 200 pasos, se guarda el modelo con mejor validación |

### Experimentos de diseño (`experimentos/entorno2.sh`)

Cada experimento cambia una sola cosa respecto a la configuración final (misma
DQN, mismos pasos): `sin_curriculo`, `sin_shaping` (solo el resultado),
`potencial` (shaping clásico con γ en vez de progreso), `premio_coger` (+50
al coger en vez de progreso) y `cruda` (observación cruda en vez de las 17
variables). 3 semillas para la final y 2 para el resto. Curvas en
`figuras/entorno2/08_experimentos.png`.

### Resultados del entorno 2

**Configuración final, test (1 000 salidas nunca usadas para entrenar ni para
elegir el modelo; mejor modelo de cada semilla según validación):**

| Semilla | Éxito | Choque | Suelta fuera | Da vueltas | Pasos por entrega | Sobre el óptimo |
|---|---|---|---|---|---|---|
| 0 | 94,6 % | 3,5 % | 0 % | 1,9 % | 41,8 | +3,9 |
| **1 (presentada)** | **98,8 %** | **0,5 %** | **0 %** | **0,7 %** | **40,7** | **+3,3** |
| 2 | 85,3 % | 8,0 % | 0 % | 6,7 % | 39,8 | +2,0 |
| Media | 92,9 % | 4,0 % | 0 % | 3,1 % | 40,8 | +3,1 |

El agente presentado es la semilla 1 (la mejor en validación). En test, el
31 % de sus entregas sigue exactamente el camino óptimo y el 74 % usa como
mucho 2 pasos de más. Retorno medio con la recompensa sin shaping
(+100 / −100 / −1 por paso): 57,0. Nunca suelta el objeto fuera de la zona.
Entre semillas hay bastante variación (85–99 %): la DQN es sensible a la
semilla, por eso se entrenan varias y se elige con validación.

**Experimentos de diseño (test, media de las semillas):**

| Experimento | Éxito | Pasos por entrega | Conclusión |
|---|---|---|---|
| Final | 92,9 % | 40,8 | — |
| Sin currículo | 85,9 % | 49,7 | Acaba aprendiendo, pero más tarde y con caminos más largos. A los 100 000 pasos, sin currículo la red valora soltar en la zona en −68; con currículo, en +102 (`06_curriculo.png`). |
| Potencial clásico (γ) | 79,8 % | 38,7 | Funciona, pero menos y más irregular entre semillas que el progreso. |
| Premio al coger | 20,7 % | 40,1 | El 77 % de los episodios se quedan dando vueltas: premiar el subobjetivo no orienta el camino. |
| Solo resultado | 0 % | — | Sin señal por el camino no descubre nunca la entrega. |
| Observación cruda | 0 % | — | Sin la ingeniería de variables no aprende nada en 400 000 pasos. |

Lo que más aporta, por orden: las variables y el término de progreso (sin
ellos, 0 %), después el tipo de shaping y, por último, el currículo, que
sobre todo acelera y estabiliza.

Figuras en `figuras/entorno2/` (las genera `genera_figuras.py`, sin
reentrenar): entorno, variables, recompensa, red, bucle de la DQN, currículo,
curvas de entrenamiento, experimentos, política, trayectorias, test y vídeo.

### Qué se lleva al entorno 3

El entorno 3 solo cambia que los objetos se colocan al azar en su estantería
en cada episodio. Lo hecho está pensado para eso:

- Las variables son relativas a donde estén los objetos (`dx_objK`, `dy_objK`)
  y se calculan desde `obs`: no hay ninguna posición fija escrita en el código.
- El potencial (pasos que faltan) se calcula con las posiciones de `obs`.
- El currículo usa los objetos de cada episodio.
- La evaluación fija con semilla la posición de los objetos de cada episodio,
  y la búsqueda en anchura acepta los objetos como argumento.

Lo esperable: hará falta más entrenamiento (la red tiene que generalizar a
posiciones de objeto que no ha visto) y se puede empezar desde los pesos del
entorno 2 (misma entrada y salida), como un currículo entre entornos.
