# Entorno 2: variables, recompensa y entrenamiento

**La tarea:** ir hasta uno de los 3 objetos, cogerlo, llevarlo a la zona de
entrega y soltarlo dentro, sin chocar y en el menor número de pasos.

En cada paso el agente recibe 11 números del entorno y elige una de 6
acciones: mover 0,25 m en una de 4 direcciones, coger o soltar. El agente es
**una sola red neuronal** (DQN). Recibe las 17 variables de la sección 1 y
devuelve un valor q̂(s, a) por cada acción. Siempre elige la acción de mayor
valor.

El detalle completo, con todos los intentos fallidos, está en
[CUADERNO.md](../CUADERNO.md). Aquí está solo el porqué de cada decisión.

---

## 1. Ingeniería de variables: qué ve la red

### El problema con los 11 números crudos

El entorno da la posición del agente, la posición de los 3 objetos, si lleva
un objeto y dos indicadores. Son **posiciones absolutas**. Pero para decidir
qué hacer, lo que importa son **relaciones**:

- ¿Dónde está el objeto *respecto a mí*?
- ¿Si me muevo a la derecha, choco?
- ¿Si pulso "coger" ahora, funcionará?

Con los datos crudos, la red tendría que descubrir sola que hay que restar
posiciones, dónde están las estanterías y cuál es la regla de los 0,8 m.
Podría llegar a hacerlo, pero sería mucho más lento y difícil. **Lo
comprobamos: con la observación cruda el agente no aprende nada (0 % de éxito
en 2 semillas).**

### Las 17 variables

![Ingeniería de variables](../figuras/entorno2/02_variables.png)

Todas se calculan a partir de los 11 números y de la geometría del almacén,
que es pública y fija. No usamos la imagen ni ninguna información que el
agente no tenga. Todas están escaladas a [-1, 1] para que la red las trate
por igual.

| Grupo | Variables | Qué le dice al agente | Por qué hace falta |
|---|---|---|---|
| Posición | `x`, `y` | Dónde está en el mapa | Las paredes y las estanterías son fijas. Con la posición, la red puede aprender que, por ejemplo, desde abajo hay que rodear las estanterías |
| Fase | `lleva_objeto` | Si ya ha cogido un objeto | Es la misma tarea con dos objetivos distintos: buscar objeto o ir a la zona. Sin esta variable no sabría cuál toca |
| Objetos | `dx_obj`, `dy_obj` (×3) | Flecha del agente hacia cada objeto | Es **relativa**: "el objeto está arriba a la izquierda" sirve esté donde esté. Por eso valdrá para el entorno 3, donde los objetos cambian de sitio |
| Zona | `dx_zona`, `dy_zona` | Flecha hacia el punto más cercano de la zona | Igual que con los objetos: le dice hacia dónde ir cuando lleva algo |
| Indicadores | `puede_coger`, `en_zona` | Si "coger" o "soltar" funcionarían **ahora** | Son las reglas exactas del enunciado: 0,8 m de alcance y centro del agente dentro de la zona. Así la red no tiene que adivinar dónde está ese borde |
| Sensores | `libre_arriba/abajo/izquierda/derecha` | Cuánto espacio libre hay en cada dirección, hasta 1 m | Le dicen directamente "si vas por aquí, chocas" (valor ≤ 0,25). Chocar cuesta −100 y termina el episodio, así que es la información más importante para no morir |

Hay dos números del entorno que **no** usamos: `collision` y `delivery`.
Cuando valen 1 el episodio ya ha terminado, así que en los momentos en que el
agente decide siempre valen 0 y no aportan nada.

### Por qué es la mejor opción

1. **Cumple las pautas.** Es una sola red con una sola entrada. `lleva_objeto`
   es una variable más, no un interruptor entre dos agentes. La red recibe
   siempre las dos flechas, la del objeto y la de la zona, y aprende sola a
   cuál hacer caso según `lleva_objeto`. No es un ensemble ni hay pesos
   distintos por fase.
2. **Le da a la red lo que necesita para decidir, ya calculado.** El valor de
   una acción depende sobre todo de las relaciones: distancia al objetivo y
   obstáculos cercanos. Si se las damos hechas, la red solo tiene que aprender
   *qué hacer con ellas*.
3. **Prepara el entorno 3.** Las flechas son relativas y todo se calcula a
   partir de la observación, así que no hay que cambiar nada cuando los
   objetos se muevan.
4. **No hay tile coding.** El tile coding del entorno 1 parte el espacio en
   casillas. Con 17 dimensiones, el número de casillas se dispara, y tampoco
   permite generalizar a objetos en sitios nuevos. Una red sí puede.

---

## 2. La recompensa: qué aprende el agente

> Lo más importante del documento. Se construye **en tres capas**, y cada una
> resuelve un problema concreto de la anterior.

### 2.0 La regla de oro

El agente solo aprende una cosa: **maximizar la suma de recompensas del
episodio** (el retorno). No sabe qué es "entregar" ni "chocar". Solo ve
números. Por eso la recompensa tiene que cumplir esto:

> **El comportamiento que queremos tiene que ser exactamente el que más suma.**

Si existe un atajo que suma más sin hacer la tarea, el agente lo encontrará y
lo usará.

### 2.1 Capa 1: el resultado (lo que queremos de verdad)

| Qué pasa | Recompensa | Por qué |
|---|---|---|
| Cualquier paso (moverse, coger, intentar algo inútil) | **−1** | Cada paso cuesta, así que el camino más corto es el que más suma |
| Chocar | **−100** y termina | Tiene que ser peor que cualquier camino. El camino óptimo más largo son 56 pasos (−56), así que chocar nunca compensa |
| Soltar fuera de la zona | **−100** y termina | Es un fracaso igual que chocar: el episodio acaba sin entrega |
| Entregar (soltar dentro de la zona) | **+100** y termina | El único final bueno |

Comprobamos la regla de oro con un episodio típico de 40 pasos:

- **Entregar:** −39 + 100 ≈ **+61**
- **Fallar tras unos pasos:** ≈ **−100 o menos**
- **Dar vueltas 200 pasos sin terminar:** **−200**

Entregar es lo que más suma, y entregar rápido suma más que entregar despacio.
El orden es el correcto.

#### ¿Por qué +100 al entregar y no 0, como al coger en el entorno 1?

En el entorno 1, que el objetivo diera 0 funcionaba gracias a cómo arrancaba
el tile coding. Todos los pesos empezaban en 0, así que cualquier estado sin
explorar "valía 0". Como todas las recompensas reales eran negativas, lo
desconocido parecía bueno y el agente iba a explorarlo. A eso se le llama
*inicialización optimista*.

Una red neuronal no arranca así. Lo probamos con entregar = 0 y el agente
aprendió a **dar vueltas sin terminar nunca: 0 % de éxito tras 240 000
pasos**. El problema era este:

- Lo único que distinguía "soltar en la zona" (0) de "soltar fuera" (−100)
  era una diferencia que el agente casi nunca llegaba a ver.
- La red generalizaba "soltar = desastre" a todo el mapa.

Con +100, entregar y fallar quedan separados por 200 puntos. Esa diferencia es
imposible de pasar por alto.

#### ¿Por qué no se premia coger?

Coger es un **medio**, no el objetivo. Si se premia por sí mismo, cambia lo
que es óptimo hacer. Por ejemplo, con un premio de +50 al coger:

- Coger (+50) y soltar enseguida fuera (−100) suma **−50**.
- Chocar suma **−100** y dar vueltas suma **−200**.

Así que "coger y tirarlo" se vuelve una salida atractiva que **no entrega
nada**. Además, el premio llega en un solo paso, el de coger, y no dice nada
sobre el camino: no indica hacia dónde ir. **Lo probamos y se queda en un
20,7 % de éxito.**

Ojo: en la recompensa final, coger **sí da 0**, igual que avanzar un paso
hacia el objetivo. Viene de la capa 2, como se explica abajo. Lo que no hay es
un *premio extra* por coger.

#### El problema de la capa 1 sola

En el camino, todos los pasos valen −1 vayan hacia donde vayan. La recompensa
**no le dice al agente hacia dónde ir**. Solo se entera de que entregar es
bueno si, moviéndose al azar, coge un objeto, lo lleva a la zona y lo suelta
dentro. Eso son unos 40 pasos seguidos en el orden correcto, por casualidad.

Comprobado: una política al azar hizo **0 entregas en 2000 episodios**, y la
DQN con solo esta recompensa se queda en **0 % de éxito**.

### 2.2 Capa 2: el término de progreso (hacia dónde ir)

La idea es premiar **acercarse** al final de la tarea y castigar **alejarse**.

Para eso definimos **Φ(s) = −(pasos que faltan para terminar, estimados)**:

- **Si lleva el objeto:** pasos hasta la zona + 1 (soltar).
- **Si no lo lleva:** para el mejor de los 3 objetos, pasos hasta tenerlo al
  alcance + 1 (coger) + pasos de ahí a la zona + 1 (soltar).

Los "pasos" se cuentan en línea recta por la cuadrícula de movimientos
(distancia Manhattan / 0,25 m) y sin tener en cuenta las estanterías. Es una
estimación barata y optimista. En las salidas de validación se queda de media
**a 1,3 pasos del óptimo real**, calculado con búsqueda en anchura.

A la recompensa de la capa 1 le sumamos el **progreso de cada paso**:

```
r' = r + Φ(s') − Φ(s)        (= r + [pasos que faltaban − pasos que faltan ahora])
```

En la práctica:

| Acción | Capa 1 | Progreso | **Total** |
|---|---|---|---|
| Avanzar un paso hacia el objetivo | −1 | +1 | **0** |
| Coger el objeto (falta un paso menos) | −1 | +1 | **0** |
| Paso que no acerca ni aleja, o acción sin efecto | −1 | 0 | **−1** |
| Alejarse un paso | −1 | −1 | **−2** |
| Soltar dentro de la zona (faltaba 1 paso; tras entregar, Φ = 0) | +100 | +1 | **+101** |
| Chocar o soltar fuera | −100 | *(no se aplica, ver 2.3)* | **−100** |

![Recompensa](../figuras/entorno2/03_recompensa.png)

*Izquierda y centro: el mapa de "pasos que faltan" (−Φ), sin y con el objeto.
Derecha: en un punto concreto, llevando el objeto, la recompensa de cada
acción. Solo con la capa 1 (naranja) todas las direcciones valen −1. Con el
progreso (azul), ir hacia la zona vale 0 y alejarse vale −2.*

#### ¿Por qué no "hace trampa"? La suma se cancela

Esta es la clave para entender por qué el progreso **no cambia qué camino es
mejor**. Si sumas el término de progreso a lo largo de un episodio entero,
casi todo se cancela:

```
[Φ(s1) − Φ(s0)] + [Φ(s2) − Φ(s1)] + ... + [Φ(sT) − Φ(sT-1)]  =  Φ(sT) − Φ(s0)
```

Solo depende de **dónde empieza y dónde termina** el episodio, no del camino.
Se puede ver como una cuenta bancaria. Si avanzas, el progreso te da +1. Si
retrocedes, te quita 1. Si vuelves al mismo sitio, el saldo del progreso es 0.
**No hay forma de ganar puntos dando vueltas.**

Consecuencias:

- El progreso **no inventa objetivos nuevos.** Solo reparte a lo largo del
  camino una información que antes llegaba de golpe al final ("bien" o "mal").
  El agente sabe en *cada paso* si va bien, en vez de esperar 40 pasos a
  descubrirlo.
- **Da igual que Φ no sea exacto.** Si la estimación ignora una estantería, la
  "flecha" puede llevar al agente hacia ella, pero el total del episodio sigue
  siendo el mismo. El agente aprende con la experiencia real que tiene que
  rodearla. Φ es una pista, no una orden.
- **Cada paso de más cuesta 1.** Por ejemplo, alejarse (−2) y volver (0) son
  2 pasos de más y suman −2.

Esto es el *reward shaping* basado en potencial (Ng, Harada y Russell, 1999).
Es la forma estándar de dar pistas al agente sin cambiar la tarea.

### 2.3 Capa 3: sin progreso en los fracasos

Si el término de progreso se aplicara también al chocar o al soltar fuera, al
terminar el episodio Φ pasaría a 0. Fallar lejos del objetivo "te devolvería"
los pasos que faltaban. Por ejemplo, soltar el objeto a 25 pasos de la zona
daría −100 + 25 = **−75** en vez de −100.

Al principio del entrenamiento la red todavía cree que llevar el objeto
termina mal. Con esa creencia, un −75 parece una buena salida: "me deshago del
objeto y pierdo menos". Por eso **fallar vale −100 siempre, esté donde esté**.

### 2.4 La recompensa final y la comparación

```
r' = −1 por paso,  −100 al chocar o soltar fuera,  +100 al entregar
     + [Φ(s') − Φ(s)] en todos los pasos que no son fracaso
```

Se probaron las variantes con la misma DQN, 400 000 pasos y 2–3 semillas.
Este es el éxito en test, con 1000 salidas nuevas:

| Recompensa | Éxito en test |
|---|---|
| **Final (resultado + progreso)** | **92,9 %** de media (la mejor semilla, 98,8 %) |
| Progreso "clásico" (con γ, ver 2.5) | 79,8 % |
| Resultado + premio de +50 al coger | 20,7 % |
| Solo el resultado (capa 1) | 0 % |

El agente final tarda de media **40,7 pasos frente a 37,4 del óptimo**, y no
suelta nunca el objeto fuera de la zona.

### 2.5 Un detalle técnico: por qué Φ(s') − Φ(s) y no γ·Φ(s') − Φ(s)

La versión de los libros es **γ·Φ(s') − Φ(s)**. Con ella está demostrado
que la política óptima no cambia nada (Ng et al., 1999). La probamos (fila
"clásico" de la tabla) y funcionó peor. El motivo:

- **Con γ, el progreso solo es una pista de arranque.** Wiewiora (2003)
  demostró que esa versión equivale a empezar con unos valores q̂ iniciales que
  apuntan al objetivo. Si durante el aprendizaje la red empieza a creer que
  desde todas partes acabará dando vueltas, esa pista se borra y la red se
  queda sin dirección. Eso es justo lo que vimos en los primeros intentos.
- **Sin γ (la nuestra), la pista no se borra.** La diferencia entre las dos
  versiones es un pequeño coste extra en cada paso, de −0,01 × (pasos que
  faltan). Es decir, estar lejos cuesta un poco más. Es una recompensa real,
  no una inicialización, así que **sigue empujando hacia el objetivo aunque la
  red sea pesimista**.
- **El precio:** ese coste extra modifica ligeramente la tarea. Pero lo hace en
  la misma dirección que lo que queremos, terminar antes, y por eso no crea
  atajos. Los caminos del agente final quedan a 3 pasos del óptimo.

---

## 3. El entrenamiento: cómo se genera y se reutiliza la experiencia

![Bucle de la DQN](../figuras/entorno2/05_bucle_dqn.png)

El mismo bucle con un ejemplo numérico pequeño. Un episodio de 6 pasos
genera experiencia (jugar) y después dos de sus filas se usan para corregir
la red (aprender):

![Entrenamiento: jugar](../figuras/entorno2/12_entrenamiento_jugar.png)

![Entrenamiento: aprender](../figuras/entorno2/13_entrenamiento_aprender.png)

### 3.1 El bucle completo

Así es un entrenamiento de 400 000 pasos (todo lo hace stable-baselines3,
salvo el currículo y la validación, que son nuestros):

```
para cada paso t = 1 … 400 000:
    si empieza un episodio:
        50 %: salida normal (como en la evaluación)
        50 %: salida con un objeto ya cogido, en un sitio libre al azar   ← currículo (3.4)
    elegir acción:  con probabilidad ε, una al azar;  si no, la de mayor q̂(s, ·)   ← exploración (3.2)
    ejecutarla:     s', r, terminado = entorno.step(a)
    guardar (s, a, r, s', terminado) en la memoria                        ← experience replay (3.3)
    cada 4 pasos (a partir del paso 5000):
        sacar 128 transiciones al azar de la memoria
        calcular su objetivo y con retornos a 3 pasos y la red objetivo
        un paso de Adam para acercar q̂(s, a) a y
    cada 2000 pasos: red objetivo ← copia de la red Q
    cada 10 000 pasos: validar en 100 salidas fijas y guardar el modelo si es el mejor
```

Los episodios de entrenamiento se cortan a los 200 pasos, para que uno en
bucle no llene la memoria de experiencias repetidas. Cortar no es lo mismo que
terminar: la red sigue sumando el valor futuro de ese estado, porque el
episodio no acabó por algo que hiciera el agente.

### 3.2 Exploración: ε-greedy

- **Pasos 1–5000:** acciones completamente al azar. Solo sirven para llenar la
  memoria antes de empezar a aprender.
- **Hasta el paso 40 000 (el 10 %):** ε baja en línea recta de 1 a 0,02. Al
  principio casi todo es al azar y al final casi todo es la mejor acción.
- **Resto:** ε = 0,02, es decir, una acción al azar de cada 50.

¿Por qué ε baja tan pronto? En este almacén, una acción al azar casi siempre
es mala: chocar, soltar fuera o un paso inútil. Y el término de progreso ya
orienta a la política greedy hacia el objetivo. En las pruebas, cuando ε
bajaba a lo largo del 30 % del entrenamiento el agente no aprendía nada. Con el
10 % empezó a entregar.

### 3.3 Experience replay: reutilizar cada experiencia unas 32 veces

- **La memoria:** cada paso se guarda como (s, a, r, s', terminado). Caben las
  **últimas 100 000 transiciones**; cuando se llena, la más antigua se
  sustituye por la nueva.
- **Cómo aprende la red:** no aprende del paso que acaba de vivir. Cada 4
  pasos saca **128 transiciones al azar** de toda la memoria y hace una
  actualización con ellas. Cada transición pasa unos 100 000 pasos en la
  memoria, y en ese tiempo hay unas 25 000 actualizaciones de 128. Eso da
  **unas 32 veces que se usa cada experiencia**.

Por qué al azar y no en orden:

1. **Los pasos seguidos se parecen mucho.** Dos posiciones contiguas del mismo
   pasillo son casi iguales. Si la red aprendiera en orden, se especializaría
   en "lo último que vio" y olvidaría el resto del mapa. Mezclar episodios
   rompe esa correlación.
2. **Mezcla las dos fases de la tarea.** En un mismo lote hay pasos sin
   objeto y pasos con objeto, y entregas de hace mucho junto a pasos
   recientes. La red no olvida una fase mientras practica la otra.
3. **Aprovecha mejor la experiencia.** Entregar es un suceso raro al
   principio. Gracias a la memoria, cada entrega se repasa muchas veces.

### 3.4 Retornos a 3 pasos y red objetivo

**Retornos a 3 pasos.** El objetivo con el que se corrige q̂(s, a) usa 3
recompensas reales y después la estimación de la red:

```
y = r1 + γ·r2 + γ²·r3 + γ³·max_a' q̂_objetivo(s4, a')     (sin el último término si el episodio terminó antes)
```

Con un solo paso, como en el Q-learning básico, una recompensa tarda muchas
actualizaciones en "viajar" hacia atrás por el camino. Con 3 viaja 3 veces más
rápido. Es la idea de las **trazas de elegibilidad**: el λ-retorno es una
media de retornos a n pasos. Las trazas propiamente dichas no encajan con
aprender de transiciones sueltas sacadas al azar, y por eso se usan los
retornos a n pasos.

**Red objetivo.** La parte `max q̂_objetivo` se calcula con una **copia
congelada** de la red, que solo se actualiza cada 2000 pasos. Si se usara la
misma red que se está corrigiendo, el objetivo cambiaría con cada
actualización y el aprendizaje se volvería inestable: sería como perseguir
algo que se mueve.

**El resto:** la pérdida es la de Huber, que con errores grandes castiga menos
que el cuadrado del error y evita saltos bruscos. El optimizador es Adam
(lr = 5·10⁻⁴) y el gradiente se recorta a norma 10.

### 3.5 El truco del currículo: inicios exploratorios

**El problema.** Incluso con la recompensa final, el agente seguía sin
aprender a entregar. Al mirar dentro de la red vimos la causa: el valor que
daba a "soltar" **dentro de la zona** era de **−93**, cuando lo correcto es
+100. El motivo:

- Soltar vale −100 en casi todo el mapa. El agente lo prueba muchas veces y
  lo aprende enseguida.
- Para descubrir el +100, tiene que llegar a la zona *llevando un objeto*.
  Con salidas normales, eso casi no pasa al principio.
- La red **generaliza**: estados parecidos tienen valores parecidos. Así que
  extendió "soltar = desastre" también a la zona, y nunca intentaba soltar
  allí. Sin intentarlo, nunca descubría que valía +100. Es un círculo
  vicioso.

**La solución.** En el entrenamiento, **la mitad de los episodios empiezan con
un objeto ya cogido, en un sitio libre al azar del almacén**. Algunos empiezan
cerca o dentro de la zona, así que el agente ve entregas correctas desde el
principio. Es la técnica de los *inicios exploratorios* (Sutton y Barto,
§5.3): hacer que todos los estados tengan alguna probabilidad de ser el inicio
de un episodio.

![Currículo](../figuras/entorno2/06_curriculo.png)

*Dos entrenamientos idénticos de 100 000 pasos, salvo el currículo. El mapa
muestra lo que la red cree que vale soltar en cada punto, llevando el objeto.
Sin currículo, la zona sigue en rojo (−68). Con currículo, ha aprendido el
+100 (azul, +102).*

Resultados con 400 000 pasos:

- **Con currículo:** 92,9 % de éxito y 40,8 pasos.
- **Sin currículo:** 85,9 % y 49,7 pasos. También acaba aprendiendo, pero más
  tarde y con caminos peores.

**¿Está permitido?** Sí:

- Es **un solo agente y una sola red**. Solo cambia *desde dónde empiezan* los
  episodios de entrenamiento.
- **No se modifica `env.py`.** Se hace `reset` junto a un objeto, se ejecuta
  "coger" y se coloca al agente en el sitio elegido. Es un estado al que el
  agente podría llegar jugando normalmente.
- **La evaluación usa siempre salidas normales.**

### 3.6 Cómo se elige y se evalúa el agente

- **Validación:** cada 10 000 pasos, el agente se evalúa sin exploración en
  **100 salidas fijas** (semilla 2627), y se guarda el mejor modelo.
- **Test final:** **1000 salidas distintas** (semilla 2026), que no se usaron
  ni para entrenar ni para elegir.
- **Resultado del agente presentado:** **98,8 % de entregas**, 0,5 % de
  choques, 0 % de sueltas fuera y 40,7 pasos de media, frente a 37,4 del
  óptimo.
