# Presentación: contenido

Aquí se reúne el **contenido** de la presentación (qué decir y qué enseñar)
antes de diseñarla. Cada parte va en su propio archivo, para que cada uno
pueda escribir la suya a la vez sin conflictos en git. Cuando estén todas, se
monta con ellas una única presentación coherente.

## Qué piden las pautas

Fuente: [docs/P3_pautas_proyecto_2627.pdf](../docs/P3_pautas_proyecto_2627.pdf), §2.

- **8 minutos como máximo, y se aplica de forma estricta.** Después hay un
  turno de preguntas individual a cada miembro.
- **Secciones que se evalúan:**
  1. Introducción (muy breve).
  2. Resultados de la sesión 1 (opcional).
  3. Metodología para resolver los entornos de la sesión 2.
  4. Definición del MDP e hiperparámetros.
  5. Resultados del entrenamiento: métricas y gráficas.
  6. Resultados de la evaluación: métricas y **vídeos**.
  7. Conclusiones: resultados, dificultades y posibles mejoras.
- **Métricas que sugieren:** recompensa media, duración media de los
  episodios, % de éxitos y % de choques.
- El cuaderno de laboratorio ([CUADERNO.md](../CUADERNO.md)) se entrega el
  mismo día.

## Archivos

| Archivo | Parte | Quién | Estado |
|---|---|---|---|
| [intro_y_cierre.md](intro_y_cierre.md) | Introducción y conclusiones | por decidir | vacío |
| [E1.md](E1.md) | Entorno 1 (y, opcionalmente, la sesión 1) | por decidir | vacío |
| [E2.md](E2.md) | Entorno 2 | Santi | vacío |
| [E3.md](E3.md) | Entorno 3 | Pablo | hecho |

## Reparto de tiempo (propuesta, a decidir)

| Parte | Tiempo |
|---|---|
| Introducción | 0:30 |
| E1 | 1:00 |
| E2 | 3:00 |
| E3 | 2:00 |
| Conclusiones | 1:00 |
| **Total** | **7:30** (30 s de margen) |

El E2 se lleva más tiempo porque ahí está casi todo el diseño: variables,
recompensa, DQN y currículo. El E3 se apoya en él.

## Plantilla de cada parte

Copiad estos apartados. Los que no apliquen a vuestra parte se pueden quitar.

1. **Mensaje clave:** una frase. Lo que tiene que recordar el tribunal.
2. **Tiempo:** cuánto ocupa.
3. **Metodología, MDP e hiperparámetros:** estados, acciones, recompensa,
   $\gamma$, algoritmo y lo que cambia respecto a la parte anterior.
4. **Entrenamiento:** métricas y gráficas.
5. **Evaluación:** métricas y vídeo.
6. **Dificultades y mejoras:** material para las conclusiones, incluidos los
   experimentos que no funcionaron.
7. **Guion orientativo:** lo que se diría, en pocas frases.
8. **Preguntas probables:** con su respuesta corta, para las preguntas
   individuales.
9. **Figuras y archivos:** la ruta en el repo de cada cosa que se enseña, y
   las que faltan por hacer.

## Convenciones

- **Contenido, no diseño.** El diseño se hace al final, todo junto.
- **Fórmulas en LaTeX** (`$...$` en línea, `$$...$$` en bloque); GitHub las
  muestra.
- **Cada cifra con su origen** (archivo o script), para poder defenderla en
  las preguntas.
- **Test:** 1000 salidas con semilla 2026. **Validación:** 100 salidas con
  semilla 2627. La cifra que se presenta es la de test.
