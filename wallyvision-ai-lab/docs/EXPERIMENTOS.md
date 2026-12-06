# Guía de experimentación para estudiantes

## 1. Objetivo

Aprender a comparar algoritmos de búsqueda visual sin confundir una demo con un experimento. La pregunta central:

> ¿Puede una estrategia de atención + jerarquía reducir latencia/coste sin degradar demasiado la precisión?

La respuesta no está asumida. Debes medir y reportar, incluyendo resultados adversos.

## 2. Preparación

```bash
./scripts/install.sh
./scripts/run_dev.sh
```

Abre `http://127.0.0.1:5173`. Comprueba el estado de la API en la cabecera y, si quieres usar el motor D:

```bash
backend/.venv/bin/python scripts/download_models.py
```

## 3. Recorrido básico

1. Ve a **Laboratorio**. Se carga una escena de demostración.
2. Pulsa **Seleccionar ROI** y arrastra una zona de la imagen. Observa cómo la búsqueda se restringe a esa ROI.
3. Mantén el motor **E · WallyVision** y pulsa **Ejecutar búsqueda**.
4. Activa/desactiva **calor**, **regiones**, **ventanas** y **top-k**.
5. Usa el **Timeline instrumental**: automático, paso a paso, pausa, reinicio y velocidad. Comprueba que la
   latencia mostrada no cambia al cambiar la velocidad.
6. Repite con los motores A, B y C. Compara la línea de tiempo y las métricas, no solo si aparece una caja.
7. Exporta el JSON del resultado y revisa `metrics`, `trace` y `limitations`.

### Preguntas de observación

- ¿Qué motor encuentra el objetivo con menos regiones evaluadas? ¿Y con menos latencia?
- ¿La caja aceptada coincide con el objeto o incluye contexto?
- ¿Qué ocurre al subir el umbral? ¿Aumentan los FN? ¿Desaparecen los FP?
- ¿La animación se parece al número de regiones que reporta el motor?

## 4. Comparar motores correctamente

1. Selecciona varios motores en **Motores**.
2. No cambies la imagen, la referencia, la ROI ni los parámetros entre ejecuciones.
3. Pulsa **Comparar motores**. Todos se ejecutan sobre el mismo escenario y sus métricas aparecen en la tabla.
4. Selecciona cada pestaña para ver su overlay y sus decisiones.

La comparación justa exige misma entrada y mismo protocolo. Si cambias el umbral entre motores, decláralo y
justifícalo como calibración; no compares a ciegas scores de escalas distintas.

## 5. Generador de escenarios

En **Escenarios**:

1. Fija una semilla. Cambia solo un factor por experimento (p. ej. distractores 100 → 3000).
2. Genera y exporta PNG + JSON/COCO/YOLO.
3. Activa **Etiquetas** para inspeccionar la verdad conocida. Esto es uso del evaluador; no se envía al motor.
4. Envía la escena al laboratorio y ejecuta los motores.

Para reproducir exactamente una escena necesitas la misma semilla y los mismos parámetros (incluido formato).

### Experimento sugerido: densidad

- Semillas: 3 distintas.
- Distractores: 100, 500, 1000, 3000.
- Factores fijos: rotación 35 %, iluminación 25 %, escala 25 %, ruido 1.4, desenfoque 0.35.
- Motores: A, B, C, E.
- Métricas: latencia mediana/p95, regiones, recall, FP.

## 6. Benchmark científico

La pestaña **Benchmark** implementa el protocolo:

1. Define una etiqueta y semillas (p. ej. `1101, 2202, 3303, 4404`).
2. Selecciona densidades y motores.
3. Ejecuta; observa el progreso y cancela si es necesario.
4. Al terminar, cambia entre **Calibración** y **Evaluación**. No ajustes el sistema con las semillas de evaluación.
5. Alterna **Fría** y **Caliente** para ver el efecto de la caché (principalmente DINOv2).
6. Descarga CSV y JSON.

Recuerda:

- Las primeras semillas se reservan para calibración; las siguientes para evaluación.
- Las escenas sin objetivo introducen FP; no las elimines del informe.
- mAP aparece como N/A con una sola clase; es correcto.
- El benchmark sintético no demuestra rendimiento en imágenes reales.

### Análisis mínimo

- Reporta medianas, p95 y desviación estándar; no solo la media.
- Distingue precisión, recall, AP y latencia. Un motor rápido pero con recall bajo no es automáticamente mejor.
- Documenta el hardware y el tamaño de análisis.
- Conserva las filas CSV para auditar los agregados.

## 7. Ablaciones

En **Ablaciones** se ejecutan siete configuraciones con las mismas escenas y caché fría:

1. `all`
2. `no_color`
3. `no_texture`
4. `no_embeddings`
5. `no_quadtree`
6. `no_ior`
7. `no_exploration`

Compara cada fila contra `all`:

- ΔF1 positivo: la ablación mejora (el componente no ayudaba en este protocolo).
- ΔF1 negativo: el componente contribuye a la calidad.
- Δlatencia negativa: la ablación es más rápida.
- Δlatencia positiva: el componente eliminado costaba tiempo.

Escribe una conclusión por componente y una lista de resultados que no esperabas.

## 8. Gamificación

### Humano vs. máquina

- Genera una ronda y haz clic en el objetivo.
- Puntos humano = `max(0, 100 − 1.4·segundos)` si el clic cae en la caja real.
- Después ejecuta WallyVision.
- Puntos máquina = `max(0, 100·IoU − latencia_ms/100)` si la detección aceptada tiene IoU ≥ 0.5.

Compara tiempos y explica por qué el tiempo humano y el tiempo de máquina no son directamente equivalentes
(percepción + clic vs. cómputo).

### Batalla de algoritmos

Los cinco motores compiten sobre la misma escena. El ranking usa el IoU real y, en empate, la latencia.
Un motor sin detección obtiene 0. No hay puntuaciones aleatorias.

### Desafío científico

Modifica los pesos de E y busca el mejor compromiso. El IoU se calcula con la caja real. El récord se guarda
localmente con la configuración. Una puntuación alta con latencia enorme no es un buen compromiso; explica el
trade-off.

## 9. Cómo escribir el informe

Estructura sugerida:

1. Pregunta e hipótesis.
2. Sistema y versión (commit, hardware, fecha).
3. Dataset/escenas y semillas; split calibración/evaluación.
4. Parámetros y umbrales por motor.
5. Resultados (tablas + intervalos/dispersión).
6. Ablaciones.
7. Amenazas a la validez: fondo sintético, una clase, oclusión controlada, posible sesgo de color, coste de CPU.
8. Conclusión y trabajo futuro.

No afirmes causalidad sin ablación. No presentes un coseno como probabilidad. No ocultes FP ni FN.

## 10. Solución de problemas

- **API sin conexión**: ejecuta el backend en el puerto 8000 o usa `scripts/run_dev.sh`.
- **Motor D unavailable**: falta `models/dinov2-small.onnx`; ejecuta `scripts/download_models.py`.
- **Benchmark lento**: reduce densidades, motores o resolución; el generador de 3000 objetos puede tardar.
- **Imagen rechazada**: revisa formato, 16 MB y 40 MP; las imágenes se re-encodifican por seguridad.
- **ROI**: se expresa en píxeles de la imagen original; si dibujas una ROI muy pequeña, el backend la rechaza.
- **Resultados distintos con el mismo seed**: verifica también resolución, parámetros y versión del generador.
