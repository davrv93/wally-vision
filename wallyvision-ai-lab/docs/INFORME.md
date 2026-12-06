# Informe de resultados — WallyVision AI Lab

**Fecha de ejecución:** 2026-11-25 (America/Lima)
**Versión:** 1.0.0
**Entorno:** macOS 15.1 arm64, Apple Silicon, 12 CPUs, Python 3.12.14, OpenCV 4.10.0, NumPy 2.1.3.
**Procesamiento:** CPU local. No se usó GPU dedicada ni API externa.
**Artefactos:** [`reports/benchmark/`](../reports/benchmark) y [`reports/ablations/`](../reports/ablations).

> Este informe describe **solo** los escenarios sintéticos y el protocolo de este repositorio. No es una
> afirmación de rendimiento sobre ¿Dónde está Wally? original ni sobre fotografía real.

## 1. Resumen ejecutivo

Se ejecutaron 128 búsquedas reales (16 escenas × 4 motores × 2 modos de caché) con 0 errores, separando 2 semillas
de calibración y 2 de evaluación. Los resultados **no confirman** la hipótesis de que WallyVision (motor E) sea
superior en precisión o eficiencia con el umbral compartido de 0.40:

- **C · Geometría** fue el motor más rápido (mediana 53 ms en evaluación) y no produjo falsos positivos, pero su
  recall fue bajo: 0.286. Falla en densidades altas.
- **A · Exhaustiva** también tuvo precisión 1.0 y un recall de 0.143; la correlación de plantilla es muy sensible
  a rotación, escala y oclusión.
- **B · Apariencia** logró el mejor equilibrio de recall (0.429) pero con precision 0.231: muchos falsos positivos,
  especialmente a 100 distractores.
- **E · WallyVision** logró el mismo recall que B (0.429), más falsos positivos (26 en evaluación), el mejor IoU
  medio de sus aciertos (0.804) y la mayor latencia (mediana 1507 ms con DINOv2 disponible). **No reduce el coste
  frente a los clásicos en este protocolo.**
- A 1000 y 3000 distractores, casi todos los motores pierden el objetivo. El mejor resultado puntual lo obtuvo E a
  1000 distractores (F1 0.22), a costa de 12 FP.
- Las ablaciones muestran que **quitar embeddings semánticos y textura mejoró F1 y redujo latencia** en esta
  muestra, y que `no_quadtree` alcanzó F1 1.0 pero fue más lento. La muestra de ablación es pequeña (6 escenas), por
  lo que son resultados exploratorios, no concluyentes.

## 2. Protocolo

| Parámetro | Valor |
|---|---|
| Escenas | 16: densidades 100, 500, 1000 y 3000 distractores × 4 semillas |
| Semillas | 1101, 2202 (calibración); 3303, 4404 (evaluación) |
| Resolución | 960 × 600 |
| Motores | A exhaustive, B appearance, C geometry (SIFT), E bioinspired |
| DINOv2 | Disponible durante toda la ejecución (Small ONNX, 84.4 MB; warm-up 631.5 ms) |
| Umbral | 0.40 compartido |
| Caché | fría y caliente, cada escena ejecutada en ambos modos |
| Escenas sin objetivo | 2 escenas (una en calibración, una en evaluación) |
| Repeticiones | 1 por combinación |
| Total | 128 ejecuciones; 0 errores; 227.9 s de pared |
| Hardware | CPU Apple Silicon, 12 núcleos, sin GPU |

Las etiquetas reales solo se usaron para puntuar. La API de búsqueda nunca las recibe. Los motores se ejecutaron
sobre la misma imagen y referencia que el evaluador.

### Criterio de emparejamiento

Una detección aceptada es TP si su IoU con el objetivo es ≥ 0.5. Detecciones adicionales son FP; un objetivo sin
detección es FN. AP se calcula sobre las predicciones aceptadas de la clase `wally`. mAP se reporta N/A porque hay
una sola clase.

## 3. Resultados principales — split de evaluación

8 imágenes de evaluación por motor (4 densidades × 2 semillas), con dos cachés; la tabla mezcla cachés para las
métricas de detección, que son idénticas entre fría y caliente en A/B/C y en E.

| Motor | Precision | Recall | F1 | AP | IoU (TP) | TP/FP/FN | Latencia mediana | p95 | σ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Exhaustiva | 1.000 | 0.143 | 0.250 | 0.143 | 0.767 | 2/0/12 | 281 ms | 283 ms | 1.3 ms |
| B · Apariencia | 0.231 | 0.429 | 0.300 | 0.339 | 0.764 | 6/20/8 | 372 ms | 383 ms | 9.5 ms |
| C · Geometría | 1.000 | 0.286 | 0.444 | 0.286 | 0.691 | 4/0/10 | 53 ms | 58 ms | 2.8 ms |
| E · WallyVision | 0.188 | 0.429 | 0.261 | 0.276 | 0.804 | 6/26/8 | 1507 ms | 1792 ms | 231.8 ms |

### Calibración vs. evaluación

| Motor | P cal | R cal | F1 cal | P eval | R eval | F1 eval |
|---|---:|---:|---:|---:|---:|---:|
| A · Exhaustiva | 1.000 | 0.429 | 0.600 | 1.000 | 0.143 | 0.250 |
| B · Apariencia | 0.625 | 0.714 | 0.667 | 0.231 | 0.429 | 0.300 |
| C · Geometría | 1.000 | 0.429 | 0.600 | 1.000 | 0.286 | 0.444 |
| E · WallyVision | 0.455 | 0.714 | 0.556 | 0.188 | 0.429 | 0.261 |

Las diferencias entre calibración y evaluación son grandes, señal de que 8 imágenes de evaluación son pocas y de
que el umbral compartido no está ajustado a cada escala de score. No se ajustó ningún parámetro con evaluación.

## 4. Resultados por densidad (evaluación)

Formato: `TP/FP/FN · F1`.

| N | A | B | C | E |
|---|---|---|---|---|
| 100 | 2/0/2 · 0.67 | 4/18/0 · 0.31 | 4/0/0 · 1.00 | 4/0/0 · 1.00 |
| 500 | 0/0/2 · 0.00 | 2/2/0 · 0.67 | 0/0/2 · 0.00 | 0/6/2 · 0.00 |
| 1000 | 0/0/4 · 0.00 | 0/0/4 · 0.00 | 0/0/4 · 0.00 | 2/12/2 · 0.22 |
| 3000 | 0/0/4 · 0.00 | 0/0/4 · 0.00 | 0/0/4 · 0.00 | 0/8/4 · 0.00 |

Observaciones:

- A 100 distractores, C y E obtienen F1 1.0; E lo hace con ~20× más latencia.
- A 500, B es el único con F1 > 0 (0.67), con 2 FP.
- A 1000, E recupera 2 objetivos, pero con 12 FP; ningún motor clásico detecta.
- A 3000, ningún motor acepta una caja correcta; E produce 8 FP. El objetivo no está enterrado (solo hay un
  pequeño número controlado de oclusores), pero la escena sigue siendo difícil para las features elegidas.

El generador fue corregido para no sepultar el objetivo con el 10 % de distractores posteriores; esta versión
(final) es la que produjo los resultados anteriores. Una ejecución anterior con ese defecto no se usa en este
informe.

## 5. Coste computacional

| Motor | Regiones mediana | Píxeles mediana | Comparaciones medianas | RAM RSS mediana | feature ms | inference ms |
|---|---:|---:|---:|---:|---:|---:|
| A · Exhaustiva | 53 901 | 4 032 000 | 3 069 874 722 | 506 MB | 0 | 275 |
| B · Apariencia | 15 956 | 2 880 000 | 28 146 384 | 543 MB | 6 | 358 |
| C · Geometría | 0 (keypoints) | 576 000 | 25 (matches) | 469 MB | 49 | 1 |
| E · WallyVision | 140 | 539 200 | 282 800 | 480 MB | 1208 | 86 |

E reduce píxeles y regiones frente a A, pero su etapa foveal + verificaciones + embeddings semánticos encarecen la
latencia. El número de píxeles de C no es comparable con los mapas densos de A/B; A y B ejecutan correlación densa
aunque solo registren una muestra de ventanas.

## 6. Caché fría vs. caliente

| Motor | fría mediana | caliente mediana | fría p95 | caliente p95 | Δ mediana |
|---|---:|---:|---:|---:|---:|
| A · Exhaustiva | 281 ms | 281 ms | 283 ms | 283 ms | +0 ms |
| B · Apariencia | 372 ms | 369 ms | 383 ms | 399 ms | −3 ms |
| C · Geometría | 54 ms | 52 ms | 60 ms | 64 ms | −1 ms |
| E · WallyVision | 1582 ms | 1382 ms | 1820 ms | 1565 ms | −201 ms |

La caché solo tiene un efecto real en E cuando DINOv2 está disponible; A/B/C no usan embeddings. El warm-up del
modelo se hizo antes de medir para no atribuir la carga inicial a la primera escena.

### Caso de estudio aislado del motor D (DINOv2)

En la escena `n100_s3303_r0` (960×600, 100 distractores), con `threshold = 0.80`:

| Modo | Latencia | Detecciones aceptadas | Mejor IoU con GT | Cache hits/misses |
|---|---:|---:|---:|---:|
| fría | 3828 ms | 0 | 0.000 | 0 / 48 |
| caliente | 30 ms | 0 | 0.000 | 48 / 0 |

La caché reduce la latencia en dos órdenes de magnitud (48 embeddings), pero el motor no encontró el objetivo en
esta escena dentro de las propuestas evaluadas. En la escena de demostración, umbrales bajos (0.4–0.5) aceptaban
muchas ventanas con coseno 0.6–0.83; el coseno no está calibrado como probabilidad. Por eso D **no se incluyó** en
el benchmark principal de cuatro motores y se reporta como funcionalidad opcional con limitaciones explícitas.

## 7. Ablaciones

6 escenas (100, 500 y 1000 distractores × 2 semillas), caché fría, misma configuración base, DINOv2 disponible.
Este es un experimento exploratorio con muestra pequeña (6 imágenes), no una prueba definitiva.

| Configuración | Precision | Recall | F1 | AP | Latencia mediana | p95 | Regiones | ΔF1 vs all | Δlatencia |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 1.000 | 0.667 | 0.800 | 0.667 | 1785 ms | 2137 ms | 80 | — | — |
| no_color | 0.400 | 1.000 | 0.571 | 0.757 | 1774 ms | 1991 ms | 140 | −0.229 | −11 ms |
| no_texture | 1.000 | 0.833 | 0.909 | 0.833 | 1690 ms | 1874 ms | 116 | +0.109 | −95 ms |
| no_embeddings | 1.000 | 0.833 | 0.909 | 0.833 | 603 ms | 710 ms | 80 | +0.109 | **−1181 ms** |
| no_quadtree | 1.000 | 1.000 | 1.000 | 1.000 | 2091 ms | 2438 ms | 20 | +0.200 | +306 ms |
| no_ior | 1.000 | 0.833 | 0.909 | 0.833 | 1790 ms | 2005 ms | 80 | +0.109 | +6 ms |
| no_exploration | 1.000 | 0.667 | 0.800 | 0.667 | 1852 ms | 2017 ms | 80 | 0.000 | +68 ms |

Interpretación cautelosa:

- **La semántica DINOv2 no ayudó** en esta muestra: `no_embeddings` mejoró F1 y redujo la latencia de ~1.8 s a
  ~0.6 s. Es un resultado negativo que se conserva.
- **Sin textura** también mejoró F1, lo que sugiere que T añadió ruido o falsos positivos con estos objetos.
- **Sin color** empeoró claramente la precisión y el F1; el color sí aportó en este dataset.
- **Sin Quadtree** obtuvo F1 1.0 pero fue más lento: verificar regiones iniciales grandes cuesta más que subdividir.
- **Sin IOR** no empeoró; **sin exploración** no cambió F1. No hay evidencia aquí de que IOR/ε aporten.
- Al ser 6 imágenes, los intervalos son amplios. No se debe generalizar a partir de estas diferencias.

## 8. Qué demuestra y qué no

### Demostrado dentro de este protocolo

- Todos los motores ejecutan sobre imágenes reales codificadas, producen cajas, trazas y métricas verificables.
- La geometría local (SIFT + RANSAC) es muy precisa y rápida cuando hay keypoints suficientes, pero falla con
  pocos puntos y a densidades altas.
- La apariencia (B) recupera más objetivos que A/C a costa de falsos positivos.
- E reduce regiones/píxeles frente a A, pero **no** reduce latencia frente a B/C en esta configuración, y su
  precisión es baja con el umbral compartido.
- Las ablaciones contradicen la utilidad de S (DINOv2) y de T en esta muestra; no hay superioridad de la
  combinación completa.

### No demostrado

- Superioridad de WallyVision en imágenes reales o en ilustraciones de Wally.
- Calibración probabilística de scores.
- Beneficio de IOR o de la exploración ε (los deltas son nulos dentro del ruido).
- Generalización del umbral 0.40 entre motores.
- mAP con múltiples clases.
- Que el motor D sea competitivo; su coseno necesita calibración y propuestas mejores.

## 9. Amenazas a la validez

1. **Muestra pequeña:** 8 imágenes de evaluación y 6 de ablación. Alta varianza; los intervalos no se reportan
   porque no se hicieron repeticiones suficientes.
2. **Umbral compartido:** los scores no son comparables entre motores. No se hizo calibración automática por motor;
   ese es el principal trabajo pendiente.
3. **Sesgo sintético:** fondos claros, un objetivo de alto contraste y distractores generados por reglas. Los
   resultados pueden no transferirse.
4. **Una sola clase:** mAP no es informativo.
5. **Latencia dependiente del hardware y de la carga:** los números son de este Mac; la carga del sistema (incluida
   la descarga/ejecución opcional del modelo) puede afectar milisegundos. La comparación relativa dentro de la
   misma sesión es más fiable que valores absolutos.
6. **DINOv2 opcional:** la disponibilidad del modelo cambia el comportamiento de E (features semánticas) y puede
   no ser reproducible si no se descarga. El informe declara que estuvo disponible.
7. **Oclusión controlada:** el generador final coloca pocos oclusores parciales, pero las cajas GT no distinguen la
   parte visible de la ocluida.

## 10. Reproducción

```bash
# 1. Entorno
./scripts/install.sh
backend/.venv/bin/python scripts/download_models.py   # opcional, para D y S

# 2. Pruebas
cd backend && .venv/bin/python -m pytest -q && cd ..
cd frontend && npm run build && cd ..

# 3. Benchmark final (aprox. 4 min en este equipo)
backend/.venv/bin/python scripts/run_benchmark.py \
  --engines exhaustive appearance geometry bioinspired \
  --counts 100 500 1000 3000 --seeds 1101 2202 3303 4404 \
  --width 960 --height 600 --threshold 0.4 --out reports/benchmark

# 4. Ablaciones
backend/.venv/bin/python scripts/run_ablations.py \
  --counts 100 500 1000 --seeds 401 503 --out reports/ablations
```

Los CSV conservan una fila por escena/ejecución. Los JSON contienen la configuración, las predicciones, el
entorno y el resumen. El dashboard de Benchmark reproduce estas métricas y permite exportarlas.

## 11. Archivos de resultados

- `reports/benchmark/summary.json` — resumen agregado y entorno.
- `reports/benchmark/benchmark.csv` — 128 filas con latencias, regiones, TP/FP/FN y cajas.
- `reports/benchmark/benchmark.json` — resultado completo.
- `reports/benchmark/scenes/` — escenas con ground truth en JSON, COCO y YOLO.
- `reports/ablations/ablations.csv` y `.json` — 42 filas de ablación.

## 12. Próximos pasos recomendados

1. Calibrar el umbral por motor en el split de calibración y evaluar una sola vez en el holdout.
2. Repetir con más semillas (≥20) y reportar intervalos de confianza/bootstrap.
3. Probar el sistema con un corpus real de ilustraciones y fotos etiquetadas.
4. Añadir rotaciones explícitas a A y a la verificación de E.
5. Mejorar las propuestas de D y calibrar el coseno; probar MobileNetV3/CLIP como alternativas.
6. Reducir coste de E: desactivar S por defecto si no aporta, cachear mapas de forma y limitar la fovea.
7. Implementar mAP real con más clases y escenas multi-objetivo.
