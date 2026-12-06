# Matemáticas y algoritmos de WallyVision AI Lab

Este documento describe exactamente lo que implementa el código. Las similitudes no son probabilidades
calibradas; se usan para ordenar y verificar candidatos.

## 1. Notación

- `I` imagen de búsqueda; `T` imagen de referencia del objeto.
- `r` una región rectangular `(x0, y0, x1, y1)`.
- `f_i(r) ∈ [0,1]` similitudes de color (C), textura (T), forma (F) y semántica (S).
- `w_i` pesos configurables; `V(r) ∈ [0,1]` penalización por inhibición de retorno.
- `IoU` intersección sobre unión de dos cajas.

## 2. Motor A — correlación normalizada multiescala

Para cada escala `s` se redimensiona la referencia a `T_s` y se calcula la respuesta densa

```text
R_s(x,y) = TM_CCOEFF_NORMED( I, T_s )(x,y)
```

OpenCV implementa la correlación cruzada normalizada con media restada:

```text
R(x,y) = Σ_{u,v} [I(x+u,y+v) − Ī_{x,y}][T(u,v) − T̄]
         / sqrt( Σ [I(x+u,y+v) − Ī_{x,y}]² · Σ [T(u,v) − T̄]² )
```

La ventana de búsqueda es de tamaño `|T_s|`, con desplazamiento de muestreo `stride` y max-pooling dentro de
cada celda para no perder el máximo entre muestras. Se recogen los mejores candidatos por escala, se convierten a
coordenadas originales y se aplica NMS:

```text
NMS: se conserva la caja de mayor score si IoU(caja, ya_conservada) ≤ nms_iou
```

El motor registra el número de posiciones evaluadas, píxeles y comparaciones aproximadas. La respuesta densa se
resume en un mapa de calor. Es el baseline clásico; no usa atención.

## 3. Motor B — atención cromática y textura

### 3.1 Color

Histograma HSV conjunto `H-S` de 18×8 bins y histograma LAB 3D de 6×6×6 bins, normalizados L1. La similitud es

```text
d_B(h1,h2) = sqrt( 1 − Σ_i sqrt(h1_i · h2_i) )      (distancia de Bhattacharyya de OpenCV)
C_hist = 1 − d_B ∈ [0,1]
C = 0.55 · C_HSV + 0.45 · C_LAB
```

Además se genera un mapa denso por retroproyección del histograma HSV y bordes.

### 3.2 Textura

LBP de 8 vecinos, código

```text
LBP(x,y) = Σ_{p=0}^{7} 1[I_p ≥ I_c] · 2^p
```

Histograma de 256 bins normalizado. La similitud es `1 − Bhattacharyya`. HOG usa ventana 64×64, celdas 8×8,
bloques 16×16, stride 8 y 9 bins de orientación. La similitud HOG es

```text
hog_sim = (cos(h1,h2) + 1) / 2
T = 0.55 · LBP_sim + 0.45 · hog_sim
```

### 3.3 Forma

Cuadrícula de densidad de bordes Canny de 8×8, momentos de Hu del contorno mayor, relación de aspecto:

```text
F = 0.50 · (cos(edge_grid_1, edge_grid_2)+1)/2
  + 0.25 · (1 − mean|Hu_1 − Hu_2|/30)
  + 0.25 · exp(−|ln(aspecto_1/aspecto_2)|)
```

### 3.4 Propuesta y verificación

El mapa denso combina retroproyección de color, LBP, bordes y NCC de plantilla. Se muestrean celdas con stride,
se eligen las mejores por escala, se extraen descriptores precisos de cada ventana candidata y se calcula

```text
score_B = 0.42 · NCC + 0.33 · descriptor + 0.25 · mapa_denso
descriptor = Σ w_i f_i / Σ w_i,  i ∈ {C,T,F}
```

Luego se aplica NMS y el umbral de aceptación configurado.

## 4. Motor C — correspondencia geométrica

1. Detección SIFT (por defecto) u ORB de hasta `max_features` puntos.
2. BFMatcher KNN (`k=2`).
3. Ratio test de Lowe: se conserva el match si

```text
d(m_1) < ratio · d(m_2),   ratio ∈ [0.45, 0.95]
```

4. Homografía con RANSAC:

```text
[x', y', 1]^T ~ H [x, y, 1]^T
```

Se estiman hasta 3 hipótesis, retirando los inliers de cada una. Se acepta una homografía si:

- inliers ≥ `min_matches`;
- área proyectada en rango razonable;
- cuadrilátero convexo;
- escala relativa en `[0.28, 2.8]`;
- relación de aspecto compatible con la referencia.

El score es una mezcla de proporción de inliers, número de inliers y similitud de escala:

```text
score_C = clip(0.58 · inlier_ratio + 0.27 · min(1, inliers/30) + 0.15 · exp(−|ln escala|), 0, 1)
```

Con pocos puntos o geometría inconsistente se devuelve `OBJETO NO ENCONTRADO` con el motivo; no se inventa una caja.

## 5. Motor D — embeddings DINOv2

1. Propuestas baratas: retroproyección HSV + densidad de bordes; se seleccionan las 48 ventanas más prometedoras.
2. Para cada ventana se extrae un embedding DINOv2 Small ONNX en CPU, con normalización ImageNet.
3. Se normaliza L2 y se calcula coseno:

```text
cos(a,b) = (a·b) / (||a|| ||b||) ∈ [−1,1]
similitud_mostrada = (cos + 1)/2
```

Se acepta si `cos ≥ threshold`. La caché LRU indexa por hash de la región y se reporta `hits/misses`. No existe
conversión a probabilidad. Si falta el modelo se devuelve `unavailable` y cero detecciones.

## 6. Motor E — WallyVision bioinspirado

### 6.1 Memoria visual de la referencia

Se extraen histogramas HSV y LAB, LBP, HOG, cuadrícula de bordes, momentos de Hu, descriptores ORB/SIFT y,
opcionalmente, un embedding DINOv2 Small.

### 6.2 Periferia y Quadtree

La imagen se reduce a `resize_width` (por defecto 640 px). Se construye una rejilla inicial
`initial_grid_x × initial_grid_y` y cada región se subdivide en 4 hijos mientras su prioridad sea prometedora,
hasta `max_depth` o un lado mínimo `min_side`.

### 6.3 Mapa de prioridad

Para cada región disponible:

```text
P(r) = (Σ_{i∈A} w_i f_i(r)) / (Σ_{i∈A} w_i) − (w_v / (Σ_{i∈A} w_i + w_v)) · V(r)
```

- `A` contiene solo features disponibles y con peso > 0. Si DINOv2 falta, S se elimina de A y su peso se
  redistribuye entre C/T/F.
- `f_i` ya está normalizado en `[0,1]` (Bhattacharyya, coseno reescalado, etc.).
- `V(r)` es la máxima proximidad gaussiana a visitas previas:

```text
V(r) = max_{q∈visitadas} exp( −||centro(r) − q||² / (2ρ²) )
ρ = ior_radius · diag(periferia)
```

En ablación `no_ior`, `w_v = 0` y no se aplica V. En `no_color/no_texture/no_embeddings` se elimina la feature
correspondiente tanto del numerador como del denominador.

### 6.4 Fovea y cola de prioridad

Antes de agotar el Quadtree se construye una etapa foveal barata con el motor B a resolución reducida y se
verifican sus mejores propuestas. Después, las regiones periféricas se procesan con un max-heap (heapq con
prioridades negativas). Con probabilidad `ε` se explora una región aleatoria de la cola en lugar del máximo
(ε-greedy). La parada temprana se reserva para verificaciones con NCC y descriptores suficientemente fuertes.

### 6.5 Verificación progresiva

Para una hoja candidata se busca localmente la plantilla de referencia escalada en un ROI ampliado. Se prueban
varias escalas y se calcula NCC local. Después se extraen descriptores de la caja refinada.

```text
score_E = 0.55 · NCC
        + 0.32 · descriptor_C/T/F
        + 0.13 · prioridad
```

Se acepta si:

```text
score_E ≥ threshold
NCC ≥ min_template_ncc            (por defecto 0.32)
descriptor ≥ min_descriptor       (por defecto 0.55)
sin duplicado con IoU > nms_iou
```

Estas compuertas evitan aceptar un candidato basado solo en textura genérica. No son probabilidades.

### 6.6 Terminación

El motor devuelve uno de estos estados:

- `accepted_confident`: una verificación fuerte permite parar antes;
- `region_budget`: se agotó `region_budget`;
- `time_budget`: se agotó `time_budget_ms`;
- `all_frontier_examined`: cola vacía;
- cancelación del usuario (`RunCancelled`);
- `not_found` si ninguna verificación supera las compuertas.

Cada resultado incluye todas las regiones con estado (`queued`, `split`, `verifying`, `accepted`, `discarded`),
la traza temporal, pendientes, descartadas, verificación y motivo.

## 7. Generador sintético Python (benchmark)

1. Fondo con gradiente, ruido y retícula.
2. Objetos vectoriales de 6 tipos (personaje, mochila, vehículo, frasco, herramienta, mueble), colores y tamaños
   variados; distractores similares con camisa a rayas.
3. Objetivo único: personaje con gorro de borla, gafas, camisa a rayas, bufanda de cuadros y estrella; caja real
   calculada por máscara de tinta.
4. Oclusión: parte de los distractores se dibuja después del objetivo; se estima visibilidad por solapamiento.
5. Fotometría: ganancia, sesgo, desenfoque, ruido gaussiano y viñeta, con semilla reproducible.
6. Exporta JSON nativo, COCO y YOLO.

El generador Three.js del frontend sigue el mismo contrato, usando `InstancedMesh` para sostener 3000 objetos.

## 8. Métricas

Para una imagen con `G` objetivos y detecciones aceptadas `D`:

```text
IoU(caja_a, caja_b) = |A∩B| / |A∪B|
```

- **TP**: detección aceptada con IoU ≥ 0.5 con un objetivo no emparejado.
- **FP**: detección aceptada sin objetivo o duplicada.
- **FN**: objetivo sin TP.
- **Precision** = TP / (TP + FP)
- **Recall** = TP / (TP + FN)
- **F1** = 2PR / (P + R)
- **IoU medio** = media de IoU de los TP.
- **AP**: interpolación de todos los puntos de la curva precisión–recall, ordenando predicciones por score.
- **mAP**: no informativo con una sola clase; se devuelve `null` y se documenta.
- **Latencia**: tiempo de pared del backend; mediana, p95 y desviación estándar.
- **RAM**: RSS del proceso antes/después y delta.
- **Regiones, píxeles, comparaciones**: contadores del motor, no estimaciones de la UI.

El split se define por semilla: las primeras mitades son calibración y el resto evaluación. Las escenas sin
objetivo miden falsos positivos. La caché fría se fuerza limpiando la caché antes de cada ejecución; la caliente
reutiliza los embeddings ya calculados.

## 9. Ablaciones

| ID | Cambio | Efecto esperado |
|---|---|---|
| `all` | todas las features | referencia |
| `no_color` | C eliminada | menor guía cromática |
| `no_texture` | T eliminada | menor guía de textura |
| `no_embeddings` | S eliminada | menor semántica; más rápido si el modelo estaba activo |
| `no_quadtree` | sin subdivisión | menos coste, cajas más gruesas y menos recall |
| `no_ior` | V = 0 | posible re-visita y más coste |
| `no_exploration` | ε = 0 | menos exploración, riesgo de falso negativo |

Un delta positivo de F1 significa mejora; un delta negativo de latencia significa que la ablación fue más rápida.
Ambos se reportan sin ocultar resultados.
