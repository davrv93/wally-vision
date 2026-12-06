# Documentación técnica — ¿Dónde está Wally?

Este documento describe **cómo está construida** la aplicación: capas, clases,
contratos de datos y las decisiones que explican por qué el código es así. Para
el uso diario, empieza por el [README principal](../README.md).

![Diagrama de clases](uml_clases.png)

- Fuente editable del diagrama: [`uml_clases.mmd`](uml_clases.mmd) (Mermaid).
- Renderizador de todas las figuras (Chrome + Mermaid): [`render_diagramas.py`](render_diagramas.py).

---

## 1. Visión general

La aplicación resuelve una pregunta concreta —*¿dónde está Wally en esta
imagen?*— y se organiza en cinco capas con una dirección de dependencia clara:
las interfaces dependen del detector, y el detector depende del modelo y de las
pistas visuales. Ninguna capa de bajo nivel conoce a las de arriba.

| Capa | Módulos | Responsabilidad |
|---|---|---|
| Dominio visual | `wally/sprite.py` | Dibuja a Wally y a los señuelos; define el aspecto canónico. |
| Datos de prueba | `wally/escena.py` | Compone escenas y escribe la verdad conocida (caja real). |
| Detección | `wally/detector.py`, `wally/verificador.py` | Propone candidatos, estima escala, verifica y ordena. |
| Evaluación y aprendizaje | `wally/evaluar.py`, `entrenar_verificador.py` | Métricas, ablación y entrenamiento del verificador. |
| Interfaces | `detectar.py`, `app.py` | CLI y app web local. |

El flujo de datos es siempre el mismo:

```
imagen BGR ──► DetectorWally.analizar() ──► [Deteccion, …] ──► anotar() / JSON / web
                    │
                    ├── mapas de pistas (color, forma)
                    ├── candidatos refinados (escala por periodo de rayas)
                    └── VerificadorWally (HOG + SVM) → peso final
```

---

## 2. Arquitectura del software

### 2.1 Estilo y principios

La aplicación es un **monolito modular** en Python: un paquete (`wally/`) con la
lógica y dos interfaces finas encima. El estilo es un **pipeline por capas** con
dependencias que apuntan siempre hacia el dominio visual:

```
interfaces  →  detección  →  dominio visual
     ↘             ↓
   evaluación   artefactos (modelo, escenas)
```

Reglas que el código respeta y que conviene conservar:

1. `sprite.py` no importa OpenCV ni el detector: sólo dibuja.
2. `detector.py` no sabe nada de HTTP ni de `argparse`.
3. `app.py` y `detectar.py` no implementan visión: sólo orquestan y formatean.
4. El modelo es un **artefacto**, no código: se puede sustituir sin tocar el
   pipeline (si no está, el detector sigue funcionando con las pistas clásicas).
5. El entrenamiento es **offline**; la inferencia nunca escribe el modelo.

### 2.2 Vista de componentes

![Arquitectura de componentes](arquitectura.png)

Fuente editable: [`arquitectura.mmd`](arquitectura.mmd).

| Componente | Responsabilidad | Depende de |
|---|---|---|
| `app.py` | Servidor HTTP local, página y API `/api/detectar` | `DetectorWally`, biblioteca estándar |
| `detectar.py` | Procesa imagen o carpeta, anota y exporta JSON | `DetectorWally`, `anotar` |
| `wally/detector.py` | Propuesta, refinamiento, fusión, NMS | `sprite`, `verificador`, OpenCV |
| `wally/verificador.py` | HOG + SVM; carga y entrena el modelo | `cv2.ml`, modelo en disco |
| `wally/sprite.py` | Aspecto canónico de Wally y señuelos | Pillow |
| `wally/escena.py` | Escenas sintéticas y verdad conocida | `sprite`, Pillow, NumPy |
| `wally/evaluar.py` | Métricas, ablación y tablero | `DetectorWally` |
| `entrenar_verificador.py` | Minería de negativos difíciles y entrenamiento | `detector`, `verificador`, `escena` |

### 2.3 Vista de ejecución

Una petición recorre siempre el mismo camino: los pasos 3–9 son internos de
`DetectorWally.analizar()`, y el paso 8 es la única llamada al verificador.

![Secuencia de una detección](secuencia.png)

Fuente editable: [`secuencia.mmd`](secuencia.mmd).

El reparto de coste explica el diseño: la propuesta (paso 3) consume la mitad del
tiempo, el refinamiento otro tanto y el verificador es despreciable. Por eso se
refinan 80 candidatos pero sólo se verifican 36.

### 2.4 Vista de despliegue

Todo corre en un equipo, sin servicios externos ni telemetría. El servidor se
ata a `127.0.0.1` y elige el primer puerto libre entre 8765 y 8789.

![Despliegue](despliegue.png)

Fuente editable: [`despliegue.mmd`](despliegue.mmd).

| Requisito | Versión | Nota |
|---|---|---|
| Python | 3.12 | Probado también con 3.15 en el sistema, pero el `.venv` es 3.12. |
| OpenCV | 4.x | La 5 retiró `cv2.ml` y `HOGDescriptor`. |
| NumPy, Pillow | recientes | Sólo para generación de escenas y figuras. |
| Navegador | cualquiera | Sólo para la app web; la CLI no lo necesita. |

### 2.5 Vista de datos

```
semilla ──► escena.py ──► PNG + JSON (verdad)
                              │
                              ├──► entrenar_verificador.py ──► modelo .yml + .json
                              │                                    │
                              └──► evaluar.py ──► evaluacion.json   │
                                                                   ▼
imagen ──► DetectorWally.analizar() ◄──────────────── VerificadorWally
                     │
                     └──► Deteccion[] ──► anotar() / JSON / app
```

| Artefacto | Productor | Consumidor | ¿Regenerable? |
|---|---|---|---|
| `modelos/verificador_wally.yml` + `.json` | `entrenar_verificador.py` | `VerificadorWally` | sí, con el script |
| `datos/**/escena_*.png` + `.json` | `wally.escena` | evaluación y entrenamiento | sí, con la misma semilla |
| `salidas/*_anotada.png`, `*_pistas.png`, `tablero.png` | CLI / evaluador | persona | sí |
| `salidas/evaluacion.json` | `wally.evaluar` | persona | sí |

Ningún artefacto se versiona como binario imprescindible: el modelo se puede
reentrenar y las escenas se reproducen por semilla.

### 2.6 Atributos de calidad

| Atributo | Cómo se atiende | Límite conocido |
|---|---|---|
| Rendimiento | ancho de análisis fijo, 24 `matchTemplate`, 36 verificaciones | 4–5 s por imagen de 1600×1000 |
| Escalabilidad de tamaño | normalización a 960 px | personajes de menos de ~50 px |
| Extensibilidad | pistas como mapas sustituibles; verificador desacoplado | cambiar de personaje exige reentrenar |
| Reproducibilidad | semillas fijas; modelo versionado | no hay tests de regresión automáticos |
| Portabilidad | Python 3.12, OpenCV 4, servidor con biblioteca estándar | el render de figuras usa Chrome |
| Observabilidad | cada `Deteccion` expone sus subpuntajes; `--mapas` | sin logging estructurado |
| Privacidad | escucha sólo en `127.0.0.1`, sin llamadas salientes | sin autenticación (uso local) |

### 2.7 Correspondencia entre carpetas y capas

| Capa | Rutas |
|---|---|
| Interfaces | `app.py`, `detectar.py`, `iniciar.command` |
| Detección | `wally/detector.py`, `wally/verificador.py` |
| Dominio visual | `wally/sprite.py` |
| Datos de prueba | `wally/escena.py`, `datos/` |
| Aprendizaje y evaluación | `entrenar_verificador.py`, `wally/evaluar.py`, `modelos/` |
| Documentación | `README.md`, `docs/` |
| Exploración (no API) | `experimentos/` |

---

## 3. Diagrama de clases

El diagrama muestra las clases del dominio y su colaboración. Las clases
`«utility»` agrupan funciones de módulo que no tienen estado propio; se modelan
así para que el diagrama refleje la API real sin inventar objetos.

Relaciones principales:

| Relación | Tipo | Qué significa |
|---|---|---|
| `DetectorWally → Deteccion` | asociación 1..* | Cada análisis produce cero o más detecciones. |
| `DetectorWally → VerificadorWally` | asociación 0..1 | Se carga si existe el modelo; si no, el detector sigue funcionando sin él. |
| `DetectorWally ⇢ WALLY` | dependencia | Usa la instancia canónica como plantilla de forma. |
| `WALLY ⇢ Personaje` | generalización | Wally es un `Personaje` con configuración fija. |
| `GeneradorEscena ⇢ Personaje` | dependencia | Crea señuelos y a Wally para poblar la escena. |
| `Evaluador → DetectorWally` | asociación | Ejecuta el detector sobre el banco de escenas. |
| `Evaluador ⇢ Caso` | dependencia | Agrega cada medición en un `Caso`. |
| `CLI → DetectorWally`, `Handler → DetectorWally` | asociación | Ambas interfaces comparten el mismo detector. |

---

## 4. Referencia de clases

### 4.1 `Personaje` (`wally/sprite.py`)

`@dataclass` de configuración visual. No dibuja: describe *cómo* es un
personaje; `dibujar_personaje` lo materializa.

| Campo | Tipo | Uso |
|---|---|---|
| `piel`, `pelo` | `tuple` RGB | Color de piel y pelo. |
| `camisa_a`, `camisa_b` | `tuple` RGB | Colores base y secundario de la camisa. |
| `patron` | `str` | `lisa`, `rayas_h`, `rayas_v`, `cuadros`, `lunares`. |
| `pantalon`, `zapatos` | `tuple` RGB | Parte inferior. |
| `gorro` | `str` | `ninguno`, `bobble`, `gorra`, `pamela`. |
| `gorro_a`, `gorro_b` | `tuple` RGB | Colores del gorro. |
| `gafas`, `baston` | `bool` | Accesorios distintivos. |
| `brazos` | `str` | `abajo`, `arriba`, `saludo`. |
| `ancho` | `float` | Corpulencia relativa (0.88–1.14 en señuelos). |

**Constante `WALLY`**: instancia con gorro de borla rojo/blanco, camisa a rayas
horizontales, vaqueros, gafas y bastón. Es la referencia que copia la plantilla
de detección.

Funciones asociadas: `dibujar_personaje(cfg, alto) -> Image` (renderiza con
supersampling ×4 y rotación opcional) y `personaje_aleatorio(rng, dificil) ->
Personaje` (genera señuelos, con negativos duros cuando `dificil=True`).

### 4.2 `Deteccion` (`wally/detector.py`)

`@dataclass` inmutable en la práctica: es el contrato de salida del detector.

| Campo | Tipo | Significado |
|---|---|---|
| `x0, y0, x1, y1` | `int` | Caja en coordenadas de la **imagen original**. |
| `puntaje` | `float` | Puntuación final (ya fusionada). |
| `p_forma` | `float` | Correlación de plantilla refinada (CCOEFF). |
| `p_color` | `float` | Máximo de la pista de rayas dentro de la caja. |
| `alto` | `int` | Altura de plantilla usada (px de análisis). |
| `angulo` | `float` | Ángulo ganador (−6°, 0°, 6°). |
| `periodo` | `float` | Periodo vertical medido de las rayas. |
| `fuerza` | `float` | Prominencia del pico espectral (fiabilidad del periodo). |
| `coherencia` | `float` | `exp(-(ln(periodo/esperado)/0.35)²)`; 1 = encaje perfecto. |
| `p_layout` | `float` | NCC del reparto de color (sólo si se calcula). |
| `p_verif` | `float` | Probabilidad del verificador HOG/SVM. |

Propiedades: `caja -> tuple`, `centro -> tuple`. Método `iou(otra) -> float`
para la supresión de duplicados.

### 4.3 `DetectorWally` (`wally/detector.py`)

Orquestador del pipeline. Mantiene una caché de plantillas por
`(región, alto, ángulo)` y carga el verificador de forma perezosa.

**Configuración** (constructor):

| Parámetro | Defecto | Efecto |
|---|---|---|
| `pesos` | `(0.72, 0.28)` | Peso forma/color cuando `modo_fusion="suma"`. |
| `angulos` | `(-6, 0, 6)` | Ángulos probados en el refinamiento. |
| `angulos_mapa` | `(0,)` | Ángulos del mapa grueso (coste ×3 por ángulo). |
| `n_escalas` | `12` | Escalas de la propuesta inicial. |
| `umbral` | `0.40` | Umbral relativo de picos (× máximo del mapa). |
| `normalizar_escala` | `False` | Normaliza cada escala por su percentil 99.9. |
| `modo_fusion` | `"producto"` | `producto` (la forma propone, el color veta) o `suma`. |
| `usar_coherencia` | `True` | Penaliza escalas incoherentes con el periodo. |
| `usar_layout` | `True` | Activa el NCC de color con búsqueda de alineación. |
| `usar_cabeza` | `False` | Añade propuestas de un detector de cabeza. |
| `usar_verificador` | `True` | Usa el SVM si el modelo está presente. |
| `refinar` | `80` | Candidatos que pasan a la fase cara. |

**Métodos públicos**

- `analizar(bgr, top_k=5, mapa_fusion=False)`: devuelve `list[Deteccion]` o
  `(lista, mapas)` para visualización.
- `detectar(bgr, top_k=5)`: alias sin mapas.

**Métodos internos relevantes**

| Método | Qué hace |
|---|---|
| `_mapas(bgr, region)` | Calcula `forma` (template multi-escala) y `color` (bandas), con compuerta de textura. Devuelve también `idx` de escala, cajas de contenido y factores. |
| `_peaks(m, c_n, umbral_rel, limite)` | Máximos locales del mapa fusionado, convertidos a cajas. |
| `_refinar_candidato(feat, centro, alto_est)` | Re-busca posición, escala (±13 %) y ángulo en una ventana pequeña. |
| `_layout_alineado(bgr, caja, radio)` | Prueba desplazamientos y devuelve el mejor NCC de color. |
| `_verificador()` | Carga `VerificadorWally` una vez; `False` si no hay modelo. |

### 4.4 `VerificadorWally` (`wally/verificador.py`)

Clasificador binario Wally / no-Wally sobre un recorte ya encuadrado.

| Elemento | Detalle |
|---|---|
| `hog` | `cv2.HOGDescriptor` con ventana 48×80, celdas 8×8, bloques 16×16, 9 bins. |
| `svm` | SVM lineal (`cv2.ml.SVM_C_SVC`). |
| `signo` | ±1 según la convención interna de OpenCV, guardado en el JSON junto al modelo. |
| `caracteristicas(recorte)` | HOG de los tres canales Lab concatenado (4 860 dimensiones). |
| `entrenar(X, y, C)` | Entrena, calcula el signo y reporta márgenes medios. |
| `guardar(ruta)` | Escribe `.yml` + `.json` con el signo. |
| `puntuar(recorte)` | Sigmoide del margen calibrado. |

El modelo vive en `modelos/verificador_wally.yml` y su metadato en
`modelos/verificador_wally.json`.

### 4.5 `GeneradorEscena` (`wally/escena.py`)

Funciones sin estado que producen el banco de pruebas.

| Función | Salida |
|---|---|
| `generar_escena(semilla, salida, W, H, n_personajes, dificultad)` | PNG + JSON con la caja real. |
| `generar_dataset(n, carpeta, semilla0, dificultad)` | Lista de metadatos. |
| `_fondo(rng, W, H)` | Cielo, mar, arena, sombrillas, toallas, multitud lejana. |
| `_caja_contenido(sprite, x, y)` | Caja del canal alfa (no del lienzo). |

La verdad conocida se obtiene del **canal alfa del sprite ya pegado**, no de
suposiciones geométricas: es exacta al píxel incluso con rotación y oclusión.

### 4.6 `Caso` y `Evaluador` (`wally/evaluar.py`)

`Caso` es una medición: escena, rango en que apareció Wally (1 = primero,
`None` = fuera del top-k), IoU, puntaje, tiempo y metadatos. Propiedades
`acierto1` / `acierto3` evitan repetir comparaciones en el resumen.

`Evaluador` agrupa `iou(a, b)`, `evaluar_carpeta(...)`, `resumir(casos)` y
`variantes()` (las configuraciones de la ablación).

### 4.7 Interfaces

| Clase / script | Rol |
|---|---|
| `Handler` (`app.py`) | `BaseHTTPRequestHandler`. Sirve la página, las muestras y `POST /api/detectar`. Mantiene un `DetectorWally` de módulo. |
| `CLI` (`detectar.py`) | `procesar()` + `main()`: imagen o carpeta, salida anotada y JSON opcional. |

---

## 5. Flujo de una detección

1. **Normalización de escala.** La imagen se reduce a 960 px de ancho
   (`ANCHO_ANALISIS`); el factor se guarda para devolver cajas en coordenadas
   originales.
2. **Características.** `caracteristicas()` construye 3 canales: bordes
   normalizados (Sobel), máscara roja HSV y máscara blanca.
3. **Propuesta gruesa.** Para cada escala y ángulo de `angulos_mapa` se ejecuta
   `matchTemplate` enmascarado. El resultado se multiplica por la energía de
   bordes local (compuerta de textura) y se combina con la pista de rayas.
4. **Picos.** `_peaks()` busca máximos locales con un núcleo de 9 px —suficiente
   para separar personajes vecinos— y convierte cada pico en una caja de
   contenido.
5. **Escala por rayas.** `periodo_dominante()` mide el periodo vertical del rojo
   en la ventana y propone `alto ≈ 10 × periodo`; si la medida no es fiable se
   usa la escala del mapa.
6. **Refinamiento.** `_refinar_candidato()` prueba tres escalas y tres ángulos
   alrededor de la estimación, en una ventana de ~1,7 × la caja.
7. **Fase barata / fase cara.** Todos los candidatos reciben posición y
   coherencia; sólo los 36 mejores pasan por el NCC de color y el SVM.
8. **NMS.** Se descartan duplicados por IoU > 0.25 o centros a menos de 0.55 ×
   la altura de la caja.
9. **Salida.** `Deteccion` con todos los subpuntajes, lista para depurar.

El coste se concentra en el paso 3 (24 `matchTemplate` enmascarados). La fase 2
del puntaje se limita a 36 candidatos precisamente para que el verificador —que
es barato— no arrastre el coste de los 80 candidatos.

---

## 6. Contratos de datos

**JSON de una detección (CLI `--json`)**

```json
{
  "imagen": "datos/normal/escena_003.png",
  "anotada": "salidas/escena_003_anotada.png",
  "tamano": [1600, 1000],
  "detecciones": [
    {
      "x0": 361, "y0": 455, "x1": 406, "y1": 566,
      "puntaje": 0.4231, "forma": 0.903, "color": 1.061,
      "layout": 0.601, "coherencia": 0.938,
      "periodo_rayas": 8.38, "alto_estimado": 77
    }
  ]
}
```

**JSON de una escena generada**

```json
{
  "imagen": "escena_003.png",
  "semilla": 103, "ancho": 1600, "alto": 1000,
  "dificultad": "normal", "n_personajes": 59, "ocluido": false,
  "objetivo": {"x0": 714, "y0": 347, "x1": 766, "y1": 454}
}
```

**API web**

| Ruta | Método | Respuesta |
|---|---|---|
| `/` | GET | Página de la app. Acepta `?escena=<nombre>` para abrir una muestra. |
| `/api/ejemplos` | GET | Lista de nombres de `datos/normal`. |
| `/api/muestra/<nombre>` | GET | PNG de la muestra. |
| `/api/detectar` | POST | Cuerpo = bytes de imagen. Devuelve tiempo, tamaño, imagen JPEG en base64 y detecciones. |

**Modelo**

`verificador_wally.yml` (SVM serializado) + `verificador_wally.json`
(`{"signo": -1.0}`). El signo se aprende al entrenar porque OpenCV devuelve el
margen con la convención de su clase interna; sin él, el clasificador queda
invertido (nos pasó y está documentado en el README principal).

---

## 7. Decisiones de diseño

| Decisión | Por qué |
|---|---|
| Análisis a 960 px | El coste deja de depender del tamaño de la foto; las cajas se reescalan al final. |
| Fusión multiplicativa | El color no debe *sumar*: debe *vetar*. Sin rojo a rayas no hay Wally. |
| Escala por periodo de rayas | La correlación cae un 40 % con un 8 % de error de tamaño; la rejilla nunca coincide. El periodo es una medida continua e independiente de la rejilla. |
| Verificador aprendido aparte | Las pistas hechas a mano localizan pero no separan en una multitud de dibujos parecidos; un SVM sobre HOG aporta la decisión. |
| Negativos difíciles | Entrenar con cajas al azar no enseña nada: los negativos son los candidatos reales que compitieron. |
| Dos fases de puntaje | Permite verificar 36 candidatos sin pagar 36 NCC de color con búsqueda de alineación. |
| NMS por IoU + centro | La correlación genera mesetas: dos picos del mismo personaje pueden no solaparse lo suficiente. |
| OpenCV 4 fijado | La 5.x retiró `cv2.ml` y `HOGDescriptor`; el proyecto depende de ambos. |
| Confianza = p1/(p1+p2) | El puntaje absoluto no está calibrado entre imágenes; la ventaja sobre el segundo sí es interpretable. |

---

## 8. Cómo extenderlo

**Cambiar el personaje buscado.** Edita `WALLY` en `wally/sprite.py` (o crea otra
instancia), reentrena el verificador y valida:

```bash
.venv/bin/python entrenar_verificador.py --escenas 12 --val 3
```

**Añadir una pista nueva.** Calcula un mapa `float32` del mismo tamaño que la
imagen de análisis, intégralo en `_mapas()` y multiplícalo en `fusion`. Si la
pista es de escala, añádela como factor en el puntaje final, no como suma.

**Ir más rápido.** El cuello de botella es `matchTemplate` enmascarado. Dos vías
sin tocar el algoritmo: paralelizar escalas con `ThreadPoolExecutor` (OpenCV
libera el GIL en estas llamadas) o bajar `ANCHO_ANALISIS` a 800 perdiendo los
personajes más pequeños.

**Fotos reales.** Sustituye `_plantilla()` por un recorte real (`cv2.imread`),
recalcula la máscara por color de fondo y reentrena el verificador con negativos
de fotos. El resto del pipeline no cambia.

---

## 9. Limitaciones y deuda técnica

- **Oclusión severa**: si más del ~65 % del personaje está tapado, no hay señal
  suficiente. Es el único fallo del banco de pruebas.
- **Dominio sintético**: la plantilla sale del mismo generador que las escenas;
  generalizar a otras ilustraciones exige nueva plantilla y reentrenamiento.
- **Dependencia del color**: en blanco y negro o con sombras fuertes, la pista de
  rayas se apaga.
- **`experimentos/`**: los scripts de exploración se conservan como bitácora; no
  forman parte de la API estable y alguno usa firmas antiguas.
- **Sin tests unitarios**: la validación es el banco de escenas
  (`wally.evaluar`). Un test de regresión del pipeline debería fijar los
  resultados de `salidas/evaluacion.json`.

---

## 10. Glosario

| Término | Definición |
|---|---|
| **Pista** | Mapa de respuesta por píxel ante una propiedad (color, forma). |
| **Plantilla** | Imagen de referencia de Wally, enmascarada por su alfa. |
| **CCOEFF** | Correlación cruzada normalizada con media restada (`TM_CCOEFF_NORMED`). |
| **IoU** | Intersección sobre unión entre dos cajas; mide el encuadre. |
| **NMS** | Supresión de no-máximos: elimina detecciones duplicadas. |
| **Coherencia de escala** | Acuerdo entre el tamaño de plantilla y el periodo de rayas medido. |
| **Negativo difícil** | Ejemplo que se parece al objetivo y que el modelo tiende a confundir. |
