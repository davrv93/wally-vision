# ¿Dónde está Wally? — detector con OpenCV

Un buscador de Wally de verdad: le das una imagen (o una carpeta) y devuelve la
caja donde está, con una puntuación de confianza. Combina **visión clásica**
(color, template matching, geometría) con un **verificador aprendido** (HOG +
SVM) entrenado con negativos difíciles.

No hace falta conexión: todo corre en el equipo.

> **Documentación técnica** (arquitectura, diagrama de clases UML y referencia de
> cada clase): [docs/README.md](docs/README.md).

![Interfaz web](salidas/web.png)

---

## Úsalo ya

El entorno ya está creado en `.venv` (Python 3.12 + OpenCV 4.14).

### 1. App web (lo más cómodo)

```bash
cd wally-cv
./iniciar.command        # o: .venv/bin/python app.py
```

Abre la URL que imprime en pantalla (`http://127.0.0.1:8765` o el siguiente
puerto libre), arrastra una imagen y listo. El resultado se encabeza con la
conclusión —**«Wally es el candidato #1»**— y una confianza calculada con la
ventaja sobre el candidato #2 (no con el puntaje absoluto, que no está
calibrado entre imágenes). También puedes probar las escenas de
ejemplo del desplegable o abrir directamente `/?escena=escena_003.png`.

### 2. Línea de comandos

```bash
.venv/bin/python detectar.py datos/normal/escena_003.png
.venv/bin/python detectar.py datos/normal --top 3 --mapas   # toda la carpeta
.venv/bin/python detectar.py mi_foto.jpg --salida-dir salidas --json
```

Deja las imágenes anotadas en `salidas/` (y, con `--mapas`, un panel 2x2 con las
pistas internas). Código de ejemplo para usarlo desde Python:

```python
import cv2
from wally.detector import DetectorWally, anotar

img = cv2.imread("datos/normal/escena_003.png")
detecciones = DetectorWally().detectar(img, top_k=3)
print(detecciones[0].caja, detecciones[0].puntaje)
cv2.imwrite("resultado.png", anotar(img, detecciones))
```

## Lenguajes y stack

| Lenguaje | Dónde | Tamaño | Papel |
|---|---|---|---|
| **Python 3.12** | `wally/`, `app.py`, `detectar.py`, `entrenar_verificador.py` | ~2 250 líneas | Dominio, detección, entrenamiento y servidor |
| **HTML + CSS + JavaScript** | dentro de `app.py` (constante `PAGINA`) | ~210 líneas | Interfaz web: arrastrar, canvas, veredicto y lista |
| **Bash** | `iniciar.command` | 19 líneas | Lanzador de doble clic |
| **Mermaid** | `docs/*.mmd` | 196 líneas | Diagramas de clases, arquitectura, secuencia y despliegue |
| **JSON** | `datos/**/*.json`, salidas | — | Contrato de datos: cajas verdaderas y detecciones |

Dependencias de ejecución:

| Librería | Versión | Para qué |
|---|---|---|
| OpenCV | 4.14 (`<5`) | Template matching, HSV, FFT, HOG y SVM |
| NumPy | 2.x | Mapas de respuesta, FFT y generación de escenas |
| Pillow | 13.x | Dibujo de sprites y composición de escenas |
| Biblioteca estándar | 3.12 | `http.server`, `argparse`, `json`, `dataclasses` |

No hay framework web, ni base de datos, ni servicio externo: el servidor es
`http.server` y todo el estado son archivos en disco.

## Arquitectura

Monolito modular con un **pipeline por capas**: las interfaces (web y CLI) sólo
orquestan; el núcleo (`wally/detector.py`) propone, refina y fusiona; el dominio
visual (`wally/sprite.py`) no sabe nada de detección. El aprendizaje va aparte:
`entrenar_verificador.py` corre offline y deja un modelo en disco que la
inferencia sólo lee.

![Arquitectura](docs/arquitectura.png)

| Capa | Módulos | Responsabilidad |
|---|---|---|
| Interfaces | `app.py`, `detectar.py` | Entrada de imagen, veredicto y salidas |
| Detección | `wally/detector.py`, `wally/verificador.py` | Pistas, escala, verificación y orden |
| Dominio visual | `wally/sprite.py` | Aspecto canónico de Wally y de los señuelos |
| Datos | `wally/escena.py`, `datos/` | Escenas con verdad conocida |
| Aprendizaje y evaluación | `entrenar_verificador.py`, `wally/evaluar.py` | Negativos difíciles, métricas y ablación |

Tres reglas que se mantienen en todo el código: (1) `sprite.py` no importa
OpenCV; (2) el detector no conoce HTTP ni `argparse`; (3) el modelo es un
artefacto sustituible, no código.

Diagramas de secuencia y despliegue, referencia de clases y decisiones de
diseño: **[docs/README.md](docs/README.md)**.

---

## Resultados

Medidos sobre **20 escenas sintéticas generadas con semillas que no se usaron
para entrenar**. Una detección cuenta como acierto si su IoU con la caja real es
≥ 0.30.

| Conjunto | Escenas | Acierto @1 | Acierto @3 | IoU medio | Tiempo |
|---|---|---|---|---|---|
| Normal (58 personajes) | 12 | **92 %** (11/12) | 92 % | 0.78 | ~5 s |
| Difícil (64 personajes, 22 % de camisas a rayas) | 8 | **100 %** | 100 % | 0.77 | ~4 s |
| **Total** | **20** | **95 % (19/20)** | 95 % | 0.77 | ~5 s |

Reproducible con:

```bash
.venv/bin/python -m wally.evaluar --datos datos/normal datos/dificil --rapido
```

El tablero con las 20 escenas (caja verde = verdad, caja roja = primera
predicción) queda en `salidas/tablero.png`: 19 verdes y un solo fallo, que es
justamente el caso de oclusión fuerte descrito abajo.

### Qué aporta cada pieza

Ablación sobre 12 escenas (6 normales + 6 difíciles). Cada punto son ~8 puntos
porcentuales, así que las diferencias pequeñas no son significativas:

| Configuración | Acierto @1 |
|---|---|
| **Completo** | **100 %** |
| Sin verificador HOG/SVM | 33 % |
| Propuesta con rejilla de escalas gruesa | 75 % |
| Sin layout de color | 100 % |
| Sin pista de color (sólo forma) | 100 % |
| Sin coherencia de escala | 100 % |

La conclusión es clara y honesta: **el verificador aprendido es lo que separa a
Wally de los señuelos**; las pistas clásicas son las que consiguen que Wally
llegue a la lista corta (y sin la estimación fina de escala el sistema pierde
una de cada cuatro).

El verificador, entrenado con 13 escenas (102 positivos, 377 negativos
difíciles), dio precisión 1.00 y recall 1.00 sobre 3 escenas nunca vistas
(muestra pequeña: tómalo como indicio, no como garantía).

---

## Cómo funciona

El pipeline vive en `wally/detector.py` y se entiende en cinco pasos.

### 1. Pista de color: rayas, no "rojo"

Se pasa un filtro de banda por la máscara roja en HSV: para cada periodo `p` se
convoluciona con un kernel de filas `[+1]*p / [-1]*p` y se normaliza por la
cantidad de rojo local. Así el mapa mide **alternancia rojo/blanco**, no cantidad
de rojo: una bandera roja no dispara, una camisa a rayas sí. Es una gran
*propuesta* (señala a todos los rayados) y una mala decisión final.

### 2. Pista de forma: template matching multi-escala

La plantilla no se busca sobre la imagen, sino sobre una imagen de
características de 3 canales (bordes + máscara roja + máscara blanca), enmascarada
con el alfa del personaje. Se prueban 8 escalas y 3 ángulos con
`TM_CCOEFF_NORMED`. Para descartar zonas sin textura (cielo, arena) se multiplica
por la energía de bordes local: sin eso, la correlación normalizada se dispara en
cualquier zona plana.

### 3. El truco que hizo despegar el detector: la escala sale de las rayas

La correlación es muy sensible al tamaño: con un 8 % de error en la plantilla,
la respuesta se hunde (0.74 → 0.33) y Wally nunca entra en los candidatos. La
rejilla de escalas nunca coincide exactamente con cada personaje.

Solución: **medir el periodo vertical de las rayas** dentro de la ventana del
candidato (autocorrelación vía FFT del perfil rojo). En el sprite, un periodo
completo mide 1/10 de la altura, así que `alto ≈ 10 × periodo`. Esa estimación no
depende de la rejilla; después se refina en ±13 % con tres escalas y tres ángulos.
El mismo periodo sirve como comprobación de coherencia: si la plantilla mide la
mitad que el personaje, las rayas lo delatan.

### 4. Verificador aprendido: HOG + SVM lineal

Cada candidato ya encuadrado se recorta a resolución original y se describe con
HOG sobre los tres canales Lab (forma + color, 4 860 dimensiones). Un SVM lineal
dice si eso es Wally. Se entrenó con **minería de negativos difíciles**: los
negativos son los candidatos reales que no eran Wally, más desplazamientos de la
caja correcta. Eso es lo que enseña al modelo a exigir el gorro de borla y las
gafas, no sólo una camisa a rayas.

### 5. Fusión y supresión de duplicados

La forma propone; el color, la coherencia de escala y el verificador deciden. El
puntaje final multiplica las tres señales, y un NMS que compara IoU **y**
distancia entre centros elimina los picos duplicados que produce una meseta de
correlación.

---

## Estructura

```
wally-cv/
├── app.py                    # app web local (sólo stdlib para el servidor)
├── detectar.py               # CLI: imagen o carpeta
├── iniciar.command           # doble clic: servidor + navegador
├── entrenar_verificador.py   # entrena el HOG+SVM y lo valida
├── requirements.txt
├── docs/                     # documentación técnica + diagramas
├── imagenes_para_probar/     # 10 escenas listas + soluciones/
├── wally/
│   ├── sprite.py             # dibuja a Wally y a los señuelos (Pillow)
│   ├── escena.py             # genera escenas + verdad conocida
│   ├── detector.py           # el pipeline de visión
│   ├── verificador.py        # HOG + SVM
│   └── evaluar.py            # métricas, ablación y tablero
├── modelos/verificador_wally.yml   # el SVM entrenado
├── datos/                    # escenas (normal, difícil, entrenamiento, validación)
├── experimentos/             # cuaderno de bitácora del diseño
└── salidas/                  # resultados, paneles, tablero
```

## Regenerar datos y reentrenar

```bash
# escenas nuevas con verdad conocida
.venv/bin/python -m wally.escena -n 12 --semilla 900 --carpeta datos/nuevas

# reentrenar el verificador (genera sus propias escenas de entrenamiento)
.venv/bin/python entrenar_verificador.py --escenas 10 --val 3
```

## Limitaciones

- Está ajustado a **ilustración tipo cómic**: Wally sale de un sprite vectorial.
  En una foto real de una persona disfrazada no funcionaría sin cambiar la
  plantilla y reentrenar (el pipeline sí serviría).
- **Oclusión fuerte**: el único fallo del conjunto normal es Wally tapado en un
  ~65 % por un señuelo (escena 007). Su gorro asoma, poco más. Es el fallo que
  queda en el tablero.
- Depende del color: si la camisa roja queda en sombra o la foto es en blanco y
  negro, la pista de color se apaga.
- Unos **4–5 s por imagen** de 1600×1000 en este equipo. La mayor parte se va en
  los `matchTemplate` enmascarados; bajar de aquí pide paralelizar escalas.

## Notas de implementación

- **OpenCV 4**, no 5: la 5.x retiró `cv2.ml` y `cv2.HOGDescriptor`, que son los
  que usan el SVM y el descriptor. Está fijado en `requirements.txt`.
- El análisis se hace a 960 px de ancho para que el coste no dependa del tamaño
  de la foto; las cajas se devuelven en coordenadas originales.
- El detector no asume la perspectiva de la escena: busca en todas las escalas.

## Qué se probó y no funcionó

Queda en `experimentos/` porque las decisiones se entienden mejor con los
intentos fallidos:

- Normalizar la respuesta por escala: igualaba los máximos y borraba justo la
  preferencia por el tamaño correcto.
- Verificación por bandas (cabeza/torso/piernas) con NCC de color: el
  alineamiento que optimizaba el conjunto arruinaba la banda fina de la cabeza.
- Preferir la plantilla mayor ante respuestas casi iguales: inflaba las cajas a
  varios personajes.
- Filtro de máximos de 19 px: en una multitud, el vecino más fuerte se comía al
  bueno; con 9 px aparece Wally.
