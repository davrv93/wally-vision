# Referencias y separación evidencia / hipótesis

## Literatura consultada y uso concreto

1. **Zhang, M.; Feng, J.; Ma, K. T.; Lim, J. H.; Zhao, Q.; Kreiman, G.**
   *Finding any Waldo with zero-shot invariant and efficient visual search.*
   Nature Communications 9, 3730 (2018). https://doi.org/10.1038/s41467-018-06217-x
   - Uso: inspiración para atención dirigida por el objetivo, IOR, búsqueda no exhaustiva y evaluación zero-shot.
   - No se reimplementa IVSN ni se entrena VGG-16.

2. **Wolfe, J. M.** *Guided Search 6.0: An updated model of visual search.*
   Attention, Perception, & Psychophysics (2021). https://pmc.ncbi.nlm.nih.gov/articles/PMC8965574/
   - Uso: marco conceptual para features guía y búsqueda selectiva.

3. **Akyon, F. C.; Altinuc, S. O.; Temizel, A.** *Slicing Aided Hyper Inference and Fine-tuning for Small Object
   Detection.* arXiv:2202.06934 (2022). https://arxiv.org/abs/2202.06934
   - Uso: motivación para preservar resolución suficiente y no descartar objetivos pequeños en periferia.

4. **Rublee, E.; Rabaud, V.; Konolige, K.; Bradski, G.** *ORB: An efficient alternative to SIFT or SURF.*
   ICCV 2011. https://doi.org/10.1109/ICCV.2011.6126544
   - Uso: descriptor local opcional del motor C.

5. **Lowe, D. G.** *Distinctive Image Features from Scale-Invariant Keypoints.*
   IJCV 2004. https://doi.org/10.1023/B:VISI.0000029664.99615.94
   - Uso: SIFT por defecto del motor C, KNN y ratio test.

6. **Oquab, M. et al.** *DINOv2: Learning Robust Visual Features without Supervision.*
   arXiv:2304.07193 (2023). https://arxiv.org/abs/2304.07193
   - Uso: extractor DINOv2 Small ONNX opcional del motor D y feature semántica S del motor E.
   - La similitud coseno no se presenta como probabilidad.

7. **Fischler, M. A.; Bolles, R. C.** *Random Sample Consensus.*
   Communications of the ACM 24(6), 1981.
   - Uso: estimación robusta de homografía en el motor C.

## Separación explícita

| Componente | Estado |
|---|---|
| Template matching multiescala, NMS, ORB/SIFT, Lowe, RANSAC, LBP, HOG, histogramas | Mecanismos clásicos con literatura |
| Atención guiada, IOR, evitación de muestreo exhaustivo | Respaldado conceptualmente por IVSN y Guided Search |
| DINOv2 | Modelo preentrenado publicado; se usa como extractor congelado |
| Fórmula de prioridad exacta, combinación de Quadtree + fovea + IOR con estos pesos, puertas de aceptación | **Hipótesis de ingeniería de este laboratorio**; se evalúa con ablaciones |
| Escala de scores y umbral compartido entre motores | Decisión de implementación; no comparable como probabilidad |
| Benchmark sintético, escenas y distractores | Diseño del laboratorio; no sustituye datos reales |
| Fórmulas de gamificación | Diseño pedagógico; basadas en métricas reales, no en azar |

## Lo que no se afirma

- No se afirma que WallyVision sea superior sin evidencia de ablación.
- No se afirma validez en dominios fuera del benchmark sintético.
- No se afirma calibración probabilística de ningún score.
- No se afirma que la animación reproduzca el tiempo real; solo el orden y los eventos registrados.
- No se afirma que mAP sea calculable con una sola clase.

Los resultados reales y las limitaciones se documentan en [INFORME.md](INFORME.md).
