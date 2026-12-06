import { BookOpen, ExternalLink, FunctionSquare, Microscope, ShieldCheck } from "lucide-react";
import { Section } from "./ui";

const REFERENCES = [
  {
    title: "Finding any Waldo with zero-shot invariant and efficient visual search",
    authors: "Zhang, Feng, Ma, Lim, Zhao & Kreiman",
    venue: "Nature Communications 9, 3730 · 2018",
    url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC6137219/",
    used: "Atención guiada por el objetivo, IOR, búsqueda sin muestreo exhaustivo y evaluación zero-shot.",
  },
  {
    title: "Guided Search 6.0: An updated model of visual search",
    authors: "Jeremy M. Wolfe",
    venue: "Attention, Perception, & Psychophysics · 2021",
    url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC8965574/",
    used: "Marco de guidance por features y búsqueda serial selectiva.",
  },
  {
    title: "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)",
    authors: "Fatih Cagatay Akyon et al.",
    venue: "arXiv:2202.06934 · 2022",
    url: "https://arxiv.org/abs/2202.06934",
    used: "Motivación para preservar resolución y no descartar objetos pequeños en la periferia.",
  },
  {
    title: "ORB: An efficient alternative to SIFT or SURF",
    authors: "Ethan Rublee, Vincent Rabaud, Kurt Konolige, Gary Bradski",
    venue: "ICCV · 2011",
    url: "https://doi.org/10.1109/ICCV.2011.6126544",
    used: "Descriptores locales rápidos y correspondencia geométrica del motor C.",
  },
  {
    title: "Distinctive Image Features from Scale-Invariant Keypoints",
    authors: "David G. Lowe",
    venue: "International Journal of Computer Vision · 2004",
    url: "https://doi.org/10.1023/B:VISI.0000029664.99615.94",
    used: "SIFT opcional, KNN y ratio test para geometría.",
  },
  {
    title: "DINOv2: Learning Robust Visual Features without Supervision",
    authors: "Maxime Oquab et al.",
    venue: "arXiv:2304.07193 · 2023",
    url: "https://arxiv.org/abs/2304.07193",
    used: "Embeddings visuales opcionales; similitud coseno, nunca probabilidad.",
  },
];

export default function SciencePage() {
  return (
    <div className="page page--science">
      <header className="page-heading">
        <div>
          <div className="eyebrow">Fundamentos y honestidad metodológica</div>
          <h1>Lo que la investigación respalda — y lo que aquí es hipótesis</h1>
          <p>
            WallyVision distingue entre mecanismos con literatura revisada por pares y decisiones de diseño de este
            laboratorio. Ninguna animación ni resultado se presenta como validación causal sin ablación.
          </p>
        </div>
        <div className="heading-mark"><Microscope size={46} /></div>
      </header>

      <div className="science-layout">
        <div className="science-main">
          <Section eyebrow="Formulación" title="Mapa de prioridad de WallyVision">
            <div className="formula-block">
              <div className="formula">P(r) = Σ<sub>i∈A</sub> ŵ<sub>i</sub> f<sub>i</sub>(r) − ŵ<sub>v</sub> V(r)</div>
              <p>
                donde f<sub>i</sub> ∈ [0,1] son similitudes cromática (C), textura (T), forma (F) y semántica (S);
                V(r) es la inhibición de retorno inducida por regiones ya visitadas; A es el conjunto de features
                disponibles. Los pesos se renormalizan:
              </p>
              <div className="formula formula--small">
                ŵ<sub>i</sub> = w<sub>i</sub> / Σ<sub>j∈A</sub> w<sub>j</sub>
                <span className="formula-sep">·</span>
                ŵ<sub>v</sub> = w<sub>v</sub> / (Σ<sub>j∈A</sub> w<sub>j</sub> + w<sub>v</sub>)
              </div>
              <p>
                Si una característica no existe (por ejemplo, DINOv2 no está descargado), su peso se redistribuye
                entre las restantes. Esto no equivale a inventar una similitud semántica.
              </p>
            </div>
            <div className="notation-grid">
              <div><b>C</b><span>histogramas HSV y LAB, distancia de Bhattacharyya convertida a similitud.</span></div>
              <div><b>T</b><span>LBP uniforme y HOG; similitud de histogramas y coseno.</span></div>
              <div><b>F</b><span>cuadrícula de bordes, momentos de Hu, aspecto y evidencia de plantilla a baja resolución.</span></div>
              <div><b>S</b><span>embedding DINOv2 Small opcional; coseno reescalado, no calibrado.</span></div>
              <div><b>V</b><span>proximidad a visitas previas con radio configurable; no es un mapa de saliencia.</span></div>
            </div>
          </Section>

          <Section eyebrow="Evidencia vs. diseño" title="Separación explícita">
            <div className="evidence-table">
              <div className="evidence-head"><span>Mecanismo</span><span>Respaldo</span><span>Uso en este proyecto</span></div>
              {[
                ["Atención guiada por el objetivo, IOR y búsqueda no exhaustiva", "Literatura (IVSN, Zhang et al. 2018; Guided Search 6.0)", "Inspira la cola de prioridad y la inhibición de retorno del motor E."],
                ["Selectividad por color, textura y orientación", "Literatura clásica de búsqueda visual", "Features C/T/F del motor B y del mapa de prioridad."],
                ["Template matching multiescala y NMS", "Visión por computador clásica", "Baseline A, propuestas y refinamiento local; se reporta su debilidad ante rotación."],
                ["ORB/SIFT + Lowe + RANSAC", "Literatura de correspondencia local", "Motor C; se validan inliers y geometría; pocos puntos ⇒ no found explícito."],
                ["Embeddings autosupervisados DINOv2", "Literatura de representaciones visuales", "Motor D opcional y feature S de E; similitud coseno, no probabilidad."],
                ["Quadtree + fovea + pesos C/T/F/S − IOR", "Hipótesis de este laboratorio", "Se evalúa con ablaciones; no se asume superioridad."],
                ["Umbral único entre motores", "Decisión de ingeniería", "Se expone y se calibra por motor; las puntuaciones no son comparables como probabilidades."],
                ["Puntuaciones de gamificación", "Diseño pedagógico", "Fórmulas visibles basadas en tiempo, IoU y latencia; no hay azar."],
              ].map(([mechanism, support, use]) => (
                <div key={mechanism} className="evidence-row">
                  <span>{mechanism}</span>
                  <span className={support.includes("Hipótesis") ? "is-hypothesis" : "is-backed"}>{support}</span>
                  <span>{use}</span>
                </div>
              ))}
            </div>
          </Section>

          <Section eyebrow="Método" title="Contrato experimental">
            <div className="method-grid">
              <div>
                <h3><ShieldCheck size={16} /> Etiquetas separadas</h3>
                <p>
                  Las cajas reales viven en el evaluador y en el benchmark. La API de búsqueda recibe solo la imagen,
                  la referencia y la ROI. El motor no puede consultar la verdad.
                </p>
              </div>
              <div>
                <h3><FunctionSquare size={16} /> Métricas reales</h3>
                <p>
                  Precision, recall, F1, IoU, AP y latencias se calculan a partir de detecciones aceptadas. mAP se
                  reporta como N/A con una sola clase; no se rellena con un valor artificial.
                </p>
              </div>
              <div>
                <h3><Microscope size={16} /> Split y repetición</h3>
                <p>
                  Las primeras semillas se reservan para calibración y el resto para evaluación. Cada escena se
                  regenera de forma determinista y se separan caché fría y caliente.
                </p>
              </div>
              <div>
                <h3><BookOpen size={16} /> Límites explícitos</h3>
                <p>
                  El benchmark es sintético y no demuestra desempeño en fotografías reales. Las escenas controladas
                  favorecen ciertos sesgos de color y escala; los resultados negativos se conservan.
                </p>
              </div>
            </div>
          </Section>

          <Section eyebrow="Bibliografía" title="Referencias consultadas">
            <div className="reference-list">
              {REFERENCES.map((reference) => (
                <a key={reference.title} href={reference.url} target="_blank" rel="noreferrer" className="reference-card">
                  <div>
                    <strong>{reference.title}</strong>
                    <span>{reference.authors} · {reference.venue}</span>
                    <small>{reference.used}</small>
                  </div>
                  <ExternalLink size={15} />
                </a>
              ))}
            </div>
          </Section>
        </div>

        <aside className="science-side">
          <Section eyebrow="Estado" title="Qué no afirma este laboratorio">
            <ul className="good-list">
              <li>No afirma que sus scores sean probabilidades calibradas.</li>
              <li>No afirma superioridad de WallyVision sin ablación.</li>
              <li>No usa aprendizaje específico del objeto en el modo clásico.</li>
              <li>No oculta falsos positivos ni falsos negativos.</li>
              <li>No mide latencia durante la animación de la UI.</li>
              <li>No presenta mAP con una sola clase.</li>
            </ul>
          </Section>
          <Section eyebrow="Reproducibilidad" title="Caché y entorno">
            <div className="repro-box">
              <div><span>CPU</span><b>procesamiento local</b></div>
              <div><span>GPU</span><b>no requerida</b></div>
              <div><span>API keys</span><b>ninguna</b></div>
              <div><span>DINOv2</span><b>opcional, una descarga</b></div>
              <div><span>Etiquetas</span><b>solo evaluador</b></div>
            </div>
            <p className="microcopy">
              Los experimentos registran semilla, resolución, umbral, versiones y tiempos. CSV/JSON conservan las
              filas por escena para auditoría.
            </p>
          </Section>
          <Section eyebrow="Limitación central" title="Laboratorio, no producto">
            <p className="microcopy">
              El generador sintético hace medibles las comparaciones, pero no sustituye un corpus real etiquetado.
              Las conclusiones de este repositorio son sobre sus escenas y su protocolo, no una ley general de visión.
            </p>
          </Section>
        </aside>
      </div>
    </div>
  );
}
