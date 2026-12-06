import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  BookOpen,
  Boxes,
  FlaskConical,
  Gamepad2,
  GitCompareArrows,
  Menu,
  Radio,
  ScanEye,
  X,
} from "lucide-react";
import type { Asset, EngineInfo, SamplePair } from "./types";
import { getEngines, getHealth, getSamples } from "./api";
import { Toast } from "./components/ui";
import LabPage from "./components/LabPage";
const SyntheticPage = lazy(() => import("./components/SyntheticPage"));
const BenchmarkPage = lazy(() => import("./components/BenchmarkPage"));
const AblationsPage = lazy(() => import("./components/AblationsPage"));
const GamificationPage = lazy(() => import("./components/GamificationPage"));
const SciencePage = lazy(() => import("./components/SciencePage"));

type Tab = "lab" | "synthetic" | "benchmark" | "ablations" | "game" | "science";

const TABS: Array<{ id: Tab; label: string; icon: typeof FlaskConical }> = [
  { id: "lab", label: "Laboratorio", icon: FlaskConical },
  { id: "synthetic", label: "Escenarios", icon: Boxes },
  { id: "benchmark", label: "Benchmark", icon: BarChart3 },
  { id: "ablations", label: "Ablaciones", icon: GitCompareArrows },
  { id: "game", label: "Gamificación", icon: Gamepad2 },
  { id: "science", label: "Ciencia", icon: BookOpen },
];

const FALLBACK_ENGINES: EngineInfo[] = [
  { id: "exhaustive", label: "A · Exhaustiva multiescala", description: "Sliding window + NCC + NMS.", scientific_basis: "Baseline clásico." },
  { id: "appearance", label: "B · Atención cromática y textura", description: "HSV/LAB, LBP, HOG y contornos.", scientific_basis: "Atención bottom-up." },
  { id: "geometry", label: "C · Correspondencia geométrica", description: "SIFT/ORB, Lowe, RANSAC.", scientific_basis: "Geometría local." },
  { id: "embeddings", label: "D · Embeddings DINOv2", description: "DINOv2 Small ONNX + coseno.", scientific_basis: "Embeddings autosupervisados." },
  { id: "bioinspired", label: "E · WallyVision bioinspirado", description: "Atención, quadtree, IOR.", scientific_basis: "Hipótesis del laboratorio." },
];

type ToastState = { message: string; kind: "info" | "error" | "success" } | null;

export default function App() {
  const initialTab = (() => {
    const hash = window.location.hash.replace("#", "") as Tab;
    return TABS.some((t) => t.id === hash) ? hash : "lab";
  })();
  const [tab, setTab] = useState<Tab>(initialTab);
  const [engines, setEngines] = useState<EngineInfo[]>(FALLBACK_ENGINES);
  const [samples, setSamples] = useState<SamplePair[]>([]);
  const [models, setModels] = useState<{
    dinov2_small: { available: boolean; download_hint: string | null; size_mb: number | null };
  } | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);
  const [version, setVersion] = useState<string>("");
  const [toast, setToast] = useState<ToastState>(null);
  const [navOpen, setNavOpen] = useState(false);
  const [bootstrap, setBootstrap] = useState<{ scene: Asset; target: Asset } | null>(null);

  const notify = useCallback((message: string, kind: "info" | "error" | "success" = "info") => {
    setToast({ message, kind });
  }, []);

  useEffect(() => {
    window.location.hash = tab;
  }, [tab]);

  useEffect(() => {
    const onHash = () => {
      const hash = window.location.hash.replace("#", "") as Tab;
      if (TABS.some((t) => t.id === hash)) setTab(hash);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), toast.kind === "error" ? 8000 : 4200);
    return () => window.clearTimeout(timer);
  }, [toast]);

  useEffect(() => {
    let alive = true;
    Promise.all([getHealth(), getEngines(), getSamples()])
      .then(([health, engineState, sampleData]) => {
        if (!alive) return;
        setOnline(true);
        setVersion(health.version);
        setEngines(engineState.engines.length ? engineState.engines : FALLBACK_ENGINES);
        setModels(health.models);
        setSamples(sampleData.samples);
      })
      .catch(async () => {
        if (!alive) return;
        setOnline(false);
        try {
          const sampleData = await getSamples();
          setSamples(sampleData.samples);
        } catch {
          /* backend offline */
        }
      });
    return () => {
      alive = false;
    };
  }, []);

  const goToLab = (assets: { scene: Asset; target: Asset }) => {
    setBootstrap(assets);
    setTab("lab");
  };

  const consumeBootstrap = useCallback(() => setBootstrap(null), []);

  const content = (() => {
    if (tab === "lab") {
      return (
        <LabPage
          engines={engines}
          models={models}
          samples={samples}
          bootstrap={bootstrap}
          onBootstrapConsumed={consumeBootstrap}
          notify={notify}
        />
      );
    }
    if (tab === "synthetic") return <SyntheticPage notify={notify} onSendToLab={goToLab} />;
    if (tab === "benchmark") return <BenchmarkPage engines={engines} notify={notify} />;
    if (tab === "ablations") return <AblationsPage notify={notify} />;
    if (tab === "game") return <GamificationPage notify={notify} />;
    return <SciencePage />;
  })();

  return (
    <div className="app-shell">
      <div className="ambient-grid" aria-hidden="true" />
      <header className="site-header">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <span className="brand-ring" />
            <span className="brand-cross-h" />
            <span className="brand-cross-v" />
            <ScanEye size={16} />
          </div>
          <div>
            <div className="brand-name">WALLYVISION</div>
            <div className="brand-sub">AI LAB · BÚSQUEDA VISUAL</div>
          </div>
        </div>
        <nav className="main-nav" aria-label="Secciones del laboratorio">
          {TABS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                className={tab === item.id ? "is-active" : ""}
                onClick={() => {
                  setTab(item.id);
                  setNavOpen(false);
                }}
              >
                <Icon size={14} />
                {item.label}
              </button>
            );
          })}
        </nav>
        <div className="header-status">
          <span className={`status-online ${online === false ? "is-offline" : ""}`}>
            <Radio size={12} /> {online === null ? "conectando" : online ? "API local" : "sin API"}
          </span>
          <span className="version-chip">v{version || "1.0"}</span>
          <button type="button" className="mobile-menu" onClick={() => setNavOpen(!navOpen)} aria-label="Abrir navegación">
            {navOpen ? <X size={18} /> : <Menu size={18} />}
          </button>
        </div>
        {navOpen && (
          <div className="mobile-nav">
            {TABS.map((item) => {
              const Icon = item.icon;
              return (
                <button key={item.id} type="button" className={tab === item.id ? "is-active" : ""} onClick={() => { setTab(item.id); setNavOpen(false); }}>
                  <Icon size={15} /> {item.label}
                </button>
              );
            })}
          </div>
        )}
      </header>

      {online === false && (
        <div className="offline-banner" role="alert">
          Backend local no disponible. Inicia <code>uvicorn app.main:app --port 8000</code> desde <code>backend/</code> para
          ejecutar búsquedas y benchmarks reales.
        </div>
      )}

      <main className="site-main">
        <Suspense
          fallback={
            <div className="page-loading">
              <span className="run-spinner" />
              <span>Cargando módulo del laboratorio…</span>
            </div>
          }
        >
          {content}
        </Suspense>
      </main>

      <footer className="site-footer">
        <div>
          <span className="footer-mark">WV</span>
          <span>WallyVision AI Lab · laboratorio local de búsqueda visual</span>
        </div>
        <div className="footer-meta">
          <span>CPU · sin API keys · etiquetas solo evaluador</span>
          <span>FastAPI · OpenCV · Three.js · React</span>
        </div>
      </footer>

      {toast && <Toast message={toast.message} kind={toast.kind} onClose={() => setToast(null)} />}
    </div>
  );
}
