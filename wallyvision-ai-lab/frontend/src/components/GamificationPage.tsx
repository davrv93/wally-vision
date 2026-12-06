import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bot,
  Crosshair,
  Gamepad2,
  Medal,
  Play,
  RefreshCw,
  Swords,
  Target,
  Timer,
  Trophy,
  UserRound,
  Wand2,
} from "lucide-react";
import type { EngineId, SearchResult, SyntheticGameScene } from "../types";
import { search as apiSearch, assetUrl, compareSearch, generateSynthetic } from "../api";
import { DEFAULT_PARAMS, ENGINE_META, cloneParams } from "../defaults";
import { ENGINE_ORDER, fmtMs, fmtPct, fmtScore, iou } from "../utils";
import { EngineBadge, Metric, Section, Slider, Spinner } from "./ui";

type Mode = "duel" | "battle" | "challenge";

interface Props {
  notify: (message: string, kind?: "info" | "error" | "success") => void;
}

const MODES: Array<{ id: Mode; title: string; subtitle: string; icon: typeof Target }> = [
  { id: "duel", title: "Humano vs. máquina", subtitle: "Encuentra el objetivo y compite contra WallyVision.", icon: UserRound },
  { id: "battle", title: "Batalla de algoritmos", subtitle: "Los cinco motores sobre exactamente la misma escena.", icon: Swords },
  { id: "challenge", title: "Desafío científico", subtitle: "Modifica pesos y busca el mejor compromiso precisión/latencia.", icon: Wand2 },
];

interface BattleRow {
  result: SearchResult;
  bestIou: number;
  points: number;
}

function roundSeed() {
  return Math.floor(Math.random() * 900000) + 100;
}

function getGt(scene: SyntheticGameScene | null) {
  return scene?.labels.targets[0]?.bbox ?? null;
}

export default function GamificationPage({ notify }: Props) {
  const [mode, setMode] = useState<Mode>("duel");
  const [round, setRound] = useState<SyntheticGameScene | null>(null);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [humanPoint, setHumanPoint] = useState<[number, number] | null>(null);
  const [humanTime, setHumanTime] = useState(0);
  const [timerRunning, setTimerRunning] = useState(false);
  const [machine, setMachine] = useState<SearchResult | null>(null);
  const [machineBusy, setMachineBusy] = useState(false);
  const [battle, setBattle] = useState<BattleRow[] | null>(null);
  const [battleBusy, setBattleBusy] = useState(false);
  const [challengeParams, setChallengeParams] = useState(() => cloneParams());
  const [challengeResult, setChallengeResult] = useState<SearchResult | null>(null);
  const [challengeBusy, setChallengeBusy] = useState(false);
  const [best, setBest] = useState<{ points: number; iou: number; latency: number; config: string } | null>(() => {
    try {
      const raw = localStorage.getItem("wallyvision:challenge-best");
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });
  const timerRef = useRef<number | null>(null);

  const gt = getGt(round);
  const revealed = !!humanPoint || !!machine || !!battle || !!challengeResult;
  const humanHit = humanPoint && gt
    ? humanPoint[0] >= gt[0] && humanPoint[0] <= gt[2] && humanPoint[1] >= gt[1] && humanPoint[1] <= gt[3]
    : false;
  const humanPoints = humanHit ? Math.max(0, Math.round(100 - humanTime * 1.4)) : 0;
  const machineIou = machine && gt && machine.top_k[0] ? iou(machine.top_k[0].bbox, gt) : 0;
  const machineFound = !!machine && machine.status === "found" && machineIou >= 0.5;
  const machinePoints = machineFound ? Math.max(0, Math.round(machineIou * 100 - machine.latency_ms / 100)) : 0;

  useEffect(() => {
    if (timerRunning) {
      timerRef.current = window.setInterval(() => setHumanTime((t) => t + 0.1), 100);
    }
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
      timerRef.current = null;
    };
  }, [timerRunning]);

  const generateRound = async () => {
    setGenerating(true);
    setError(null);
    setHumanPoint(null);
    setMachine(null);
    setBattle(null);
    setChallengeResult(null);
    setHumanTime(0);
    try {
      const seed = roundSeed();
      const next = await generateSynthetic({ seed, n_distractors: 180, width: 960, height: 600 });
      setRound(next);
      setTimerRunning(true);
      if (!next.labels.targets.length) notify("La escena generada no contiene objetivo.", "info");
    } catch (err) {
      const message = err instanceof Error ? err.message : "No se pudo generar la ronda.";
      setError(message);
      notify(message, "error");
    } finally {
      setGenerating(false);
    }
  };

  const switchMode = (next: Mode) => {
    setMode(next);
    setTimerRunning(false);
    setHumanPoint(null);
    setMachine(null);
    setBattle(null);
    setChallengeResult(null);
    setHumanTime(0);
  };

  const clickScene = (event: React.MouseEvent<HTMLDivElement>) => {
    if (!round || mode !== "duel" || humanPoint) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * round.scene.width;
    const y = ((event.clientY - rect.top) / rect.height) * round.scene.height;
    setHumanPoint([x, y]);
    setTimerRunning(false);
  };

  const runMachine = async () => {
    if (!round) return;
    setMachineBusy(true);
    try {
      const result = await apiSearch({
        image_id: round.scene.id,
        target_id: round.target.id,
        engine: "bioinspired",
        params: cloneParams(),
        client_run_id: crypto.randomUUID(),
      });
      setMachine(result);
      notify("Búsqueda de WallyVision completada con mediciones reales.", "success");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Falló la búsqueda.", "error");
    } finally {
      setMachineBusy(false);
    }
  };

  const runBattle = async () => {
    if (!round) return;
    setBattleBusy(true);
    setBattle(null);
    try {
      const response = await compareSearch({
        image_id: round.scene.id,
        target_id: round.target.id,
        engines: ENGINE_ORDER,
        params: cloneParams(),
      });
      const rows = response.results.map((result) => {
        const bestDetection = result.top_k[0];
        const bestIou = bestDetection && gt ? iou(bestDetection.bbox, gt) : 0;
        return { result, bestIou, points: result.status === "found" ? Math.round(bestIou * 1000) : 0 };
      });
      rows.sort((a, b) => b.bestIou - a.bestIou || a.result.latency_ms - b.result.latency_ms);
      setBattle(rows);
      notify("Batalla completada sobre la misma escena.", "success");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Falló la batalla.", "error");
    } finally {
      setBattleBusy(false);
    }
  };

  const runChallenge = async () => {
    if (!round) return;
    setChallengeBusy(true);
    try {
      const result = await apiSearch({
        image_id: round.scene.id,
        target_id: round.target.id,
        engine: "bioinspired",
        params: challengeParams,
        client_run_id: crypto.randomUUID(),
      });
      setChallengeResult(result);
      const bestDetection = result.top_k[0];
      const value = bestDetection && gt ? iou(bestDetection.bbox, gt) : 0;
      const points = result.status === "found"
        ? Math.max(0, Math.round(value * 100 - result.latency_ms / 100))
        : 0;
      if (!best || points > best.points) {
        const record = {
          points,
          iou: value,
          latency: result.latency_ms,
          config: `w(${challengeParams.weights.color.toFixed(2)}/${challengeParams.weights.texture.toFixed(2)}/${challengeParams.weights.shape.toFixed(2)}) · ε ${challengeParams.bioinspired.exploration.toFixed(2)} · umbral ${challengeParams.threshold.toFixed(2)}`,
        };
        setBest(record);
        localStorage.setItem("wallyvision:challenge-best", JSON.stringify(record));
        notify(`Nuevo récord local: ${points} puntos.`, "success");
      } else {
        notify(`${points} puntos. El récord local sigue en ${best.points}.`, "info");
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : "Falló el desafío.", "error");
    } finally {
      setChallengeBusy(false);
    }
  };

  const updateWeight = (key: keyof typeof challengeParams.weights, value: number) => {
    setChallengeParams((p) => ({ ...p, weights: { ...p.weights, [key]: value } }));
  };

  const scoreboard = useMemo(
    () => [{ name: "Humano", points: humanPoints, detail: humanHit ? `${humanTime.toFixed(1)} s` : "sin acierto" }, { name: "WallyVision", points: machinePoints, detail: machine ? `${fmtMs(machine.latency_ms)} · IoU ${machineIou.toFixed(2)}` : "sin ejecutar" }],
    [humanPoints, machinePoints, humanHit, humanTime, machine, machineIou],
  );

  return (
    <div className="page page--game">
      <header className="page-heading">
        <div>
          <div className="eyebrow">Gamificación educativa</div>
          <h1>Juega con las mediciones, no con el azar</h1>
          <p>
            Tres modalidades que usan la verdad conocida solo para evaluar. Las puntuaciones se derivan de tiempos,
            IoU y latencias reales; las fórmulas están a la vista.
          </p>
        </div>
        <div className="heading-mark"><Gamepad2 size={46} /></div>
      </header>

      <div className="mode-grid">
        {MODES.map((item) => {
          const Icon = item.icon;
          return (
            <button key={item.id} type="button" className={`mode-card ${mode === item.id ? "is-active" : ""}`} onClick={() => switchMode(item.id)}>
              <Icon size={22} />
              <strong>{item.title}</strong>
              <small>{item.subtitle}</small>
            </button>
          );
        })}
      </div>

      <div className="game-layout">
        <div className="game-stage-column">
          <Section
            eyebrow={mode === "duel" ? "Ronda humana" : mode === "battle" ? "Arena de motores" : "Laboratorio de pesos"}
            title={round ? `Ronda seed ${round.labels.seed}` : "Genera una ronda"}
            action={
              <button type="button" className="ghost-button" onClick={generateRound} disabled={generating}>
                {generating ? <Spinner label="Generando" /> : <><RefreshCw size={14} /> Nueva ronda</>}
              </button>
            }
          >
            {!round && !generating && (
              <div className="game-intro">
                <div className="game-orbit" aria-hidden="true"><span /><span /><span /></div>
                <h3>{mode === "duel" ? "Tú primero." : mode === "battle" ? "Cinco motores, una escena." : "Ajusta la atención."}</h3>
                <p>
                  {mode === "duel"
                    ? "Se generará una escena con verdad conocida. Cronómetro en marcha: haz clic sobre el objetivo antes de que WallyVision lo encuentre."
                    : mode === "battle"
                      ? "Genera una escena y lanza los cinco motores sobre exactamente la misma imagen y referencia."
                      : "Modifica pesos de color, textura, forma y semántica. Puntúa el IoU real penalizando la latencia."}
                </p>
                <button type="button" className="primary-button" onClick={generateRound} disabled={generating}>
                  <Play size={15} /> Generar ronda
                </button>
              </div>
            )}
            {generating && (
              <div className="game-intro"><Spinner label="Generando escena con verdad conocida" /></div>
            )}
            {round && (
              <>
                <div className="game-timer-row">
                  <span className={`game-timer ${timerRunning ? "is-running" : ""}`}>
                    <Timer size={15} /> {humanTime.toFixed(1)} s
                  </span>
                  <span className="game-instruction">
                    {mode === "duel"
                      ? humanPoint
                        ? humanHit
                          ? "Acierto humano. Ahora compara con la máquina."
                          : "Fallo humano. La máquina puede hacerlo mejor."
                        : "Haz clic en el objetivo sobre la imagen."
                      : mode === "battle"
                        ? "Lanza la batalla cuando quieras."
                        : "Ajusta los pesos y ejecuta WallyVision."}
                  </span>
                </div>
                <div className="game-scene">
                  <div className="game-media" onClick={clickScene} role={mode === "duel" ? "button" : undefined} tabIndex={mode === "duel" ? 0 : undefined}>
                  <img src={assetUrl(round.scene)} alt="Escena del juego" />
                  <svg viewBox={`0 0 ${round.scene.width} ${round.scene.height}`} preserveAspectRatio="none">
                    {revealed && gt && (
                      <g>
                        <rect x={gt[0]} y={gt[1]} width={gt[2] - gt[0]} height={gt[3] - gt[1]} fill="rgba(216,239,107,0.09)" stroke="#d8ef6b" strokeWidth={4} strokeDasharray="12 8" />
                        <text x={gt[0]} y={gt[1] - 10} fill="#d8ef6b" fontSize={22} fontFamily="monospace">GROUND TRUTH</text>
                      </g>
                    )}
                    {humanPoint && (
                      <g>
                        <circle cx={humanPoint[0]} cy={humanPoint[1]} r={18} fill="none" stroke={humanHit ? "#d8ef6b" : "#ff9d7d"} strokeWidth={4} />
                        <line x1={humanPoint[0] - 26} y1={humanPoint[1]} x2={humanPoint[0] + 26} y2={humanPoint[1]} stroke={humanHit ? "#d8ef6b" : "#ff9d7d"} strokeWidth={3} />
                        <line x1={humanPoint[0]} y1={humanPoint[1] - 26} x2={humanPoint[0]} y2={humanPoint[1] + 26} stroke={humanHit ? "#d8ef6b" : "#ff9d7d"} strokeWidth={3} />
                      </g>
                    )}
                    {machine?.top_k[0] && (
                      <rect x={machine.top_k[0].bbox[0]} y={machine.top_k[0].bbox[1]} width={machine.top_k[0].bbox[2] - machine.top_k[0].bbox[0]} height={machine.top_k[0].bbox[3] - machine.top_k[0].bbox[1]} fill="rgba(243,179,76,0.08)" stroke="#f3b34c" strokeWidth={4} />
                    )}
                  </svg>
                  {mode === "duel" && !humanPoint && <div className="game-click-hint"><Crosshair size={18} /> Haz clic en el objetivo</div>}
                  </div>
                </div>
                {round.target && (
                  <div className="game-target-strip">
                    <img src={assetUrl(round.target)} alt="Objetivo" />
                    <div><span className="eyebrow">Objetivo buscado</span><p>Esta es la única información visual que recibe el motor.</p></div>
                  </div>
                )}
              </>
            )}
            {error && <p className="inline-error">{error}</p>}
          </Section>

          {mode === "duel" && round && (
            <Section eyebrow="Máquina vs. humano" title="Resultado de la ronda">
              <div className="duel-grid">
                <div className="duel-card">
                  <UserRound size={20} />
                  <span>Humano</span>
                  <strong>{humanPoints} pts</strong>
                  <small>{humanPoint ? `${humanHit ? "acierto" : "fallo"} · ${humanTime.toFixed(1)} s` : "esperando clic"}</small>
                </div>
                <div className="duel-card duel-card--machine">
                  <Bot size={20} />
                  <span>WallyVision E</span>
                  <strong>{machine ? machinePoints : "—"} pts</strong>
                  <small>{machine ? `${machineFound ? "acierto" : "sin acierto"} · ${fmtMs(machine.latency_ms)} · IoU ${machineIou.toFixed(2)}` : "sin ejecutar"}</small>
                </div>
              </div>
              {humanPoint && !machine && (
                <button type="button" className="primary-button full-width" onClick={runMachine} disabled={machineBusy}>
                  {machineBusy ? <Spinner label="Buscando" /> : <><Bot size={15} /> Ahora busca la máquina</>}
                </button>
              )}
              {humanPoint && machine && (
                <p className="microcopy">
                  Puntos humano = max(0, 100 − 1.4·segundos) si el clic cae dentro del objetivo.
                  Puntos máquina = max(0, 100·IoU − latencia_ms/100) si la detección aceptada tiene IoU ≥ 0.5.
                </p>
              )}
            </Section>
          )}

          {mode === "battle" && round && (
            <Section eyebrow="Comparación" title="Leaderboard de la ronda">
              <button type="button" className="primary-button full-width" onClick={runBattle} disabled={battleBusy}>
                {battleBusy ? <Spinner label="Ejecutando los cinco motores" /> : <><Swords size={15} /> Lanzar batalla</>}
              </button>
              {battle && (
                <div className="leaderboard">
                  {battle.map((row, i) => (
                    <div key={row.result.run_id} className={`leader-row ${i === 0 ? "is-winner" : ""}`}>
                      <span className="leader-rank">{i === 0 ? <Trophy size={16} /> : `0${i + 1}`}</span>
                      <EngineBadge engine={row.result.engine} label={row.result.engine_label.replace(/^[A-E] · /, "")} />
                      <span className={`status-dot status-dot--${row.result.status}`}>{row.result.status === "found" ? "encontrado" : row.result.status === "unavailable" ? "sin modelo" : "no encontrado"}</span>
                      <span>IoU <b>{row.bestIou.toFixed(3)}</b></span>
                      <span>{fmtMs(row.result.latency_ms)}</span>
                      <span className="leader-points">{row.points} pts</span>
                    </div>
                  ))}
                  <p className="microcopy">
                    Orden: IoU de la mejor detección aceptada y, en empate, menor latencia. Si un motor no detecta,
                    su puntuación es 0. No hay puntuaciones aleatorias.
                  </p>
                </div>
              )}
            </Section>
          )}

          {mode === "challenge" && round && (
            <Section eyebrow="Optimización" title="Compromiso precisión / latencia">
              <button type="button" className="primary-button full-width" onClick={runChallenge} disabled={challengeBusy}>
                {challengeBusy ? <Spinner label="Ejecutando WallyVision" /> : <><Wand2 size={15} /> Probar configuración</>}
              </button>
              {challengeResult && (
                <div className="challenge-result">
                  <Metric label="Puntos" value={best?.points ?? 0} tone="accent" />
                  <Metric label="IoU real" value={(gt ? iou(challengeResult.top_k[0]?.bbox ?? [0, 0, 0, 0], gt) : 0).toFixed(3)} />
                  <Metric label="Latencia" value={fmtMs(challengeResult.latency_ms)} />
                  <Metric label="Estado" value={challengeResult.status === "found" ? "encontrado" : "no encontrado"} />
                </div>
              )}
              {best && (
                <div className="best-record">
                  <Medal size={16} />
                  <div>
                    <strong>Récord local: {best.points} pts</strong>
                    <small>{best.config}</small>
                  </div>
                </div>
              )}
            </Section>
          )}
        </div>

        <aside className="game-sidebar">
          <Section eyebrow="Puntuación" title="Marcador de la ronda">
            <div className="duel-scoreboard">
              {scoreboard.map((entry) => (
                <div key={entry.name}>
                  <span>{entry.name}</span>
                  <b>{entry.points}</b>
                  <small>{entry.detail}</small>
                </div>
              ))}
            </div>
            <p className="microcopy">
              La latencia se mide en el backend y no se modifica para la animación. El clic humano se evalúa contra
              la caja real del generador.
            </p>
          </Section>

          {mode === "challenge" && (
            <Section eyebrow="Pesos" title="Ajusta WallyVision">
              <div className="challenge-weights">
                <Slider label="C · color" value={challengeParams.weights.color} min={0} max={1} step={0.01} onChange={(v) => updateWeight("color", v)} format={(v) => v.toFixed(2)} />
                <Slider label="T · textura" value={challengeParams.weights.texture} min={0} max={1} step={0.01} onChange={(v) => updateWeight("texture", v)} format={(v) => v.toFixed(2)} />
                <Slider label="F · forma" value={challengeParams.weights.shape} min={0} max={1} step={0.01} onChange={(v) => updateWeight("shape", v)} format={(v) => v.toFixed(2)} />
                <Slider label="S · semántica" value={challengeParams.weights.semantic} min={0} max={1} step={0.01} onChange={(v) => updateWeight("semantic", v)} format={(v) => v.toFixed(2)} />
                <Slider label="V · IOR" value={challengeParams.weights.visited} min={0} max={1} step={0.01} onChange={(v) => updateWeight("visited", v)} format={(v) => v.toFixed(2)} />
                <Slider label="Exploración ε" value={challengeParams.bioinspired.exploration} min={0} max={0.4} step={0.01} onChange={(v) => setChallengeParams((p) => ({ ...p, bioinspired: { ...p.bioinspired, exploration: v } }))} format={(v) => `${Math.round(v * 100)}%`} />
                <Slider label="Umbral" value={challengeParams.threshold} min={0.05} max={0.9} step={0.01} onChange={(v) => setChallengeParams((p) => ({ ...p, threshold: v }))} format={(v) => v.toFixed(2)} />
              </div>
              <p className="microcopy">
                Puntos = max(0, 100·IoU − latencia_ms/100). Se muestra el IoU medido, no una probabilidad.
              </p>
            </Section>
          )}

          <Section eyebrow="Reglas" title="Qué se mide">
            <ul className="contract-list">
              <li><Target size={14} /> Verdad conocida solo para evaluar.</li>
              <li><Timer size={14} /> Cronómetro humano real, desde el render.</li>
              <li><Bot size={14} /> Latencia del backend, no de la UI.</li>
              <li><Medal size={14} /> Puntuaciones derivadas de aciertos y IoU.</li>
            </ul>
          </Section>
        </aside>
      </div>
    </div>
  );
}
