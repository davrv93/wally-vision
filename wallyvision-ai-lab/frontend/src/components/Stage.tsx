import { useEffect, useRef, useState } from "react";
import type { Asset, Bbox, SearchResult, TraceStep } from "../types";
import { assetUrl } from "../api";
import { colorForEngine, fmtScore, iou } from "../utils";

interface StageProps {
  asset: Asset | null;
  result: SearchResult | null;
  step: TraceStep | null;
  showHeatmap: boolean;
  showRegions: boolean;
  showBoxes: boolean;
  showTopK: boolean;
  showKeypoints: boolean;
  roi: Bbox | null;
  roiMode: boolean;
  setRoiMode: (active: boolean) => void;
  onRoiChange: (roi: Bbox | null) => void;
  targetUrl?: string;
  animationActive?: boolean;
}

function bboxFromPoints(a: [number, number], b: [number, number]): Bbox {
  return [
    Math.min(a[0], b[0]),
    Math.min(a[1], b[1]),
    Math.max(a[0], b[0]),
    Math.max(a[1], b[1]),
  ];
}

function statusColor(status: string): string {
  if (status === "accepted") return "#d8ef6b";
  if (status === "split") return "#74d6c5";
  if (status === "discarded") return "#5e6c6d";
  if (status === "verifying") return "#f3b34c";
  return "#7f8f8d";
}

function Heatmap({ result }: { result: SearchResult }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !result.heatmap || !result.heatmap.values.length) return;
    const heat = result.heatmap;
    canvas.width = heat.width;
    canvas.height = heat.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const image = ctx.createImageData(heat.width, heat.height);
    for (let y = 0; y < heat.height; y++) {
      for (let x = 0; x < heat.width; x++) {
        const v = Math.max(0, Math.min(1, heat.values[y]?.[x] ?? 0));
        const idx = (y * heat.width + x) * 4;
        // dark → cyan → lime → amber
        const stops = [
          [16, 35, 38],
          [32, 132, 132],
          [116, 214, 140],
          [240, 190, 75],
        ];
        const scaled = v * (stops.length - 1);
        const k = Math.min(stops.length - 2, Math.floor(scaled));
        const t = scaled - k;
        image.data[idx] = stops[k][0] + (stops[k + 1][0] - stops[k][0]) * t;
        image.data[idx + 1] = stops[k][1] + (stops[k + 1][1] - stops[k][1]) * t;
        image.data[idx + 2] = stops[k][2] + (stops[k + 1][2] - stops[k][2]) * t;
        image.data[idx + 3] = Math.round(35 + v * 190);
      }
    }
    ctx.putImageData(image, 0, 0);
  }, [result]);
  if (!result.heatmap) return null;
  const b = result.heatmap.bounds ?? [0, 0, result.image_size.width, result.image_size.height];
  const width = result.image_size.width;
  const height = result.image_size.height;
  return (
    <canvas
      ref={ref}
      className="stage-heatmap"
      style={{
        left: `${(b[0] / width) * 100}%`,
        top: `${(b[1] / height) * 100}%`,
        width: `${((b[2] - b[0]) / width) * 100}%`,
        height: `${((b[3] - b[1]) / height) * 100}%`,
      }}
    />
  );
}

export default function Stage({
  asset,
  result,
  step,
  showHeatmap,
  showRegions,
  showBoxes,
  showTopK,
  showKeypoints,
  roi,
  roiMode,
  setRoiMode,
  onRoiChange,
  animationActive,
}: StageProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [dragStart, setDragStart] = useState<[number, number] | null>(null);
  const [draft, setDraft] = useState<Bbox | null>(null);
  if (!asset) {
    return (
      <div className="stage stage--empty">
        <div className="stage-empty-art" aria-hidden="true">
          <span className="crosshair-h" />
          <span className="crosshair-v" />
          <span className="target-ring" />
        </div>
        <div>
          <strong>Sin imagen de búsqueda</strong>
          <p>Carga una escena, elige una muestra o genera un escenario sintético.</p>
        </div>
      </div>
    );
  }
  const width = asset.width;
  const height = asset.height;
  const pointFromEvent = (event: React.PointerEvent): [number, number] => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return [0, 0];
    return [
      Math.max(0, Math.min(width, ((event.clientX - rect.left) / rect.width) * width)),
      Math.max(0, Math.min(height, ((event.clientY - rect.top) / rect.height) * height)),
    ];
  };
  const handleDown = (event: React.PointerEvent) => {
    if (!roiMode) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const p = pointFromEvent(event);
    setDragStart(p);
    setDraft([p[0], p[1], p[0] + 1, p[1] + 1]);
  };
  const handleMove = (event: React.PointerEvent) => {
    if (!roiMode || !dragStart) return;
    setDraft(bboxFromPoints(dragStart, pointFromEvent(event)));
  };
  const handleUp = (event: React.PointerEvent) => {
    if (!roiMode || !dragStart) return;
    const p = pointFromEvent(event);
    const next = bboxFromPoints(dragStart, p);
    setDragStart(null);
    setDraft(null);
    if (next[2] - next[0] > 20 && next[3] - next[1] > 20) {
      onRoiChange(next.map((v) => Math.round(v)) as Bbox);
      setRoiMode(false);
    }
  };
  const accepted = result?.detections ?? [];
  const topk = result?.top_k ?? [];
  const regions = result?.trace.regions ?? [];
  const pendingRegions = result?.trace.pending ?? [];
  const discardedRegions = result?.trace.discarded ?? [];
  const regionById = new Map(regions.map((region) => [region.id, region]));
  const windows = result?.trace.windows ?? [];
  const keypoints = result?.trace.image_keypoints ?? [];
  const matches = result?.trace.matches ?? [];
  const currentBox = step?.candidate_bbox ?? step?.bbox ?? null;
  const scoreFont = Math.max(11, Math.round(width * 0.011));
  const stroke = Math.max(1.2, width * 0.0015);
  return (
    <div className={`stage ${roiMode ? "stage--roi-mode" : ""}`}>
      <div className="stage-image-wrap">
        <img src={assetUrl(asset)} alt="Imagen de búsqueda" draggable={false} />
        {result && showHeatmap && <Heatmap result={result} />}
        <svg
          ref={svgRef}
          className="stage-overlay"
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          onPointerDown={handleDown}
          onPointerMove={handleMove}
          onPointerUp={handleUp}
          onPointerCancel={() => {
            setDragStart(null);
            setDraft(null);
          }}
        >
          {roi && (
            <g>
              <rect
                x={roi[0]}
                y={roi[1]}
                width={roi[2] - roi[0]}
                height={roi[3] - roi[1]}
                fill="rgba(216,239,107,0.045)"
                stroke="#d8ef6b"
                strokeWidth={stroke * 1.6}
                strokeDasharray={`${stroke * 5} ${stroke * 3}`}
              />
              <text x={roi[0] + 8} y={roi[1] + scoreFont + 4} fill="#d8ef6b" fontSize={scoreFont} fontFamily="monospace">
                ROI
              </text>
            </g>
          )}
          {draft && (
            <rect
              x={draft[0]}
              y={draft[1]}
              width={draft[2] - draft[0]}
              height={draft[3] - draft[1]}
              fill="rgba(216,239,107,0.08)"
              stroke="#d8ef6b"
              strokeWidth={stroke * 1.6}
              strokeDasharray="6 4"
            />
          )}
          {result && showRegions &&
            regions
              .filter((region) => region.parent !== null && regionById.has(region.parent))
              .slice(0, 140)
              .map((region) => {
                const parent = regionById.get(region.parent!)!;
                return (
                  <line
                    key={`tree-${region.id}`}
                    x1={(parent.bbox[0] + parent.bbox[2]) / 2}
                    y1={(parent.bbox[1] + parent.bbox[3]) / 2}
                    x2={(region.bbox[0] + region.bbox[2]) / 2}
                    y2={(region.bbox[1] + region.bbox[3]) / 2}
                    stroke={region.status === "discarded" ? "#5e6c6d" : "#74d6c5"}
                    strokeWidth={stroke * 0.65}
                    strokeOpacity={0.28}
                  />
                );
              })}
          {result && showRegions &&
            pendingRegions.slice(0, 60).map((region) => (
              <rect
                key={`pending-${region.id}`}
                x={region.bbox[0]}
                y={region.bbox[1]}
                width={region.bbox[2] - region.bbox[0]}
                height={region.bbox[3] - region.bbox[1]}
                fill="none"
                stroke="#f3b34c"
                strokeWidth={stroke * 0.65}
                strokeDasharray="2 7"
                strokeOpacity={0.32}
              />
            ))}
          {result && showRegions &&
            discardedRegions.slice(0, 60).map((region) => (
              <rect
                key={`discarded-${region.id}`}
                x={region.bbox[0]}
                y={region.bbox[1]}
                width={region.bbox[2] - region.bbox[0]}
                height={region.bbox[3] - region.bbox[1]}
                fill="none"
                stroke="#5e6c6d"
                strokeWidth={stroke * 0.55}
                strokeDasharray="1 6"
                strokeOpacity={0.26}
              />
            ))}
          {result && showRegions &&
            regions.slice(0, 260).map((region) => {
              const isCurrent = step?.node_id !== undefined && step.node_id === region.id;
              return (
                <rect
                  key={`r-${region.id}`}
                  x={region.bbox[0]}
                  y={region.bbox[1]}
                  width={region.bbox[2] - region.bbox[0]}
                  height={region.bbox[3] - region.bbox[1]}
                  fill={isCurrent ? "rgba(216,239,107,0.14)" : "transparent"}
                  stroke={isCurrent ? "#d8ef6b" : statusColor(region.status)}
                  strokeWidth={isCurrent ? stroke * 2 : stroke * 0.8}
                  strokeOpacity={region.status === "discarded" ? 0.35 : 0.7}
                  strokeDasharray={region.status === "split" ? undefined : "3 5"}
                />
              );
            })}
          {result && !showRegions && !animationActive && (
            <rect
              x={0}
              y={0}
              width={width}
              height={height}
              fill="none"
              stroke="transparent"
            />
          )}
          {result && showBoxes &&
            windows.slice(0, 70).map((window, i) => (
              <rect
                key={`w-${i}`}
                x={window.bbox[0]}
                y={window.bbox[1]}
                width={window.bbox[2] - window.bbox[0]}
                height={window.bbox[3] - window.bbox[1]}
                fill="none"
                stroke={colorForEngine(result.engine)}
                strokeWidth={stroke * 0.55}
                strokeOpacity={0.18 + (window.score ?? 0) * 0.3}
              />
            ))}
          {result && showKeypoints &&
            keypoints.slice(0, 260).map((kp, i) => (
              <circle key={`k-${i}`} cx={kp.x} cy={kp.y} r={Math.max(1.6, kp.size / 14)} fill="#b6a4ff" fillOpacity={0.72} />
            ))}
          {result &&
            showKeypoints &&
            matches
              .filter((m) => m.inlier)
              .slice(0, 40)
              .map((m, i) => (
                <g key={`m-${i}`}>
                  <circle cx={m.image[0]} cy={m.image[1]} r={stroke * 3.2} fill="#d8ef6b" fillOpacity={0.8} />
                  <line
                    x1={m.image[0] - 18}
                    y1={m.image[1]}
                    x2={m.image[0] + 18}
                    y2={m.image[1]}
                    stroke="#d8ef6b"
                    strokeWidth={stroke * 0.7}
                  />
                  <line
                    x1={m.image[0]}
                    y1={m.image[1] - 18}
                    x2={m.image[0]}
                    y2={m.image[1] + 18}
                    stroke="#d8ef6b"
                    strokeWidth={stroke * 0.7}
                  />
                </g>
              ))}
          {result &&
            topk.map((det, i) => {
              const isAccepted = accepted.some((d) => iou(d.bbox, det.bbox) > 0.92);
              const color = isAccepted
                ? "#d8ef6b"
                : result.engine === "bioinspired"
                  ? "#f3b34c"
                  : colorForEngine(result.engine);
              if (!isAccepted && !showTopK) return null;
              const label = `${isAccepted ? "MATCH" : `TOP ${i + 1}`} ${fmtScore(det.score)}`;
              return (
                <g key={`d-${i}`}>
                  <rect
                    x={det.bbox[0]}
                    y={det.bbox[1]}
                    width={det.bbox[2] - det.bbox[0]}
                    height={det.bbox[3] - det.bbox[1]}
                    fill={isAccepted ? "rgba(216,239,107,0.055)" : "transparent"}
                    stroke={color}
                    strokeWidth={isAccepted ? stroke * 2.2 : stroke * 1.1}
                    strokeDasharray={isAccepted ? undefined : "7 4"}
                    strokeOpacity={isAccepted ? 1 : 0.72}
                  />
                  <g transform={`translate(${det.bbox[0]}, ${Math.max(scoreFont + 4, det.bbox[1])})`}>
                    <rect
                      x={0}
                      y={-scoreFont - 6}
                      width={Math.max(66, label.length * scoreFont * 0.62)}
                      height={scoreFont + 8}
                      fill="#0b1114"
                      opacity={0.9}
                    />
                    <text x={5} y={-4} fill={color} fontSize={scoreFont} fontFamily="monospace">
                      {label}
                    </text>
                  </g>
                </g>
              );
            })}
          {result && accepted.length === 0 && (
            <g>
              <rect x={width * 0.03} y={height * 0.86} width={width * 0.4} height={height * 0.07} fill="#0b1114" opacity={0.85} />
              <text x={width * 0.045} y={height * 0.905} fill="#ff9d7d" fontSize={scoreFont * 1.1} fontFamily="monospace">
                OBJETO NO ENCONTRADO
              </text>
            </g>
          )}
          {currentBox && animationActive && (
            <g>
              <rect
                x={currentBox[0]}
                y={currentBox[1]}
                width={currentBox[2] - currentBox[0]}
                height={currentBox[3] - currentBox[1]}
                fill="rgba(216,239,107,0.10)"
                stroke={step?.type === "accept" ? "#d8ef6b" : "#f3b34c"}
                strokeWidth={stroke * 2.2}
              />
              <text
                x={currentBox[0] + 4}
                y={currentBox[1] - 5}
                fill={step?.type === "accept" ? "#d8ef6b" : "#f3b34c"}
                fontSize={scoreFont}
                fontFamily="monospace"
              >
                {step?.type?.toUpperCase()} · P {step?.priority?.toFixed(2) ?? "—"}
              </text>
            </g>
          )}
        </svg>
        {roiMode && (
          <div className="roi-hint">
            <span>Arrastra sobre la imagen para delimitar la región de búsqueda</span>
            <button type="button" className="mini-button" onClick={() => setRoiMode(false)}>
              Cancelar
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
