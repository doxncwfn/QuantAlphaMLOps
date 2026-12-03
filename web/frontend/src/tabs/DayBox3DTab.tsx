import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, useThree } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import {
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Plus,
  RotateCcw,
  Search,
  X,
} from "lucide-react";
import { api, fmt } from "../lib/api";
import type { Box3DResponse, Box3DSlice, StockSearchItem } from "../lib/types";

interface DayBox3DTabProps {
  source: string;
  role: string;
  sleeve: string;
  targetDate: string;
  onDateChange: (d: string) => void;
  pinnedIds: number[];
  onPinnedChange: (ids: number[]) => void;
  onOpenStock: (securityId: number) => void;
}

type CameraPreset = "iso" | "top" | "front" | "slice";
type RenderMode = "candles" | "ribbons" | "both";

const BOX_W = 16; // X: time [t-L .. t+h]
const BOX_H = 8; // Y: normalized return %
const BOX_D = 12; // Z: cross-sectional predicted rank lanes

const QUICK_DAYS = [
  { label: "COVID '20", date: "2020-03-16" },
  { label: "RateShock '22", date: "2022-06-15" },
  { label: "Volmag '18", date: "2018-12-24" },
  { label: "Latest", date: "2024-12-20" },
];

/** Crisp WebGL canvas-texture sprite label: zero nested React DOM roots, zero unmount errors. */
function SpriteLabel({
  text,
  position,
  color = "#CBD5E1",
  bg = "rgba(11,16,26,0.78)",
  border,
  scale = 1.0,
  opacity = 1.0,
}: {
  text: string;
  position: [number, number, number];
  color?: string;
  bg?: string;
  border?: string;
  scale?: number;
  opacity?: number;
}) {
  const { tex, aspect } = useMemo(() => {
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d")!;
    const font = '600 28px "JetBrains Mono", ui-monospace, monospace';
    ctx.font = font;
    const tw = Math.ceil(ctx.measureText(text).width);
    const padX = 16;
    const padY = 10;
    canvas.width = Math.max(64, tw + padX * 2);
    canvas.height = 46 + padY;
    ctx.font = font;
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (border) {
      ctx.strokeStyle = border;
      ctx.lineWidth = 3;
      ctx.strokeRect(1.5, 1.5, canvas.width - 3, canvas.height - 3);
    }
    ctx.fillStyle = color;
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    ctx.fillText(text, canvas.width / 2, canvas.height / 2 + 1);
    const t = new THREE.CanvasTexture(canvas);
    t.minFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    return { tex: t, aspect: canvas.width / canvas.height };
  }, [text, color, bg, border]);

  useEffect(() => () => tex.dispose(), [tex]);

  const h = 0.42 * scale;
  return (
    <sprite position={position} scale={[h * aspect, h, 1]}>
      <spriteMaterial map={tex} transparent opacity={opacity} depthTest={false} />
    </sprite>
  );
}

function CameraRig({ preset, tick }: { preset: CameraPreset; tick: number }) {
  const { camera } = useThree();
  useEffect(() => {
    const positions: Record<CameraPreset, [number, number, number]> = {
      iso: [19.5, 11.2, 20.5],
      top: [0.01, 25, 0.01],
      front: [0, 2.2, 24],
      slice: [24, 3.2, 0.01],
    };
    const [x, y, z] = positions[preset];
    camera.position.set(x, y, z);
    camera.lookAt(0, 0, 0);
  }, [preset, tick, camera]);
  return null;
}

interface SceneProps {
  data: Box3DResponse;
  renderMode: RenderMode;
  hoveredIdx: number | null;
  onHover: (idx: number | null) => void;
  onClickStock: (securityId: number) => void;
  preset: CameraPreset;
  presetTick: number;
}

function ChartBoxScene({
  data,
  renderMode,
  hoveredIdx,
  onHover,
  onClickStock,
  preset,
  presetTick,
}: SceneProps) {
  const nDates = Math.max(data.box_dates.length, 2);
  const nSlices = Math.max(data.slices.length, 1);
  const yAbs = Math.max(Math.abs(data.y_bounds[0]), Math.abs(data.y_bounds[1]), 12);
  const yClamp = Math.min(yAbs, 45);

  const mapX = (xi: number) => -BOX_W / 2 + (xi / (nDates - 1)) * BOX_W;
  const mapY = (pct: number) => {
    const clamped = Math.max(-yClamp, Math.min(yClamp, pct));
    return (clamped / yClamp) * (BOX_H / 2 - 0.35);
  };
  const mapZ = (zi: number) =>
    nSlices === 1 ? 0 : -BOX_D / 2 + 0.7 + (zi / (nSlices - 1)) * (BOX_D - 1.4);

  const decX = mapX(data.decision_x_index);

  // Build InstancedMesh matrices, colors, and instance -> slice index map (so clicking a candle works in ANY view!)
  const { bodyCount, bodies, wicks, instanceToSlice } = useMemo(() => {
    const bList: Array<{ mat: THREE.Matrix4; col: THREE.Color }> = [];
    const wList: Array<{ mat: THREE.Matrix4; col: THREE.Color }> = [];
    const sliceIdxMap: number[] = [];
    const dummy = new THREE.Object3D();
    const dx = BOX_W / Math.max(nDates, 20);
    const bodyW = Math.min(0.18, dx * 0.65);
    const bodyD = Math.min(0.24, (BOX_D / Math.max(nSlices, 8)) * 0.36);

    data.slices.forEach((sl, zi) => {
      const zPos = mapZ(zi);
      const dimmed = hoveredIdx !== null && hoveredIdx !== zi;
      for (const [xi, o, h, l, c] of sl.candles) {
        const xPos = mapX(xi);
        const yO = mapY(o);
        const yC = mapY(c);
        const yH = mapY(h);
        const yL = mapY(l);
        const isUp = c >= o;
        const postDecision = xi >= data.decision_x_index;

        let hex = isUp ? (postDecision ? "#34D399" : "#10B981") : postDecision ? "#FB7185" : "#EF4444";
        if (sl.leg === "pinned" && !postDecision) hex = isUp ? "#38BDF8" : "#F59E0B";
        const col = new THREE.Color(hex);
        if (dimmed) col.multiplyScalar(0.16);
        else if (hoveredIdx === zi) col.multiplyScalar(1.28);

        const bH = Math.max(0.035, Math.abs(yC - yO));
        dummy.position.set(xPos, (yO + yC) / 2, zPos);
        dummy.scale.set(bodyW, bH, bodyD);
        dummy.updateMatrix();
        bList.push({ mat: dummy.matrix.clone(), col });
        sliceIdxMap.push(zi);

        const wH = Math.max(0.04, yH - yL);
        dummy.position.set(xPos, (yH + yL) / 2, zPos);
        dummy.scale.set(bodyW * 0.22, wH, bodyD * 0.25);
        dummy.updateMatrix();
        wList.push({ mat: dummy.matrix.clone(), col: col.clone().multiplyScalar(0.85) });
      }
    });
    return { bodyCount: bList.length, bodies: bList, wicks: wList, instanceToSlice: sliceIdxMap };
  }, [data, hoveredIdx, nDates, nSlices, yClamp]);

  const bodyMeshRef = useRef<THREE.InstancedMesh | null>(null);
  const wickMeshRef = useRef<THREE.InstancedMesh | null>(null);

  useEffect(() => {
    const bm = bodyMeshRef.current;
    const wm = wickMeshRef.current;
    if (!bm || !wm) return;
    bodies.forEach((b, i) => {
      bm.setMatrixAt(i, b.mat);
      bm.setColorAt(i, b.col);
    });
    wicks.forEach((w, i) => {
      wm.setMatrixAt(i, w.mat);
      wm.setColorAt(i, w.col);
    });
    bm.instanceMatrix.needsUpdate = true;
    if (bm.instanceColor) bm.instanceColor.needsUpdate = true;
    wm.instanceMatrix.needsUpdate = true;
    if (wm.instanceColor) wm.instanceColor.needsUpdate = true;
  }, [bodies, wicks]);

  const boxEdges = useMemo(() => new THREE.EdgesGeometry(new THREE.BoxGeometry(BOX_W, BOX_H, BOX_D)), []);
  const planeEdges = useMemo(() => new THREE.EdgesGeometry(new THREE.PlaneGeometry(BOX_D, BOX_H)), []);

  return (
    <>
      <color attach="background" args={["#090B10"]} />
      <ambientLight intensity={0.78} />
      <directionalLight position={[12, 18, 12]} intensity={0.9} />
      <directionalLight position={[-12, -6, -10]} intensity={0.35} color="#38BDF8" />
      <CameraRig preset={preset} tick={presetTick} />
      <OrbitControls makeDefault enableDamping dampingFactor={0.08} maxDistance={48} minDistance={7} />

      <lineSegments geometry={boxEdges}>
        <lineBasicMaterial color="#273248" transparent opacity={0.85} />
      </lineSegments>

      <gridHelper args={[BOX_W, 16, "#1E293B", "#141A26"]} position={[0, -BOX_H / 2, 0]} />
      <mesh position={[0, 0, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[BOX_W, BOX_D]} />
        <meshBasicMaterial color="#38BDF8" transparent opacity={0.03} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>

      {/* Translucent Cyan Vertical Decision Date Plane (x = t) */}
      <group position={[decX, 0, 0]} rotation={[0, Math.PI / 2, 0]}>
        <mesh>
          <planeGeometry args={[BOX_D, BOX_H]} />
          <meshBasicMaterial color="#38BDF8" transparent opacity={0.12} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
        <lineSegments geometry={planeEdges}>
          <lineBasicMaterial color="#38BDF8" transparent opacity={0.9} />
        </lineSegments>
      </group>

      <SpriteLabel
        text={`DECISION t = ${data.resolved_date}`}
        position={[decX, BOX_H / 2 + 0.65, -BOX_D / 2]}
        color="#7DD3FC"
        border="#38BDF8"
        scale={1.25}
      />
      <SpriteLabel
        text={`t-${data.lookback} (${data.box_dates[0]})`}
        position={[-BOX_W / 2, -BOX_H / 2 - 0.55, BOX_D / 2]}
        color="#94A3B8"
        scale={0.95}
      />
      <SpriteLabel
        text={`t+${data.horizon} (${data.box_dates[data.box_dates.length - 1]})`}
        position={[BOX_W / 2, -BOX_H / 2 - 0.55, BOX_D / 2]}
        color="#7DD3FC"
        scale={0.95}
      />
      <SpriteLabel text={`+${yClamp.toFixed(0)}%`} position={[-BOX_W / 2 - 1.1, BOX_H / 2 - 0.3, -BOX_D / 2]} color="#34D399" scale={0.9} />
      <SpriteLabel text="0%" position={[-BOX_W / 2 - 0.9, 0, -BOX_D / 2]} color="#94A3B8" scale={0.9} />
      <SpriteLabel text={`-${yClamp.toFixed(0)}%`} position={[-BOX_W / 2 - 1.1, -BOX_H / 2 + 0.3, -BOX_D / 2]} color="#FB7185" scale={0.9} />

      {/* Direct Candle Body Picking -> works accurately in ISO, TOP, FRONT, and SLICE views! */}
      {(renderMode === "candles" || renderMode === "both") && bodyCount > 0 && (
        <>
          <instancedMesh
            ref={bodyMeshRef}
            args={[undefined, undefined, bodyCount]}
            onPointerOver={(e) => {
              e.stopPropagation();
              if (e.instanceId !== undefined) onHover(instanceToSlice[e.instanceId] ?? null);
            }}
            onPointerOut={(e) => {
              e.stopPropagation();
              onHover(null);
            }}
            onClick={(e) => {
              e.stopPropagation();
              if (e.instanceId !== undefined) {
                const zi = instanceToSlice[e.instanceId];
                const sl = data.slices[zi];
                if (sl) onClickStock(sl.security_id);
              }
            }}
          >
            <boxGeometry args={[1, 1, 1]} />
            <meshStandardMaterial roughness={0.4} metalness={0.15} />
          </instancedMesh>
          <instancedMesh ref={wickMeshRef} args={[undefined, undefined, bodyCount]}>
            <boxGeometry args={[1, 1, 1]} />
            <meshBasicMaterial />
          </instancedMesh>
        </>
      )}

      {/* Per-Slice Base Rails, Ribbons, Ticker Labels & Invisible Hit Bars (horizontal floor strip works in TOP/SLICE too!) */}
      {data.slices.map((sl, zi) => {
        const zPos = mapZ(zi);
        const focused = hoveredIdx === zi;
        const dimmed = hoveredIdx !== null && !focused;
        const legColor = sl.leg === "long" ? "#10B981" : sl.leg === "pinned" ? "#F59E0B" : "#EF4444";
        const ribbonPts: Array<[number, number, number]> = sl.candles.map(([xi, , , , c]) => [
          mapX(xi),
          mapY(c),
          zPos,
        ]);
        const laneDepth = Math.min(0.55, (BOX_D / Math.max(nSlices, 4)) * 0.8);

        return (
          <group key={sl.security_id}>
            <Line
              points={[
                [-BOX_W / 2, -BOX_H / 2 + 0.02, zPos],
                [BOX_W / 2, -BOX_H / 2 + 0.02, zPos],
              ]}
              color={focused ? "#38BDF8" : legColor}
              lineWidth={focused ? 2.2 : 1}
              transparent
              opacity={dimmed ? 0.12 : focused ? 0.95 : 0.35}
            />

            {(renderMode === "ribbons" || renderMode === "both" || focused) && ribbonPts.length > 1 && (
              <Line
                points={ribbonPts}
                color={focused ? "#38BDF8" : legColor}
                lineWidth={focused ? 2.6 : 1.5}
                transparent
                opacity={dimmed ? 0.12 : 0.92}
              />
            )}

            <SpriteLabel
              text={`${sl.ticker} #${sl.pred_rank ?? "?"}`}
              position={[-BOX_W / 2 - 1.15, -BOX_H / 2 + 0.18, zPos]}
              color={focused ? "#7DD3FC" : legColor}
              border={focused ? "#38BDF8" : undefined}
              scale={focused ? 1.05 : 0.78}
              opacity={dimmed ? 0.25 : 0.95}
            />

            {/* Horizontal lane hit box (lets TOP & SLICE views pick stocks cleanly!) */}
            <mesh
              position={[0, -BOX_H / 2 + 0.06, zPos]}
              rotation={[-Math.PI / 2, 0, 0]}
              onPointerOver={(e) => {
                e.stopPropagation();
                onHover(zi);
              }}
              onPointerOut={(e) => {
                e.stopPropagation();
                onHover(null);
              }}
              onClick={(e) => {
                e.stopPropagation();
                onClickStock(sl.security_id);
              }}
            >
              <planeGeometry args={[BOX_W, laneDepth]} />
              <meshBasicMaterial transparent opacity={0} depthWrite={false} side={THREE.DoubleSide} />
            </mesh>
          </group>
        );
      })}
    </>
  );
}

export function DayBox3DTab({
  source,
  role,
  sleeve,
  targetDate,
  onDateChange,
  pinnedIds,
  onPinnedChange,
  onOpenStock,
}: DayBox3DTabProps) {
  const [topK, setTopK] = useState(10);
  const [lookback, setLookback] = useState(60);
  const [horizon, setHorizon] = useState(5);
  const [renderMode, setRenderMode] = useState<RenderMode>("candles");
  const [preset, setPreset] = useState<CameraPreset>("iso");
  const [presetTick, setPresetTick] = useState(0);
  const [customOnly, setCustomOnly] = useState(false);
  const [excludedIds, setExcludedIds] = useState<number[]>([]);

  const [data, setData] = useState<Box3DResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  // Add desired stock search inside Tab 4
  const [addQ, setAddQ] = useState("");
  const [addHits, setAddHits] = useState<StockSearchItem[]>([]);
  const [addOpen, setAddOpen] = useState(false);

  useEffect(() => {
    if (!addOpen) return;
    const ac = new AbortController();
    const t = setTimeout(() => {
      api
        .searchStocks(addQ, 12, ac.signal)
        .then((r) => setAddHits(r.items))
        .catch(() => {});
    }, 100);
    return () => {
      clearTimeout(t);
      ac.abort();
    };
  }, [addQ, addOpen]);

  // ArrowLeft / ArrowRight steps day slice when not typing
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "ArrowLeft" && data?.prev_date) onDateChange(data.prev_date);
      if (e.key === "ArrowRight" && data?.next_date) onDateChange(data.next_date);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [data, onDateChange]);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    setErr(null);
    setHoveredIdx(null);
    api
      .box3d(
        {
          source,
          role,
          sleeve,
          date: targetDate || undefined,
          top_k: topK,
          bot_k: topK,
          lookback,
          horizon,
          pin_ids: pinnedIds.length ? pinnedIds.join(",") : undefined,
          exclude_ids: excludedIds.length ? excludedIds.join(",") : undefined,
          custom_only: customOnly && pinnedIds.length > 0,
        },
        ac.signal,
      )
      .then((res) => setData(res))
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      })
      .finally(() => setLoading(false));
    return () => ac.abort();
  }, [source, role, sleeve, targetDate, topK, lookback, horizon, pinnedIds, excludedIds, customOnly]);

  const activeSlice: Box3DSlice | null =
    data && hoveredIdx !== null ? data.slices[hoveredIdx] ?? null : null;

  const hitRate = useMemo(() => {
    if (!data) return null;
    const valid = data.slices.filter((s) => s.hit !== null);
    if (!valid.length) return null;
    return (valid.filter((s) => s.hit).length / valid.length) * 100;
  }, [data]);

  return (
    <div className="flex flex-col gap-2">
      {/* Row 1: Day Slice Navigator + Box Parameters + Camera Presets */}
      <div className="term-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold mr-1">
            Day Slice (t):
          </span>
          <button
            disabled={!data?.prev5_date}
            onClick={() => data?.prev5_date && onDateChange(data.prev5_date)}
            className="h-6 px-1.5 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] text-slate-300 hover:border-sky-400/60 disabled:opacity-35"
            title="-5 trading days"
          >
            <ChevronsLeft className="h-3.5 w-3.5" />
          </button>
          <button
            disabled={!data?.prev_date}
            onClick={() => data?.prev_date && onDateChange(data.prev_date)}
            className="h-6 px-1.5 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] text-slate-300 hover:border-sky-400/60 disabled:opacity-35"
            title="Previous trading day (←)"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
          <input
            type="date"
            min={data?.date_min}
            max={data?.date_max}
            value={data?.resolved_date ?? targetDate}
            onChange={(e) => e.target.value && onDateChange(e.target.value)}
            className="term-input h-6 px-2 text-[11px]"
          />
          <button
            disabled={!data?.next_date}
            onClick={() => data?.next_date && onDateChange(data.next_date)}
            className="h-6 px-1.5 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] text-slate-300 hover:border-sky-400/60 disabled:opacity-35"
            title="Next trading day (→)"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
          <button
            disabled={!data?.next5_date}
            onClick={() => data?.next5_date && onDateChange(data.next5_date)}
            className="h-6 px-1.5 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] text-slate-300 hover:border-sky-400/60 disabled:opacity-35"
            title="+5 trading days"
          >
            <ChevronsRight className="h-3.5 w-3.5" />
          </button>

          {QUICK_DAYS.map((q) => (
            <button
              key={q.label}
              onClick={() => onDateChange(q.date)}
              className="h-6 px-1.5 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] text-[10px] text-slate-400 hover:text-cyan-300 hover:border-cyan-500/40"
            >
              {q.label}
            </button>
          ))}

          {data?.regime && (
            <span className="rounded bg-[#192231] border border-cyan-500/30 px-2 py-0.5 text-[10px] text-cyan-300">
              {data.regime}
            </span>
          )}
          {hitRate !== null && (
            <span className="rounded bg-[#141C29] px-2 py-0.5 text-[10px] text-slate-300">
              Hit: <b className={hitRate >= 50 ? "text-emerald-400" : "text-rose-400"}>{hitRate.toFixed(0)}%</b>
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {!customOnly && (
            <label className="flex items-center gap-1 text-slate-400">
              <span>Legs</span>
              <select value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="term-input h-6 px-1.5">
                {[5, 10, 15, 20].map((v) => (
                  <option key={v} value={v}>
                    {v}+{v}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="flex items-center gap-1 text-slate-400">
            <span>L</span>
            <select value={lookback} onChange={(e) => setLookback(Number(e.target.value))} className="term-input h-6 px-1.5">
              {[20, 40, 60].map((v) => (
                <option key={v} value={v}>
                  {v}d
                </option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-1 text-slate-400">
            <span>h</span>
            <select value={horizon} onChange={(e) => setHorizon(Number(e.target.value))} className="term-input h-6 px-1.5">
              {[1, 5, 10].map((v) => (
                <option key={v} value={v}>
                  +{v}d
                </option>
              ))}
            </select>
          </label>

          <span className="text-slate-600">|</span>
          {(["candles", "both", "ribbons"] as const).map((rm) => (
            <button
              key={rm}
              onClick={() => setRenderMode(rm)}
              className={`h-6 px-2 rounded-[3px] border uppercase text-[10px] ${
                renderMode === rm
                  ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                  : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              {rm}
            </button>
          ))}

          <span className="text-slate-600">|</span>
          {(
            [
              ["iso", "ISO"],
              ["top", "TOP"],
              ["front", "FRONT"],
              ["slice", "SLICE"],
            ] as const
          ).map(([id, lbl]) => (
            <button
              key={id}
              onClick={() => {
                setPreset(id);
                setPresetTick((t) => t + 1);
              }}
              className={`h-6 px-2 rounded-[3px] border text-[10px] ${
                preset === id
                  ? "bg-cyan-500/20 border-cyan-400/70 text-cyan-300"
                  : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              {lbl}
            </button>
          ))}
          <button
            onClick={() => {
              setPreset("iso");
              setPresetTick((t) => t + 1);
            }}
            className="h-6 px-1.5 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] text-slate-400 hover:text-slate-200"
            title="Reset camera"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Row 2: Custom Desired Stocks Manager (Add & Remove ANY Stock in the 3D Box) */}
      <div className="term-panel px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={() => setCustomOnly(false)}
            className={`h-5 px-2 rounded-[3px] text-[10px] border ${
              !customOnly ? "bg-sky-500/20 border-sky-400/60 text-sky-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
            }`}
          >
            Top/Bot + Added
          </button>
          <button
            onClick={() => setCustomOnly(true)}
            disabled={pinnedIds.length === 0}
            className={`h-5 px-2 rounded-[3px] text-[10px] border disabled:opacity-40 ${
              customOnly ? "bg-amber-500/20 border-amber-400/60 text-amber-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
            }`}
            title="Show only your added custom stocks"
          >
            Custom Only ({pinnedIds.length})
          </button>

          {(data?.slices ?? []).map((sl, zi) => {
            const isPinned = pinnedIds.includes(sl.security_id);
            return (
              <span
                key={sl.security_id}
                onMouseEnter={() => setHoveredIdx(zi)}
                onMouseLeave={() => setHoveredIdx(null)}
                onClick={() => onOpenStock(sl.security_id)}
                className={`inline-flex items-center gap-1 h-5 px-1.5 rounded-[3px] text-[10px] border cursor-pointer ${
                  sl.leg === "pinned"
                    ? "bg-amber-500/15 border-amber-400/50 text-amber-200"
                    : sl.leg === "long"
                      ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                      : "bg-rose-500/10 border-rose-500/30 text-rose-300"
                }`}
                title="Hover=isolate · Click=open Stock Explorer · ×=remove"
              >
                {sl.ticker}
                <X
                  className="h-2.5 w-2.5 text-slate-400 hover:text-white"
                  onClick={(e) => {
                    e.stopPropagation();
                    if (isPinned) {
                      const next = pinnedIds.filter((id) => id !== sl.security_id);
                      onPinnedChange(next);
                      if (next.length === 0) setCustomOnly(false);
                    } else {
                      setExcludedIds((prev) => (prev.includes(sl.security_id) ? prev : [...prev, sl.security_id]));
                    }
                  }}
                />
              </span>
            );
          })}

          {excludedIds.length > 0 && (
            <button
              onClick={() => setExcludedIds([])}
              className="h-5 px-2 rounded-[3px] text-[10px] border border-amber-500/40 bg-amber-500/10 text-amber-300"
            >
              Restore {excludedIds.length} removed
            </button>
          )}
        </div>

        {/* Add Stock Input */}
        <div className="relative w-52 shrink-0">
          <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-500" />
          <input
            value={addQ}
            onFocus={() => setAddOpen(true)}
            onBlur={() => setTimeout(() => setAddOpen(false), 160)}
            onChange={(e) => setAddQ(e.target.value)}
            placeholder="+ Add stock to 3D box..."
            className="term-input h-6 w-full pl-6 pr-2 font-mono-num text-[11px]"
          />
          {addOpen && addHits.length > 0 && (
            <div className="absolute right-0 top-7 z-40 w-64 max-h-56 overflow-y-auto rounded border border-[#2A3347] bg-[#121620] shadow-xl">
              {addHits.map((it) => (
                <button
                  key={it.security_id}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    setExcludedIds((prev) => prev.filter((id) => id !== it.security_id));
                    if (!pinnedIds.includes(it.security_id)) {
                      onPinnedChange([...pinnedIds, it.security_id]);
                    }
                    setAddQ("");
                    setAddOpen(false);
                  }}
                  className="flex w-full items-center justify-between px-2 py-1 text-left font-mono-num text-[11px] hover:bg-[#1B2233]"
                >
                  <span className="text-sky-300 font-semibold">{it.ticker}</span>
                  <span className="truncate text-[10px] text-slate-400 mx-2">{it.comnam}</span>
                  <Plus className="h-3 w-3 text-emerald-400 shrink-0" />
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Main 3D Viewport + Side Slice Roster / HUD */}
      <div className="grid grid-cols-12 gap-3 h-[610px]">
        <div className="col-span-12 lg:col-span-9 term-panel relative overflow-hidden h-full">
          {loading && (
            <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#090B10]/80 font-mono-num text-xs text-cyan-300">
              Building 3D cross-sectional OHLC box...
            </div>
          )}
          {err && <div className="p-4 font-mono-num text-xs text-rose-400">{err}</div>}

          <div className="pointer-events-none absolute left-3 top-2.5 z-10 rounded bg-[#0D1017]/85 border border-[#222938] px-2.5 py-1 font-mono-num text-[10px] text-slate-400">
            Drag=Orbit · ←/→=Day Slice · Hover=Isolate · <span className="text-sky-300 font-semibold">Click Candle/Stock → Stock Explorer</span>
          </div>

          {data && (
            <Canvas camera={{ fov: 42, near: 0.1, far: 160, position: [19.5, 11.2, 20.5] }} dpr={[1, 2]}>
              <ChartBoxScene
                data={data}
                renderMode={renderMode}
                hoveredIdx={hoveredIdx}
                onHover={setHoveredIdx}
                onClickStock={onOpenStock}
                preset={preset}
                presetTick={presetTick}
              />
            </Canvas>
          )}
        </div>

        {/* Right Telemetry Inspector & Slice Roster */}
        <aside className="col-span-12 lg:col-span-3 term-panel flex flex-col overflow-hidden h-full">
          <div className="h-[182px] shrink-0 overflow-hidden border-b border-[#222938] bg-[#121722] px-3 py-2">
            <div className="font-mono-num text-[10px] uppercase tracking-wider text-slate-400">
              Slice Telemetry @ {data?.resolved_date ?? "—"}
            </div>
            {activeSlice ? (
              <div className="mt-1.5 space-y-1.5 font-mono-num text-[11px]">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-sm font-bold text-slate-100">{activeSlice.ticker}</span>
                    <span className="ml-1.5 text-[10px] text-slate-500">#{activeSlice.security_id}</span>
                  </div>
                  <button
                    onClick={() => onOpenStock(activeSlice.security_id)}
                    className="inline-flex items-center gap-0.5 rounded bg-sky-500/20 border border-sky-400/50 px-1.5 py-0.5 text-[10px] text-sky-300 hover:bg-sky-500/30"
                  >
                    Inspect <ArrowUpRight className="h-3 w-3" />
                  </button>
                </div>
                <div className="truncate text-[10px] text-slate-400">{activeSlice.comnam}</div>
                <div className="grid grid-cols-2 gap-1.5 pt-1 text-[10px]">
                  <div className="rounded bg-[#0C1018] p-1.5 border border-[#1E2534]">
                    <div className="text-slate-500">Pred Rank / Score</div>
                    <div className="text-violet-300 font-semibold">
                      #{activeSlice.pred_rank ?? "—"} · {fmt(activeSlice.score, 3)}
                    </div>
                  </div>
                  <div className="rounded bg-[#0C1018] p-1.5 border border-[#1E2534]">
                    <div className="text-slate-500">Real Rank / 1d Ret</div>
                    <div className={(activeSlice.ret1d_pct ?? 0) >= 0 ? "text-emerald-400 font-semibold" : "text-rose-400 font-semibold"}>
                      #{activeSlice.real_rank ?? "—"} · {fmt(activeSlice.ret1d_pct, 2, "%")}
                    </div>
                  </div>
                  <div className="rounded bg-[#0C1018] p-1.5 border border-[#1E2534]">
                    <div className="text-slate-500">+{horizon}d Cumulative</div>
                    <div className={(activeSlice.ret_horizon_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}>
                      {fmt(activeSlice.ret_horizon_pct, 2, "%")}
                    </div>
                  </div>
                  <div className="rounded bg-[#0C1018] p-1.5 border border-[#1E2534]">
                    <div className="text-slate-500">Weight / Hit</div>
                    <div>
                      {fmt(activeSlice.weight_pct, 2, "%")}{" "}
                      {activeSlice.hit === true && <span className="text-emerald-400">HIT</span>}
                      {activeSlice.hit === false && <span className="text-rose-400">MISS</span>}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="mt-1.5 font-mono-num text-[11px] text-slate-500">
                Hover any 3D candle or row below to isolate. Click to open full chart in Stock Explorer.
              </div>
            )}
          </div>

          <div className="flex-1 overflow-y-auto divide-y divide-[#1A202E]">
            {(data?.slices ?? []).map((sl, zi) => {
              const active = hoveredIdx === zi;
              return (
                <div
                  key={sl.security_id}
                  onMouseEnter={() => setHoveredIdx(zi)}
                  onMouseLeave={() => setHoveredIdx(null)}
                  onClick={() => onOpenStock(sl.security_id)}
                  className={`flex items-center justify-between px-2.5 py-1.5 font-mono-num text-[11px] cursor-pointer ${
                    active ? "bg-sky-500/15 border-l-2 border-l-sky-400" : "hover:bg-[#151B27]"
                  }`}
                  title="Click to inspect full chart in Stock Explorer"
                >
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span
                      className={`inline-block h-1.5 w-1.5 rounded-full shrink-0 ${
                        sl.leg === "long" ? "bg-emerald-400" : sl.leg === "pinned" ? "bg-amber-400" : "bg-rose-400"
                      }`}
                    />
                    <span className="font-semibold text-slate-200">{sl.ticker}</span>
                    <span className="text-[10px] text-slate-500">#{sl.pred_rank ?? "?"}</span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="text-[10px] text-violet-300">{fmt(sl.score, 2)}</span>
                    <span className={(sl.ret1d_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}>
                      {fmt(sl.ret1d_pct, 1, "%")}
                    </span>
                    <ArrowUpRight className="h-3 w-3 text-slate-500" />
                  </div>
                </div>
              );
            })}
          </div>
        </aside>
      </div>
    </div>
  );
}
