import { forwardRef, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { fmt } from "../lib/api";
import type { PeerInfluenceItem, PeerInfluenceSector } from "../lib/types";

interface PeerConstellation3DProps {
  target: { security_id: number; ticker: string; comnam: string; sector: string };
  peers: PeerInfluenceItem[];
  activeCount?: number;
  /** Optional per-date dynamic peers when scrubbing/playing over time (null = Avg mode) */
  framePeers?: PeerInfluenceItem[] | null;
  frameLabel?: string | null;
  sectors: PeerInfluenceSector[];
  height?: number;
  onSelectPeer: (peerId: number) => void;
}

type LineHandle = THREE.Object3D & {
  material?: THREE.Material & { opacity: number; transparent: boolean };
};

const CANONICAL_SECTORS = [
  "Tech_BusinessEquip",
  "Financials",
  "Manufacturing_Ind",
  "Healthcare_Med",
  "Wholesale_Retail",
  "Energy",
  "Consumer_NonDurables",
  "Consumer_Durables",
  "Utilities",
  "Telecom",
  "Chemicals",
  "Other_Services",
] as const;

const SECTOR_COSMIC_PALETTE: Record<string, string> = {
  Tech_BusinessEquip: "#38BDF8",
  Tech: "#38BDF8",
  Financials: "#818CF8",
  Manufacturing_Ind: "#F59E0B",
  Manufacturing: "#F59E0B",
  Energy: "#FB923C",
  Healthcare_Med: "#10B981",
  Healthcare: "#10B981",
  Consumer_NonDurables: "#E879F9",
  Consumer_Durables: "#F472B6",
  Wholesale_Retail: "#EC4899",
  Utilities: "#A78BFA",
  Telecom: "#22D3EE",
  Chemicals: "#34D399",
  Other_Services: "#FB7185",
  Other: "#FB7185",
};

function sectorColor(sec: string): string {
  return SECTOR_COSMIC_PALETTE[sec] ?? SECTOR_COSMIC_PALETTE[sec.split("_")[0]] ?? "#94A3B8";
}

function seededRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function hashStr(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/** Deterministic stationary 3D centroid for any sector on a 12-slot Fibonacci sphere */
function getSectorBasis(sec: string, targetSector: string) {
  const idx = CANONICAL_SECTORS.indexOf(sec as (typeof CANONICAL_SECTORS)[number]);
  const slot = idx >= 0 ? idx : hashStr(sec) % CANONICAL_SECTORS.length;
  const nSlots = CANONICAL_SECTORS.length;
  const golden = Math.PI * (3 - Math.sqrt(5));
  const y = 1 - ((slot + 0.5) / nSlots) * 1.75;
  const rRing = Math.sqrt(Math.max(0.05, 1 - y * y));
  const theta = golden * slot + 0.6;
  const dist = sec === targetSector ? 5.8 : 7.5;
  const cx = Math.cos(theta) * rRing * dist;
  const cy = y * dist * 0.72;
  const cz = Math.sin(theta) * rRing * dist;

  const dir = new THREE.Vector3(cx, cy, cz).normalize();
  const upRef = Math.abs(dir.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
  const uVec = new THREE.Vector3().crossVectors(upRef, dir).normalize();
  const vVec = new THREE.Vector3().crossVectors(dir, uVec).normalize();
  return { center: [cx, cy, cz] as [number, number, number], dir, uVec, vVec, slot };
}

/** Deterministic stationary 3D star position & Bezier arc for any peer_id inside its sector nebula */
function computePeerGeometry(peer: PeerInfluenceItem, targetSector: string) {
  const { center, dir, uVec, vVec } = getSectorBasis(peer.sector, targetSector);
  const rand = seededRand(peer.peer_id * 2654435761);
  const ang = rand() * Math.PI * 2;
  const spread = 0.75 + rand() * 1.25;
  const zOff = (rand() - 0.5) * 0.9;
  const px = center[0] + uVec.x * Math.cos(ang) * spread + vVec.x * Math.sin(ang) * spread + dir.x * zOff;
  const py = center[1] + uVec.y * Math.cos(ang) * spread + vVec.y * Math.sin(ang) * spread + dir.y * zOff;
  const pz = center[2] + uVec.z * Math.cos(ang) * spread + vVec.z * Math.sin(ang) * spread + dir.z * zOff;
  const pos: [number, number, number] = [px, py, pz];

  const bendSign = peer.peer_id % 2 === 0 ? 1 : -1;
  const mid = new THREE.Vector3(px * 0.5, py * 0.5, pz * 0.5)
    .addScaledVector(uVec, bendSign * 0.65)
    .addScaledVector(vVec, 0.35);
  const curve = new THREE.QuadraticBezierCurve3(
    new THREE.Vector3(px, py, pz),
    mid,
    new THREE.Vector3(0, 0, 0),
  );
  const arc = curve.getPoints(16).map((pt): [number, number, number] => [pt.x, pt.y, pt.z]);
  return { pos, arc, color: sectorColor(peer.sector) };
}

function makeGlowTexture(hex: string, coreAlpha = 0.9, midAlpha = 0.28): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d")!;
  const col = new THREE.Color(hex);
  const r = Math.round(col.r * 255);
  const g = Math.round(col.g * 255);
  const b = Math.round(col.b * 255);
  const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, `rgba(255,255,255,${coreAlpha})`);
  grad.addColorStop(0.22, `rgba(${r},${g},${b},${coreAlpha * 0.85})`);
  grad.addColorStop(0.55, `rgba(${r},${g},${b},${midAlpha})`);
  grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function makeLabelTexture(text: string, color: string, bold = false): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 64;
  const ctx = c.getContext("2d")!;
  ctx.clearRect(0, 0, 256, 64);
  ctx.font = `${bold ? "700" : "600"} 26px "JetBrains Mono", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.shadowColor = "rgba(0,0,0,0.95)";
  ctx.shadowBlur = 8;
  ctx.fillStyle = color;
  ctx.fillText(text, 128, 32);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

const SpriteText = forwardRef<
  THREE.SpriteMaterial,
  {
    text: string;
    position: [number, number, number];
    color: string;
    scale?: [number, number, number];
    bold?: boolean;
    opacity?: number;
  }
>(function SpriteText({ text, position, color, scale = [2.2, 0.55, 1], bold = false, opacity = 0.95 }, matRef) {
  const tex = useMemo(() => makeLabelTexture(text, color, bold), [text, color, bold]);
  useEffect(() => () => tex.dispose(), [tex]);
  return (
    <sprite position={position} scale={scale}>
      <spriteMaterial ref={matRef} map={tex} transparent opacity={opacity} depthTest={false} depthWrite={false} />
    </sprite>
  );
});

const GlowSprite = forwardRef<
  THREE.SpriteMaterial,
  {
    color: string;
    position: [number, number, number];
    size: number;
    coreAlpha?: number;
    midAlpha?: number;
    opacity?: number;
  }
>(function GlowSprite({ color, position, size, coreAlpha = 0.85, midAlpha = 0.25, opacity = 1 }, matRef) {
  const tex = useMemo(() => makeGlowTexture(color, coreAlpha, midAlpha), [color, coreAlpha, midAlpha]);
  useEffect(() => () => tex.dispose(), [tex]);
  return (
    <sprite position={position} scale={[size, size, 1]}>
      <spriteMaterial
        ref={matRef}
        map={tex}
        transparent
        opacity={opacity}
        blending={THREE.AdditiveBlending}
        depthWrite={false}
      />
    </sprite>
  );
});

interface NebulaSpec {
  sector: string;
  shortName: string;
  color: string;
  center: [number, number, number];
  dust: Float32Array;
}

function AnimatedNebula({
  neb,
  activeSharePct,
  activePeerCount,
}: {
  neb: NebulaSpec;
  activeSharePct: number;
  activePeerCount: number;
}) {
  const groupRef = useRef<THREE.Group | null>(null);
  const outerMatRef = useRef<THREE.SpriteMaterial | null>(null);
  const innerMatRef = useRef<THREE.SpriteMaterial | null>(null);
  const dustMatRef = useRef<THREE.PointsMaterial | null>(null);
  const labelMatRef = useRef<THREE.SpriteMaterial | null>(null);
  const alphaRef = useRef<number>(activePeerCount > 0 ? 1 : 0);

  useFrame((_, delta) => {
    const targetA = activePeerCount > 0 ? 0.65 + 0.35 * Math.min(1, activePeerCount / 4) : 0;
    const k = 1 - Math.exp(-7.5 * Math.min(delta, 0.05));
    let a = alphaRef.current + (targetA - alphaRef.current) * k;
    if (Math.abs(targetA - a) < 0.002) a = targetA;
    alphaRef.current = a;

    const vis = a > 0.004;
    if (groupRef.current) groupRef.current.visible = vis;
    if (!vis) return;

    if (outerMatRef.current) outerMatRef.current.opacity = 0.75 * a;
    if (innerMatRef.current) innerMatRef.current.opacity = 0.65 * a;
    if (dustMatRef.current) dustMatRef.current.opacity = 0.55 * a;
    if (labelMatRef.current) labelMatRef.current.opacity = 0.74 * Math.min(1, a * 1.15);
  });

  return (
    <group ref={groupRef}>
      <GlowSprite
        ref={outerMatRef}
        color={neb.color}
        position={neb.center}
        size={7.8}
        coreAlpha={0.22}
        midAlpha={0.12}
        opacity={0.75}
      />
      <GlowSprite
        ref={innerMatRef}
        color={neb.color}
        position={[neb.center[0] + 0.7, neb.center[1] - 0.4, neb.center[2] + 0.5]}
        size={5.4}
        coreAlpha={0.18}
        midAlpha={0.09}
        opacity={0.65}
      />
      <points>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[neb.dust, 3]} />
        </bufferGeometry>
        <pointsMaterial
          ref={dustMatRef}
          color={neb.color}
          size={0.11}
          transparent
          opacity={0.55}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </points>
      <SpriteText
        ref={labelMatRef}
        text={activeSharePct > 0 ? `${neb.shortName} ${activeSharePct.toFixed(0)}%` : neb.shortName}
        position={[neb.center[0], neb.center[1] + 2.35, neb.center[2]]}
        color={neb.color}
        scale={[3.1, 0.72, 1]}
        opacity={0.72}
      />
    </group>
  );
}

function AnimatedPeerStar({
  peer,
  targetSector,
  isActive,
  ratio,
  hoveredId,
  onHover,
  onSelectPeer,
}: {
  peer: PeerInfluenceItem;
  targetSector: string;
  isActive: boolean;
  ratio: number;
  hoveredId: number | null;
  onHover: (p: PeerInfluenceItem | null) => void;
  onSelectPeer: (peerId: number) => void;
}) {
  const { pos, arc, color } = useMemo(
    () => computePeerGeometry(peer, targetSector),
    [peer.peer_id, peer.sector, targetSector],
  );

  const groupRef = useRef<THREE.Group | null>(null);
  const meshRef = useRef<THREE.Mesh | null>(null);
  const meshMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const glowMatRef = useRef<THREE.SpriteMaterial | null>(null);
  const labelMatRef = useRef<THREE.SpriteMaterial | null>(null);
  const arcRef = useRef<LineHandle | null>(null);

  const alphaRef = useRef<number>(isActive ? 1 : 0);
  const ratioRef = useRef<number>(ratio);

  const isHov = hoveredId === peer.peer_id;
  const dim = hoveredId !== null && !isHov;
  const posSign = (peer.signed_infl ?? 0) >= 0;
  const arcColor = posSign ? "#10B981" : "#EF4444";

  useFrame((_, delta) => {
    const targetA = isActive ? 1 : 0;
    const k = 1 - Math.exp(-8.5 * Math.min(delta, 0.05));
    let a = alphaRef.current + (targetA - alphaRef.current) * k;
    if (Math.abs(targetA - a) < 0.002) a = targetA;
    alphaRef.current = a;

    const r = ratioRef.current + (ratio - ratioRef.current) * k;
    ratioRef.current = r;

    const vis = a > 0.004;
    if (groupRef.current) groupRef.current.visible = vis;
    if (!vis) return;

    const baseArc = isHov ? 0.95 : dim ? 0.08 : 0.28 + r * 0.5;
    const baseHalo = dim ? 0.25 : 0.95;
    const baseLbl = dim ? 0.25 : 0.95;

    if (arcRef.current) {
      arcRef.current.visible = vis;
      if (arcRef.current.material) arcRef.current.material.opacity = baseArc * a;
    }
    if (glowMatRef.current) glowMatRef.current.opacity = baseHalo * a;
    if (labelMatRef.current) labelMatRef.current.opacity = baseLbl * a;
    if (meshMatRef.current) meshMatRef.current.opacity = (dim ? 0.35 : 1) * a;
    if (meshRef.current) {
      const s = (0.55 + 0.45 * a) * (0.8 + 0.55 * r) * (isHov ? 1.35 : 1);
      meshRef.current.scale.setScalar(s);
    }
  });

  return (
    <group ref={groupRef}>
      <Line
        ref={(el) => {
          arcRef.current = el as unknown as LineHandle | null;
        }}
        points={arc}
        color={arcColor}
        lineWidth={isHov ? 2.6 : 0.9 + ratio * 1.4}
        transparent
        opacity={0.5}
      />
      <GlowSprite
        ref={glowMatRef}
        color={isHov ? "#FFFFFF" : color}
        position={pos}
        size={isHov ? 2.1 : 1.0 + ratio * 0.95}
        coreAlpha={0.9}
        midAlpha={0.3}
        opacity={0.95}
      />
      <mesh
        ref={meshRef}
        position={pos}
        onPointerOver={(e) => {
          if (!isActive) return;
          e.stopPropagation();
          document.body.style.cursor = "pointer";
          onHover(peer);
        }}
        onPointerOut={(e) => {
          e.stopPropagation();
          document.body.style.cursor = "default";
          onHover(null);
        }}
        onClick={(e) => {
          if (!isActive) return;
          e.stopPropagation();
          onSelectPeer(peer.peer_id);
        }}
      >
        <sphereGeometry args={[0.2, 16, 16]} />
        <meshBasicMaterial ref={meshMatRef} color={isHov ? "#FFFFFF" : "#F8FAFC"} transparent opacity={1} />
      </mesh>
      <SpriteText
        ref={labelMatRef}
        text={peer.ticker}
        position={[pos[0], pos[1] + 0.62, pos[2]]}
        color={isHov ? "#FFFFFF" : "#E2E8F0"}
        scale={[2.1, 0.52, 1]}
        bold={isHov}
        opacity={0.95}
      />
    </group>
  );
}

function ConstellationScene({
  target,
  peers,
  activeCount,
  framePeers,
  sectors,
  hoveredId,
  onHover,
  onSelectPeer,
  autoRotate,
}: {
  target: PeerConstellation3DProps["target"];
  peers: PeerInfluenceItem[];
  activeCount: number;
  framePeers: PeerInfluenceItem[] | null;
  sectors: PeerInfluenceSector[];
  hoveredId: number | null;
  onHover: (p: PeerInfluenceItem | null) => void;
  onSelectPeer: (peerId: number) => void;
  autoRotate: boolean;
}) {
  // Active peers for the current view (Avg top-K or per-date dynamic top-K)
  const activeList = useMemo(
    () => (framePeers ? framePeers.slice(0, activeCount) : peers.slice(0, activeCount)),
    [framePeers, peers, activeCount],
  );
  const activeMap = useMemo(() => new Map(activeList.map((p) => [p.peer_id, p])), [activeList]);

  // Persistent pool of seen peers so exiting peers fade out smoothly in place instead of snapping off
  const poolRef = useRef<Map<number, PeerInfluenceItem>>(new Map());
  const prevTargetRef = useRef<number>(target.security_id);
  if (prevTargetRef.current !== target.security_id) {
    poolRef.current = new Map();
    prevTargetRef.current = target.security_id;
  }
  peers.forEach((p) => {
    if (!poolRef.current.has(p.peer_id)) poolRef.current.set(p.peer_id, p);
  });
  activeList.forEach((p) => {
    poolRef.current.set(p.peer_id, p);
  });
  // Keep pool bounded (<= 75 stars) by dropping oldest inactive entries
  if (poolRef.current.size > 75) {
    for (const pid of Array.from(poolRef.current.keys())) {
      if (poolRef.current.size <= 75) break;
      if (!activeMap.has(pid)) poolRef.current.delete(pid);
    }
  }
  const poolPeers = Array.from(poolRef.current.values());

  const maxAttn = useMemo(
    () => Math.max(...activeList.map((p) => p.attn_pct ?? 0), 0.01),
    [activeList],
  );

  // Stationary sector nebulae for all sectors present in poolPeers
  const { nebulae, secStats } = useMemo(() => {
    const shareMap = new Map(sectors.map((s) => [s.sector, s.share_pct ?? 0]));
    const activeBySec = new Map<string, { count: number; attn: number }>();
    let totalActiveAttn = 0;
    activeList.forEach((p) => {
      const a = p.attn_pct ?? 0;
      totalActiveAttn += a;
      const cur = activeBySec.get(p.sector) ?? { count: 0, attn: 0 };
      cur.count += 1;
      cur.attn += a;
      activeBySec.set(p.sector, cur);
    });

    const secSet = new Set<string>();
    poolPeers.forEach((p) => secSet.add(p.sector));

    const nebList: NebulaSpec[] = Array.from(secSet).map((sec) => {
      const { center, slot } = getSectorBasis(sec, target.sector);
      const rand = seededRand(slot * 7919 + 17);
      const dust = new Float32Array(44 * 3);
      for (let di = 0; di < 44; di++) {
        const a1 = rand() * Math.PI * 2;
        const a2 = Math.acos(2 * rand() - 1);
        const rr = 0.6 + Math.pow(rand(), 0.7) * 2.35;
        dust[di * 3] = center[0] + Math.sin(a2) * Math.cos(a1) * rr;
        dust[di * 3 + 1] = center[1] + Math.cos(a2) * rr * 0.85;
        dust[di * 3 + 2] = center[2] + Math.sin(a2) * Math.sin(a1) * rr;
      }
      return {
        sector: sec,
        shortName: sec.split("_")[0].toUpperCase(),
        color: sectorColor(sec),
        center,
        dust,
      };
    });

    const stats = new Map<string, { count: number; sharePct: number }>();
    nebList.forEach((n) => {
      const st = activeBySec.get(n.sector);
      const count = st?.count ?? 0;
      const sharePct = framePeers
        ? totalActiveAttn > 1e-9
          ? ((st?.attn ?? 0) / totalActiveAttn) * 100
          : 0
        : (shareMap.get(n.sector) ?? 0);
      stats.set(n.sector, { count, sharePct });
    });

    return { nebulae: nebList, secStats: stats };
  }, [poolPeers, activeList, sectors, target.sector, framePeers]);

  const bgStars = useMemo(() => {
    const bgRand = seededRand(1337);
    const bg = new Float32Array(260 * 3);
    for (let i = 0; i < 260; i++) {
      const a1 = bgRand() * Math.PI * 2;
      const a2 = Math.acos(2 * bgRand() - 1);
      const r = 24 + bgRand() * 24;
      bg[i * 3] = Math.sin(a2) * Math.cos(a1) * r;
      bg[i * 3 + 1] = Math.cos(a2) * r;
      bg[i * 3 + 2] = Math.sin(a2) * Math.sin(a1) * r;
    }
    return bg;
  }, []);

  return (
    <>
      <color attach="background" args={["#060912"]} />
      <ambientLight intensity={0.7} />

      <points>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[bgStars, 3]} />
        </bufferGeometry>
        <pointsMaterial color="#94A3B8" size={0.09} transparent opacity={0.45} sizeAttenuation depthWrite={false} />
      </points>

      {nebulae.map((neb) => {
        const st = secStats.get(neb.sector) ?? { count: 0, sharePct: 0 };
        return (
          <AnimatedNebula
            key={neb.sector}
            neb={neb}
            activePeerCount={st.count}
            activeSharePct={st.sharePct}
          />
        );
      })}

      {/* Central Target Star (0, 0, 0) */}
      <group position={[0, 0, 0]}>
        <GlowSprite color="#38BDF8" position={[0, 0, 0]} size={3.6} coreAlpha={0.95} midAlpha={0.38} />
        <mesh>
          <sphereGeometry args={[0.38, 24, 24]} />
          <meshBasicMaterial color="#E0F2FE" />
        </mesh>
        <SpriteText text={target.ticker} position={[0, 0.95, 0]} color="#7DD3FC" scale={[2.8, 0.7, 1]} bold />
      </group>

      {poolPeers.map((p) => {
        const live = activeMap.get(p.peer_id);
        const isActive = Boolean(live);
        const item = live ?? p;
        const ratio = isActive ? Math.min(1, (item.attn_pct ?? 0) / maxAttn) : 0;
        return (
          <AnimatedPeerStar
            key={p.peer_id}
            peer={item}
            targetSector={target.sector}
            isActive={isActive}
            ratio={ratio}
            hoveredId={hoveredId}
            onHover={onHover}
            onSelectPeer={onSelectPeer}
          />
        );
      })}

      <OrbitControls
        enableDamping
        dampingFactor={0.07}
        autoRotate={autoRotate}
        autoRotateSpeed={0.45}
        minDistance={5}
        maxDistance={28}
      />
    </>
  );
}

export function PeerConstellation3D({
  target,
  peers,
  activeCount,
  framePeers = null,
  frameLabel = null,
  sectors,
  height = 440,
  onSelectPeer,
}: PeerConstellation3DProps) {
  const [hovered, setHovered] = useState<PeerInfluenceItem | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const effectiveCount = activeCount ?? peers.length;

  useEffect(() => {
    if (!hovered) return;
    const list = framePeers ? framePeers.slice(0, effectiveCount) : peers.slice(0, effectiveCount);
    if (!list.some((p) => p.peer_id === hovered.peer_id)) setHovered(null);
  }, [effectiveCount, framePeers, hovered, peers]);

  return (
    <div className="relative w-full overflow-hidden rounded-[3px] border border-[#1B2233] bg-[#060912]" style={{ height }}>
      <Canvas camera={{ position: [0, 4.5, 16.5], fov: 44 }} dpr={[1, 2]}>
        <ConstellationScene
          target={target}
          peers={peers}
          activeCount={effectiveCount}
          framePeers={framePeers}
          sectors={sectors}
          hoveredId={hovered?.peer_id ?? null}
          onHover={setHovered}
          onSelectPeer={onSelectPeer}
          autoRotate={autoRotate}
        />
      </Canvas>

      {/* Active Frame Date Badge */}
      {frameLabel && (
        <div className="pointer-events-none absolute left-2 top-2 rounded border border-sky-500/40 bg-[#090D16]/90 px-2 py-0.5 font-mono-num text-[10px] font-semibold text-sky-300">
          {frameLabel}
        </div>
      )}

      {/* Compact Spin Toggle */}
      <button
        onClick={() => setAutoRotate((v) => !v)}
        className={`absolute right-2 top-2 rounded border px-1.5 py-0.5 font-mono-num text-[9px] transition-colors ${
          autoRotate
            ? "border-sky-500/40 bg-sky-500/15 text-sky-300"
            : "border-[#242C3D] bg-[#0C0F16]/90 text-slate-400 hover:text-slate-200"
        }`}
      >
        {autoRotate ? "Orbit On" : "Orbit Off"}
      </button>

      {/* Legend Pill */}
      <div className="pointer-events-none absolute bottom-2 left-2 flex items-center gap-2.5 rounded border border-[#1F2738] bg-[#090D16]/85 px-2 py-0.5 font-mono-num text-[9px] text-slate-400">
        <span><span className="text-emerald-400">━</span> +Infl</span>
        <span><span className="text-rose-400">━</span> −Infl</span>
        <span>Nebulae = Sectors</span>
      </div>

      {/* Hover Telemetry HUD */}
      {hovered && (
        <div className="pointer-events-none absolute left-2 top-8 max-w-[230px] rounded border border-[#2C374F] bg-[#0D121D]/95 px-2.5 py-1.5 font-mono-num text-[10px] text-slate-200 shadow-lg">
          <div className="flex items-center justify-between gap-2">
            <span className="font-bold text-sky-300">{hovered.ticker}</span>
            <span className="text-[9px] text-slate-400">{hovered.sector.split("_")[0]}</span>
          </div>
          <div className="truncate text-[9px] text-slate-400">{hovered.comnam}</div>
          <div className="mt-1 flex flex-wrap gap-x-2.5 gap-y-0.5 text-[10px]">
            <span>Attn <b className="text-sky-300">{fmt(hovered.attn_pct, 2, "%")}</b></span>
            <span>
              Δ{" "}
              <b className={(hovered.signed_infl ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}>
                {(hovered.signed_infl ?? 0) >= 0 ? "+" : ""}
                {fmt(hovered.signed_infl, 4)}
              </b>
            </span>
            <span>Corr <b>{fmt(hovered.ret_corr, 2)}</b></span>
          </div>
        </div>
      )}
    </div>
  );
}
