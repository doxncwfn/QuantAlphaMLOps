import { useState } from "react";
import { Cpu, GitBranch, Network } from "lucide-react";
import { PeerInfluenceTab } from "./PeerInfluenceTab";
import { RankingPathTab } from "./RankingPathTab";
import { SignalGateLabTab } from "./SignalGateLabTab";

interface SignalsTabProps {
  source: string;
  role: string;
  sleeve: string;
  securityId: number;
  onSelectStockId: (sid: number) => void;
  onOpenStock: (sid: number) => void;
  onSwitchSource: (srcId: string) => void;
  pinnedIds: number[];
  onPinnedChange: (ids: number[]) => void;
  onInspectDate3D: (date: string) => void;
}

export function SignalsTab({
  source,
  role,
  sleeve,
  securityId,
  onSelectStockId,
  onOpenStock,
  onSwitchSource,
  pinnedIds,
  onPinnedChange,
  onInspectDate3D,
}: SignalsTabProps) {
  const [mode, setMode] = useState<"signal_gate" | "rankings" | "peer_influence">("signal_gate");

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between font-mono-num text-[11px]">
        <div className="inline-flex rounded-[4px] border border-[#222938] bg-[#0B0E14] p-0.5 gap-0.5">
          <button
            onClick={() => setMode("signal_gate")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              mode === "signal_gate"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Cpu className="h-3.5 w-3.5" /> Signal & Gate Alpha
          </button>
          <button
            onClick={() => setMode("rankings")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              mode === "rankings"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <GitBranch className="h-3.5 w-3.5" /> Ranking Path
          </button>
          <button
            onClick={() => setMode("peer_influence")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              mode === "peer_influence"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Network className="h-3.5 w-3.5" /> Peer Influence
          </button>
        </div>
      </div>

      {mode === "signal_gate" ? (
        <SignalGateLabTab source={source} role={role} />
      ) : mode === "rankings" ? (
        <RankingPathTab
          source={source}
          role={role}
          sleeve={sleeve}
          pinnedIds={pinnedIds}
          onPinnedChange={onPinnedChange}
          onInspectDate3D={onInspectDate3D}
        />
      ) : (
        <PeerInfluenceTab
          source={source}
          role={role}
          securityId={securityId}
          onSelectStockId={onSelectStockId}
          onOpenStock={onOpenStock}
          onSwitchSource={onSwitchSource}
        />
      )}
    </div>
  );
}
