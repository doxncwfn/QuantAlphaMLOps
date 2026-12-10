import { useState } from "react";
import { Layers, Network } from "lucide-react";
import { RiskAttributionTab } from "./RiskAttributionTab";
import { SleevesTranchesTab } from "./SleevesTranchesTab";

interface RiskTabProps {
  source: string;
  role: string;
  activeSleeve: string;
  onJumpToSleeve: (sleeve: string) => void;
}

export function RiskTab({ source, role, activeSleeve, onJumpToSleeve }: RiskTabProps) {
  const [mode, setMode] = useState<"attribution" | "sleeves">("attribution");

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between font-mono-num text-[11px]">
        <div className="inline-flex rounded-[4px] border border-[#222938] bg-[#0B0E14] p-0.5 gap-0.5">
          <button
            onClick={() => setMode("attribution")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              mode === "attribution"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Layers className="h-3.5 w-3.5" /> Risk & Factors
          </button>
          <button
            onClick={() => setMode("sleeves")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              mode === "sleeves"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Network className="h-3.5 w-3.5" /> Sleeves & Tranches
          </button>
        </div>
      </div>

      {mode === "attribution" ? (
        <RiskAttributionTab source={source} activeSleeve={activeSleeve} onJumpToSleeve={onJumpToSleeve} />
      ) : (
        <SleevesTranchesTab source={source} role={role} />
      )}
    </div>
  );
}
