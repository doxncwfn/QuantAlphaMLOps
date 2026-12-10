import { Box, CandlestickChart } from "lucide-react";
import type { StockSearchItem } from "../lib/types";
import { DayBox3DTab } from "./DayBox3DTab";
import { StockExplorerTab } from "./StockExplorerTab";

export type MarketSubMode = "stock" | "box3d";

interface MarketTabProps {
  mode: MarketSubMode;
  onModeChange: (m: MarketSubMode) => void;
  source: string;
  role: string;
  sleeve: string;
  securityId: number;
  onSelectStock: (stock: StockSearchItem) => void;
  onOpenStock: (sid: number) => void;
  boxDate: string;
  onDateChange: (d: string) => void;
  pinnedIds: number[];
  onPinnedChange: (ids: number[]) => void;
  onInspectDate3D: (date: string, pinId?: number) => void;
}

export function MarketTab({
  mode,
  onModeChange,
  source,
  role,
  sleeve,
  securityId,
  onSelectStock,
  onOpenStock,
  boxDate,
  onDateChange,
  pinnedIds,
  onPinnedChange,
  onInspectDate3D,
}: MarketTabProps) {
  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between font-mono-num text-[11px]">
        <div className="inline-flex rounded-[4px] border border-[#222938] bg-[#0B0E14] p-0.5 gap-0.5">
          <button
            onClick={() => onModeChange("stock")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              mode === "stock"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <CandlestickChart className="h-3.5 w-3.5" /> Stock Explorer
          </button>
          <button
            onClick={() => onModeChange("box3d")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              mode === "box3d"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Box className="h-3.5 w-3.5" /> 3D Day Box
          </button>
        </div>
      </div>

      {mode === "stock" ? (
        <StockExplorerTab
          source={source}
          role={role}
          sleeve={sleeve}
          securityId={securityId}
          onSelectStock={onSelectStock}
          onInspectDate3D={(d, sid) => onInspectDate3D(d, sid)}
        />
      ) : (
        <DayBox3DTab
          source={source}
          role={role}
          sleeve={sleeve}
          targetDate={boxDate}
          onDateChange={onDateChange}
          pinnedIds={pinnedIds}
          onPinnedChange={onPinnedChange}
          onOpenStock={onOpenStock}
        />
      )}
    </div>
  );
}
