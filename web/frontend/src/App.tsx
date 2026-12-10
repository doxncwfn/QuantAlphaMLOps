import { useEffect, useState } from "react";
import { TerminalShell } from "./components/TerminalShell";
import { api } from "./lib/api";
import type { SourceInfo, StockSearchItem, TabId } from "./lib/types";
import { MarketTab, type MarketSubMode } from "./tabs/MarketTab";
import { RiskTab } from "./tabs/RiskTab";
import { SignalsTab } from "./tabs/SignalsTab";
import { StrategyLabTab } from "./tabs/StrategyLabTab";

export function App() {
  const [sources, setSources] = useState<SourceInfo[]>([]);
  const [activeSource, setActiveSource] = useState<string>("");
  const [activeRole, setActiveRole] = useState<string>("");
  const [activeSleeve, setActiveSleeve] = useState<string>("");
  const [activeTab, setActiveTab] = useState<TabId>("lab");
  const [marketMode, setMarketMode] = useState<MarketSubMode>("stock");

  // Cross-tab shared research state
  const [selectedSecurityId, setSelectedSecurityId] = useState<number>(14593); // AAPL PERMNO
  const [boxDate, setBoxDate] = useState<string>("2020-03-16");
  const [pinnedIds, setPinnedIds] = useState<number[]>([]);
  const [bootErr, setBootErr] = useState<string | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    api
      .sources(ac.signal)
      .then((res) => {
        setSources(res.sources);
        const def =
          res.sources.find((s) => s.sleeves.some((sl) => sl.has_weights)) ?? res.sources[0];
        if (def) {
          setActiveSource(def.id);
          setActiveRole(def.roles[0] ?? "");
          const preferred = def.sleeves.find((sl) => sl.has_weights) ?? def.sleeves[0];
          setActiveSleeve(preferred ? preferred.name : "");
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError") setBootErr(String(e));
      });
    return () => ac.abort();
  }, []);

  const handleSourceChange = (id: string) => {
    setActiveSource(id);
    const s = sources.find((x) => x.id === id);
    if (!s) return;
    if (!s.roles.includes(activeRole)) setActiveRole(s.roles[0] ?? "raw_t1");
    if (!s.sleeves.some((sl) => sl.name === activeSleeve)) {
      const first = s.sleeves.find((sl) => sl.has_weights) ?? s.sleeves[0];
      setActiveSleeve(first ? first.name : "");
    }
  };

  const handleJumpStock = (stock: StockSearchItem) => {
    setSelectedSecurityId(stock.security_id);
    setMarketMode("stock");
    setActiveTab("market");
  };

  const handleInspectDate3D = (date: string, extraPinId?: number) => {
    setBoxDate(date);
    if (extraPinId && !pinnedIds.includes(extraPinId)) {
      setPinnedIds((prev) => [...prev, extraPinId]);
    }
    setMarketMode("box3d");
    setActiveTab("market");
  };

  if (bootErr) {
    return (
      <div className="flex h-screen items-center justify-center bg-[#090B10] p-6 font-mono-num text-xs text-rose-400">
        Backend unreachable ({bootErr}). Start FastAPI on :8000 via ./web/dev.sh.
      </div>
    );
  }

  return (
    <TerminalShell
      sources={sources}
      activeSource={activeSource}
      onSourceChange={handleSourceChange}
      activeRole={activeRole}
      onRoleChange={setActiveRole}
      activeSleeve={activeSleeve}
      onSleeveChange={setActiveSleeve}
      activeTab={activeTab}
      onTabChange={setActiveTab}
      onJumpStock={handleJumpStock}
    >
      {activeSource && activeTab === "market" && (
        <MarketTab
          mode={marketMode}
          onModeChange={setMarketMode}
          source={activeSource}
          role={activeRole}
          sleeve={activeSleeve}
          securityId={selectedSecurityId}
          onSelectStock={(st) => setSelectedSecurityId(st.security_id)}
          onOpenStock={(sid) => {
            setSelectedSecurityId(sid);
            setMarketMode("stock");
          }}
          boxDate={boxDate}
          onDateChange={setBoxDate}
          pinnedIds={pinnedIds}
          onPinnedChange={setPinnedIds}
          onInspectDate3D={(d, sid) => handleInspectDate3D(d, sid)}
        />
      )}
      {activeSource && activeTab === "signals" && (
        <SignalsTab
          source={activeSource}
          role={activeRole}
          sleeve={activeSleeve}
          securityId={selectedSecurityId}
          onSelectStockId={setSelectedSecurityId}
          onOpenStock={(sid) => {
            setSelectedSecurityId(sid);
            setMarketMode("stock");
            setActiveTab("market");
          }}
          onSwitchSource={handleSourceChange}
          pinnedIds={pinnedIds}
          onPinnedChange={setPinnedIds}
          onInspectDate3D={(d) => handleInspectDate3D(d)}
        />
      )}
      {activeSource && activeTab === "risk" && (
        <RiskTab
          source={activeSource}
          role={activeRole}
          activeSleeve={activeSleeve}
          onJumpToSleeve={(sl) => {
            setActiveSleeve(sl);
            setActiveTab("lab");
          }}
        />
      )}
      {activeSource && activeTab === "lab" && (
        <StrategyLabTab
          source={activeSource}
          role={activeRole}
          sleeve={activeSleeve}
          onSelectSleeve={setActiveSleeve}
        />
      )}
    </TerminalShell>
  );
}
export default App;
