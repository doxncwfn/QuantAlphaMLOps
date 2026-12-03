import { useEffect, useState } from "react";
import { TerminalShell } from "./components/TerminalShell";
import { api } from "./lib/api";
import type { SourceInfo, StockSearchItem, TabId } from "./lib/types";
import { DayBox3DTab } from "./tabs/DayBox3DTab";
import { RankingPathTab } from "./tabs/RankingPathTab";
import { RiskAttributionTab } from "./tabs/RiskAttributionTab";
import { SandboxTab } from "./tabs/SandboxTab";
import { SignalGateLabTab } from "./tabs/SignalGateLabTab";
import { SleevesTranchesTab } from "./tabs/SleevesTranchesTab";
import { StockExplorerTab } from "./tabs/StockExplorerTab";
import { StrategyLabTab } from "./tabs/StrategyLabTab";

export function App() {
  const [sources, setSources] = useState<SourceInfo[]>([]);
  const [activeSource, setActiveSource] = useState<string>("v27_fixed");
  const [activeRole, setActiveRole] = useState<string>("raw_t1");
  const [activeSleeve, setActiveSleeve] = useState<string>("");
  const [activeTab, setActiveTab] = useState<TabId>("lab");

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
        const def = res.sources.find((s) => s.id === "v27_fixed") ?? res.sources[0];
        if (def) {
          setActiveSource(def.id);
          setActiveRole(def.roles[0] ?? "raw_t1");
          const preferred =
            def.sleeves.find((sl) => sl.name === "R6_ENS_Core4_InVT_ERC") ??
            def.sleeves.find((sl) => sl.name === "P3C_ENS_Cross_ERC_ADMM_F4") ??
            def.sleeves.find((sl) => sl.has_weights) ??
            def.sleeves[0];
          if (preferred) setActiveSleeve(preferred.name);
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
      if (first) setActiveSleeve(first.name);
    }
  };

  const handleJumpStock = (stock: StockSearchItem) => {
    setSelectedSecurityId(stock.security_id);
    setActiveTab("stock");
  };

  const handleInspectDate3D = (date: string, extraPinId?: number) => {
    setBoxDate(date);
    if (extraPinId && !pinnedIds.includes(extraPinId)) {
      setPinnedIds((prev) => [...prev, extraPinId]);
    }
    setActiveTab("box3d");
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
      {activeTab === "stock" && (
        <StockExplorerTab
          source={activeSource}
          role={activeRole}
          sleeve={activeSleeve}
          securityId={selectedSecurityId}
          onSelectStock={(st) => setSelectedSecurityId(st.security_id)}
          onInspectDate3D={(d, sid) => handleInspectDate3D(d, sid)}
        />
      )}
      {activeTab === "lab" && (
        <StrategyLabTab
          source={activeSource}
          role={activeRole}
          sleeve={activeSleeve}
          onSelectSleeve={setActiveSleeve}
        />
      )}
      {activeTab === "rankings" && (
        <RankingPathTab
          source={activeSource}
          role={activeRole}
          sleeve={activeSleeve}
          pinnedIds={pinnedIds}
          onPinnedChange={setPinnedIds}
          onInspectDate3D={(d) => handleInspectDate3D(d)}
        />
      )}
      {activeTab === "box3d" && (
        <DayBox3DTab
          source={activeSource}
          role={activeRole}
          sleeve={activeSleeve}
          targetDate={boxDate}
          onDateChange={setBoxDate}
          pinnedIds={pinnedIds}
          onPinnedChange={setPinnedIds}
          onOpenStock={(sid) => {
            setSelectedSecurityId(sid);
            setActiveTab("stock");
          }}
        />
      )}
      {activeTab === "signal_gate" && <SignalGateLabTab source={activeSource} role={activeRole} />}
      {activeTab === "attribution" && (
        <RiskAttributionTab
          source={activeSource}
          activeSleeve={activeSleeve}
          onJumpToSleeve={(sl) => {
            setActiveSleeve(sl);
            setActiveTab("lab");
          }}
        />
      )}
      {activeTab === "sleeves" && <SleevesTranchesTab source={activeSource} role={activeRole} />}
      {activeTab === "sandbox" && (
        <SandboxTab source={activeSource} role={activeRole} sleeve={activeSleeve} />
      )}
    </TerminalShell>
  );
}
export default App;
