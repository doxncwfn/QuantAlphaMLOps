import type { ReactNode } from "react";

interface PanelHeaderProps {
  title: string;
  hint?: string;
  right?: ReactNode;
}

export function PanelHeader({ title, hint, right }: PanelHeaderProps) {
  return (
    <div className="mb-1 flex h-6 items-center gap-2 font-mono-num text-[11px]">
      <span
        title={hint ?? title}
        className="min-w-0 flex-1 truncate font-semibold uppercase text-slate-200"
      >
        {title}
      </span>
      {right && <div className="flex shrink-0 items-center gap-1">{right}</div>}
    </div>
  );
}
