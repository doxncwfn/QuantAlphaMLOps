"""Unified read-only adapter over outputs/{v27_fixed,v30} and canonical qam runs/ directories."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from qam.common.settings import REPO_ROOT, settings


@dataclass
class SleeveInfo:
    name: str
    group: str
    has_weights: bool
    oos_selected: bool = False
    oos_tuned: bool = False
    oos_reason: str | None = None
    weight_path: Path | None = None


@dataclass
class DatasetSource:
    id: str
    label: str
    kind: str  # "v27_fixed" | "v30" | "qam_portfolio" | "qam_train"
    root: Path
    role_predictions: dict[str, Path] = field(default_factory=dict)
    role_gate_alpha: dict[str, Path] = field(default_factory=dict)
    role_peer_influence: dict[str, Path] = field(default_factory=dict)
    role_peer_meta: dict[str, Path] = field(default_factory=dict)
    role_metrics_per_date: dict[str, Path] = field(default_factory=dict)
    sleeves: dict[str, SleeveInfo] = field(default_factory=dict)
    schedule_paths: dict[str, Path] = field(default_factory=dict)
    pnl_path: Path | None = None
    weights_long_path: Path | None = None
    leaderboard_path: Path | None = None
    tables_dirs: list[Path] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)
    # In-memory caches per source
    _pred_cache: dict[str, pl.DataFrame] = field(default_factory=dict, repr=False)
    _gate_cache: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    _weight_cache: dict[str, pl.DataFrame] = field(default_factory=dict, repr=False)
    _pnl_df_cache: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def roles(self) -> list[str]:
        return list(self.role_predictions.keys())

    @property
    def sleeve_names(self) -> list[str]:
        return list(self.sleeves.keys())

    def load_predictions(self, role: str) -> pl.DataFrame:
        if role not in self.role_predictions:
            if not self.role_predictions:
                raise KeyError(f"No prediction files in source {self.id}")
            role = next(iter(self.role_predictions))
        if role not in self._pred_cache:
            df = pl.read_parquet(self.role_predictions[role])
            cols = set(df.columns)
            exprs = [
                pl.col("date").cast(pl.Date),
                pl.col("security_id").cast(pl.Int64),
                pl.col("score").cast(pl.Float64),
                pl.col("label").cast(pl.Float64) if "label" in cols else pl.lit(None, dtype=pl.Float64).alias("label"),
                pl.col("fold").cast(pl.Utf8) if "fold" in cols else pl.lit("fold_00").alias("fold"),
            ]
            self._pred_cache[role] = df.select(exprs).sort(["date", "security_id"])
        return self._pred_cache[role]

    def load_gate_alpha(self, role: str) -> pd.DataFrame | None:
        path = self.role_gate_alpha.get(role)
        if path is None and self.role_gate_alpha:
            path = next(iter(self.role_gate_alpha.values()))
        if path is None or not path.exists():
            return None
        cache_k = role if role in self.role_gate_alpha else next(iter(self.role_gate_alpha))
        if cache_k not in self._gate_cache:
            df = pd.read_parquet(path)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            else:
                df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            self._gate_cache[cache_k] = df
        return self._gate_cache[cache_k]

    def load_sleeve_weights(self, sleeve: str) -> pl.DataFrame | None:
        info = self.sleeves.get(sleeve)
        if info is None or not info.has_weights:
            return None
        if sleeve in self._weight_cache:
            return self._weight_cache[sleeve]

        if info.weight_path is not None and info.weight_path.exists():
            df = pl.read_parquet(info.weight_path)
            df = df.select(
                pl.col("date").cast(pl.Date),
                pl.col("security_id").cast(pl.Int64),
                pl.col("weight").cast(pl.Float64),
            )
            self._weight_cache[sleeve] = df
            return df

        if self.weights_long_path is not None and self.weights_long_path.exists():
            df = (
                pl.scan_parquet(self.weights_long_path)
                .filter(pl.col("sleeve") == sleeve)
                .select(
                    pl.col("date").cast(pl.Date),
                    pl.col("security_id").cast(pl.Int64),
                    pl.col("weight").cast(pl.Float64),
                )
                .collect()
            )
            self._weight_cache[sleeve] = df
            return df
        return None

    def load_pnl_table(self) -> pd.DataFrame | None:
        if self.pnl_path is None or not self.pnl_path.exists():
            return None
        if self._pnl_df_cache is None:
            df = pd.read_parquet(self.pnl_path)
            df["date"] = pd.to_datetime(df["date"])
            self._pnl_df_cache = df
        return self._pnl_df_cache

    def find_table(self, filename: str) -> Path | None:
        for d in self.tables_dirs:
            cand = d / filename
            if cand.exists():
                return cand
        return None


def _classify_output_sleeve(name: str, folder_tag: str) -> tuple[str, bool, bool, str | None]:
    if folder_tag == "regime_forensics_opt":
        return (
            "PCA_Regime_Frontier",
            False,
            True,
            "Recipe constants & era forensics tuned after inspecting 2011-2024 OOS results (v27pit_pca_admm).",
        )
    if folder_tag == "cost_resilient":
        return (
            "Cost_Resilient_ADMM",
            False,
            True,
            "ADMM L1 / deadzone / pool constants fixed after reading OOS results (v27pit_cost_resilient).",
        )
    if folder_tag == "experiments" or folder_tag.endswith("_experiments"):
        return (
            "Experiments",
            False,
            True,
            "Experimental ADMM / ERC sleeve output.",
        )
    if name.startswith("G_"):
        return (
            "Overlay_Suite",
            True,
            False,
            "G-overlay built on top OOS-selected ensemble (oos_selected).",
        )
    return ("Portfolio_Suite", False, False, None)


def _discover_output_version(
    base_dir: Path,
    source_id: str,
    label: str,
    kind: str,
    weight_folders: list[tuple[str, Path]],
    table_folders: list[Path],
) -> DatasetSource | None:
    """Generic output-version discoverer reusable across v27_fixed, v30, and future production configs."""
    if not base_dir.exists():
        return None

    role_preds: dict[str, Path] = {}
    role_gates: dict[str, Path] = {}
    role_peers: dict[str, Path] = {}
    role_pmeta: dict[str, Path] = {}

    # Prefer canonical role order when present, then discover any additional predictions_*.parquet
    preferred_order = ("raw_t1", "risk_t1", "risk_t5")
    discovered_preds = sorted(
        p for p in base_dir.glob("predictions_*.parquet") if " copy" not in p.name
    )
    ordered_roles: list[tuple[str, Path]] = []
    for r in preferred_order:
        p = base_dir / f"predictions_{r}.parquet"
        if p.exists():
            ordered_roles.append((r, p))
    for p in discovered_preds:
        r = p.stem.removeprefix("predictions_")
        if all(existing_r != r for existing_r, _ in ordered_roles):
            ordered_roles.append((r, p))

    for r, pp in ordered_roles:
        role_preds[r] = pp
        gp = base_dir / f"gate_alpha_{r}.parquet"
        if gp.exists():
            role_gates[r] = gp
        pi = base_dir / f"peer_influence_{r}.parquet"
        if pi.exists():
            role_peers[r] = pi
        pm = base_dir / f"peer_meta_{r}.parquet"
        if pm.exists():
            role_pmeta[r] = pm

    if not role_preds:
        return None

    sleeves: dict[str, SleeveInfo] = {}
    schedules: dict[str, Path] = {}
    for tag, wdir in weight_folders:
        if not wdir.exists():
            continue
        for fp in sorted(wdir.glob("weights_*.parquet")):
            if " copy" in fp.name:
                continue
            sname = fp.stem.removeprefix("weights_")
            if sname in sleeves:
                continue
            group, oos_sel, oos_tuned, reason = _classify_output_sleeve(sname, tag)
            sleeves[sname] = SleeveInfo(
                name=sname,
                group=group,
                has_weights=True,
                oos_selected=oos_sel,
                oos_tuned=oos_tuned,
                oos_reason=reason,
                weight_path=fp,
            )
        for sp in sorted(wdir.glob("schedule_*.csv")):
            if " copy" in sp.name:
                continue
            sname = sp.stem.removeprefix("schedule_")
            if sname not in schedules:
                schedules[sname] = sp

    tables_dirs = [p for p in table_folders if p.exists()]
    return DatasetSource(
        id=source_id,
        label=label,
        kind=kind,
        root=base_dir,
        role_predictions=role_preds,
        role_gate_alpha=role_gates,
        role_peer_influence=role_peers,
        role_peer_meta=role_pmeta,
        sleeves=sleeves,
        schedule_paths=schedules,
        tables_dirs=tables_dirs,
    )


def _discover_qam_runs(runs_root: Path) -> list[DatasetSource]:
    out: list[DatasetSource] = []
    pf_root = runs_root / "portfolio"
    train_root = runs_root / "train"

    if pf_root.exists():
        for rdir in sorted(pf_root.iterdir(), reverse=True):
            meta_p = rdir / "meta.json"
            if not rdir.is_dir() or not meta_p.exists():
                continue
            try:
                meta = json.loads(meta_p.read_text())
            except Exception:
                continue
            if meta.get("status") != "done":
                continue

            role_preds: dict[str, Path] = {}
            role_gates: dict[str, Path] = {}
            role_metrics: dict[str, Path] = {}
            for role, train_id in (meta.get("models") or {}).items():
                tdir = train_root / str(train_id)
                if (tdir / "predictions.parquet").exists():
                    role_preds[role] = tdir / "predictions.parquet"
                if (tdir / "gate_alpha.parquet").exists():
                    role_gates[role] = tdir / "gate_alpha.parquet"
                if (tdir / "evaluation" / "metrics_per_date.parquet").exists():
                    role_metrics[role] = tdir / "evaluation" / "metrics_per_date.parquet"

            extras: dict[str, Any] = {}
            if (rdir / "extras.json").exists():
                try:
                    extras = json.loads((rdir / "extras.json").read_text())
                except Exception:
                    extras = {}

            eval_block = extras.get("evaluation") or {}
            oos_sel_set = set((eval_block.get("oos_selected") or {}).get("sleeves") or [])
            oos_tuned_map = dict((eval_block.get("oos_tuned") or {}).get("sleeves") or {})

            weights_long = None
            wdir = rdir / "weights"
            if wdir.exists():
                wfiles = sorted(wdir.glob("*.parquet"))
                if wfiles:
                    weights_long = wfiles[0]

            sleeves: dict[str, SleeveInfo] = {}
            lb_path = rdir / "leaderboard.parquet"
            if lb_path.exists():
                lb = pd.read_parquet(lb_path)
                name_col = "Strategy" if "Strategy" in lb.columns else lb.columns[0]
                grp_col = "Group" if "Group" in lb.columns else None
                for row in lb.itertuples(index=False):
                    sname = str(getattr(row, name_col))
                    grp = str(getattr(row, grp_col)) if grp_col else "Strategy"
                    sleeves[sname] = SleeveInfo(
                        name=sname,
                        group=grp,
                        has_weights=weights_long is not None,
                        oos_selected=sname in oos_sel_set,
                        oos_tuned=sname in oos_tuned_map,
                        oos_reason=oos_tuned_map.get(sname),
                    )

            exp_name = meta.get("experiment", rdir.name)
            out.append(
                DatasetSource(
                    id=f"run:{rdir.name}",
                    label=f"qam run · {exp_name} ({rdir.name[:15]})",
                    kind="qam_portfolio",
                    root=rdir,
                    role_predictions=role_preds,
                    role_gate_alpha=role_gates,
                    role_metrics_per_date=role_metrics,
                    sleeves=sleeves,
                    pnl_path=rdir / "pnl.parquet" if (rdir / "pnl.parquet").exists() else None,
                    weights_long_path=weights_long,
                    leaderboard_path=lb_path if lb_path.exists() else None,
                    tables_dirs=[rdir / "tables"] if (rdir / "tables").exists() else [],
                    extras=extras,
                )
            )
    return out


class SourceRegistry:
    def __init__(self, repo_root: Path | None = None, runs_root: Path | None = None) -> None:
        self.repo_root = (repo_root or REPO_ROOT).resolve()
        self.runs_root = (runs_root or settings().runs_root).resolve()
        self._sources: dict[str, DatasetSource] = {}
        self.refresh()

    def refresh(self) -> None:
        found: dict[str, DatasetSource] = {}
        for src in _discover_qam_runs(self.runs_root):
            found[src.id] = src

        outputs_root = self.repo_root / "outputs"
        if outputs_root.exists():
            for d in sorted(outputs_root.iterdir()):
                if not d.is_dir() or d.name.startswith("."):
                    continue
                weight_folders: list[tuple[str, Path]] = []
                table_folders: list[Path] = []
                if (d / "weights").is_dir():
                    weight_folders.append((d.name, d / "weights"))
                if (d / "tables").is_dir():
                    table_folders.append(d / "tables")
                for sub in sorted(d.iterdir()):
                    if not sub.is_dir() or sub.name.startswith("."):
                        continue
                    wdir = sub / "weights"
                    if wdir.is_dir():
                        weight_folders.append((sub.name, wdir))
                    tdir = sub / "tables"
                    if tdir.is_dir():
                        table_folders.append(tdir)
                    elif any(sub.glob("*.csv")):
                        table_folders.append(sub)
                table_folders.append(d)

                src = _discover_output_version(
                    d,
                    source_id=d.name,
                    label=d.name,
                    kind="outputs",
                    weight_folders=weight_folders,
                    table_folders=table_folders,
                )
                if src is not None:
                    tags = [f"{len(src.role_predictions)}R"]
                    if src.sleeves:
                        tags.append(f"{len(src.sleeves)}S")
                    if src.role_peer_influence:
                        tags.append("PeerAttn")
                    src.label = f"{d.name} · {' · '.join(tags)}"
                    found[src.id] = src

        self._sources = found

    def list_sources(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for s in self._sources.values():
            items.append(
                {
                    "id": s.id,
                    "label": s.label,
                    "kind": s.kind,
                    "roles": s.roles,
                    "has_peer_influence": bool(s.role_peer_influence),
                    "sleeves": [
                        {
                            "name": sl.name,
                            "group": sl.group,
                            "has_weights": sl.has_weights,
                            "oos_selected": sl.oos_selected,
                            "oos_tuned": sl.oos_tuned,
                            "oos_reason": sl.oos_reason,
                        }
                        for sl in s.sleeves.values()
                    ],
                }
            )
        return items

    def get(self, source_id: str | None = None) -> DatasetSource:
        if source_id and source_id in self._sources:
            return self._sources[source_id]
        for s in self._sources.values():
            if any(sl.has_weights for sl in s.sleeves.values()):
                return s
        if self._sources:
            return next(iter(self._sources.values()))
        raise KeyError("No dataset sources found under runs/ or outputs/")


@lru_cache(maxsize=1)
def get_registry() -> SourceRegistry:
    return SourceRegistry()
