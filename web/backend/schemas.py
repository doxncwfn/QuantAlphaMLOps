"""Pydantic schemas for the QuantAlphaMLOps web API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SandboxRequest(BaseModel):
    source: str = ""
    mode: Literal["sleeve_cost", "signal_builder"] = "sleeve_cost"
    sleeve: str | None = None
    role: str = "raw_t1"
    # Shared simulator parameters
    cost_bps: float = Field(default=5.0, ge=0.0, le=50.0)
    impact_eta: float = Field(default=0.10, ge=0.0, le=1.0)
    book_size: float = Field(default=20_000_000.0, ge=100_000.0, le=1_000_000_000.0)
    borrow_ann: float = Field(default=0.005, ge=0.0, le=0.20)
    use_impact: bool = True
    # Signal builder parameters (only used when mode == "signal_builder")
    top_q: float = Field(default=0.10, ge=0.02, le=0.40)
    ema_halflife: float = Field(default=0.0, ge=0.0, le=30.0)
    hold_days: int = Field(default=1, ge=1, le=20)


# --- Strategy Playground Schemas ---


class ScoreRoleWeight(BaseModel):
    source: str = ""
    role: str = "raw_t1"
    weight: float = Field(default=1.0, ge=0.0, le=10.0)


class PlaygroundMemberSpec(BaseModel):
    id: str
    label: str | None = None
    kind: Literal["weight_sleeve", "rule_sleeve", "score_blend"]
    source: str = ""
    # weight_sleeve
    sleeve: str | None = None
    # rule_sleeve
    role: str = "raw_t1"
    # shared rule_sleeve & score_blend
    rule: Literal["rank_RAW", "top10_RAW", "top10_Buf10_20", "top10_HOLD5"] = "top10_HOLD5"
    top_q: float = Field(default=0.10, ge=0.02, le=0.40)
    buf_exit_q: float = Field(default=0.20, ge=0.05, le=0.45)
    hold_days: int = Field(default=5, ge=1, le=20)
    # score_blend (Method B)
    norm: Literal["rank", "zscore"] = "rank"
    blend_roles: list[ScoreRoleWeight] = Field(default_factory=list)
    # Static custom allocation weight (used when allocation.method == "static_custom")
    static_weight: float = Field(default=1.0, ge=0.0, le=100.0)


class AllocationSpec(BaseModel):
    method: Literal[
        "static_ew",
        "static_custom",
        "inv_vol",
        "erc",
        "min_var",
        "max_sharpe",
        "mean_cvar",
        "reg_ret_risk",
    ] = "erc"
    cov_estimator: Literal["ledoit_wolf", "corr_shrink"] = "ledoit_wolf"
    window_mode: Literal["expanding", "rolling"] = "expanding"
    roll_window: int = Field(default=126, ge=30, le=756)
    rebal_freq: int = Field(default=21, ge=1, le=126)
    warmup: int = Field(default=252, ge=20, le=504)
    purge: int = Field(default=6, ge=1, le=20)
    w_max: float = Field(default=0.50, ge=0.10, le=1.0)
    ema_alpha: float = Field(default=0.50, ge=0.05, le=1.0)
    hyst_tau: float = Field(default=0.0, ge=0.0, le=0.25)
    l2_reg: float = Field(default=0.10, ge=0.0, le=5.0)


class OverlaySpec(BaseModel):
    exec_mode: Literal["none", "l1_band", "partial_rebal", "turnover_throttle"] = "none"
    band_bps: float = Field(default=10.0, ge=0.5, le=100.0)
    partial_gamma: float = Field(default=0.35, ge=0.05, le=1.0)
    max_daily_1way_pct: float = Field(default=15.0, ge=1.0, le=60.0)
    max_single_w_pct: float = Field(default=5.0, ge=0.5, le=25.0)
    max_gross: float = Field(default=2.0, ge=0.5, le=3.0)
    vol_target_enabled: bool = False
    target_vol_pct: float = Field(default=9.0, ge=2.0, le=25.0)
    dd_brake_enabled: bool = False
    dd_start_pct: float = Field(default=3.5, ge=1.0, le=20.0)


class PlaygroundRequest(BaseModel):
    name: str = "Custom Ensemble"
    base_source: str = ""
    members: list[PlaygroundMemberSpec] = Field(min_length=1, max_length=12)
    allocation: AllocationSpec = Field(default_factory=AllocationSpec)
    overlay: OverlaySpec = Field(default_factory=OverlaySpec)
    cost_bps: float = Field(default=5.0, ge=0.0, le=30.0)
    impact_eta: float = Field(default=0.10, ge=0.0, le=0.50)
    book_size: float = Field(default=20_000_000.0, ge=100_000.0, le=1_000_000_000.0)
    borrow_ann: float = Field(default=0.005, ge=0.0, le=0.20)
    use_impact: bool = True
    oos_only: bool = True
