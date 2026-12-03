"""Pydantic schemas for the QuantAlphaMLOps web API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SandboxRequest(BaseModel):
    source: str = "v27_fixed"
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
