"""Immutable prospective paper-trading ledger and schema validator (Phase 0 Gate 6).

Enforces operational governance invariants for the genuinely unseen prospective
holdout (12-24 months post-freeze):

1. Every frozen model, checkpoint SHA-256, feature schema, universe version,
   execution convention, and TCA scenario must be locked in a ``FreezeManifest``
   BEFORE the first prospective evaluation date.
2. Every daily prediction for the ENTIRE eligible universe is persisted (never
   only selected/executed trades).
3. Strict causal timestamp ordering is validated on every record:
   ``signal_data_cutoff_utc < prediction_generated_utc < optimization_completed_utc
     < intended_entry_utc <= actual_open_reference_utc < intended_exit_utc``
4. Append-only SHA-256 hash-chained JSONL records prevent post-hoc editing or
   cherry-picking of prospective results.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator


def _canonical_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class FreezeManifest(BaseModel):
    """Immutable pre-registration record locking all system versions prior to paper trading."""

    protocol_version: str = "phase0_paper_trading_v1"
    freeze_timestamp_utc: datetime
    first_allowed_prospective_date: date
    target_horizon_months: int = Field(default=12, ge=12, le=36)
    preferred_horizon_months: int = Field(default=24, ge=12, le=36)
    git_commit_sha: str
    model_version: str
    checkpoint_hashes: dict[str, str]
    feature_schema_version: str
    data_schema_version: str
    universe_selection_version: str
    normalization_version: str
    portfolio_config: dict[str, Any]
    execution_convention: str = "next_open"
    tca_assumptions: dict[str, Any]
    historical_holdout_disclosures: list[str] = Field(
        default_factory=lambda: [
            "2011-2020: historical development and diagnostic period.",
            "2021-2024: previously inspected; NEVER describe as an untouched holdout.",
            "2025-2026 existing vendor data: incomplete secondary comparison dataset, NOT CRSP-parity.",
            "Prospective paper trading after freeze_timestamp_utc is the ONLY genuinely unseen holdout.",
        ]
    )

    @model_validator(mode="after")
    def _validate_freeze_dates(self) -> FreezeManifest:
        if self.first_allowed_prospective_date <= self.freeze_timestamp_utc.date():
            raise ValueError(
                "first_allowed_prospective_date must be strictly AFTER freeze_timestamp_utc.date()"
            )
        if not self.checkpoint_hashes:
            raise ValueError("checkpoint_hashes must record at least one frozen model SHA-256")
        if self.execution_convention != "next_open":
            raise ValueError(
                f"Canonical prospective benchmark requires execution_convention='next_open', got {self.execution_convention!r}"
            )
        return self

    def manifest_hash(self) -> str:
        return _canonical_hash(self.model_dump(mode="json"))


class DailyPredictionBatch(BaseModel):
    """Full-universe daily prediction record (preserves ALL eligible names, not just trades)."""

    trade_date: date
    manifest_hash: str
    model_version: str
    checkpoint_sha256: str
    feature_schema_version: str
    universe_selection_version: str
    signal_data_cutoff_utc: datetime
    prediction_generated_utc: datetime
    n_universe_eligible: int = Field(ge=1)
    n_predictions_recorded: int = Field(ge=1)
    predictions_artifact_path: str
    predictions_artifact_sha256: str
    missing_data_events: list[dict[str, Any]] = Field(default_factory=list)
    model_errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_batch(self) -> DailyPredictionBatch:
        if self.prediction_generated_utc <= self.signal_data_cutoff_utc:
            raise ValueError(
                "prediction_generated_utc must be strictly after signal_data_cutoff_utc"
            )
        if self.n_predictions_recorded < self.n_universe_eligible and not self.missing_data_events:
            raise ValueError(
                "Every prediction for the eligible universe must be recorded, or omissions explicitly logged in missing_data_events"
            )
        return self


class DailyDecisionRecord(BaseModel):
    """Immutable daily portfolio decision, hypothetical execution, and realized Next-Open record."""

    trade_date: date
    manifest_hash: str
    model_version: str
    checkpoint_sha256: str
    feature_schema_version: str
    universe_selection_version: str
    signal_data_cutoff_utc: datetime
    prediction_generated_utc: datetime
    portfolio_optimization_utc: datetime
    intended_entry_utc: datetime
    actual_open_reference_utc: datetime
    intended_exit_utc: datetime
    holding_period_sessions: int = Field(ge=1)
    intended_entry_price_basis: str = "Open[t]"
    actual_reference_open_source: str
    estimated_tc_bps_per_side: float = Field(ge=0.0)
    estimated_borrow_ann_bps: float = Field(ge=0.0)
    gross_exposure: float = Field(ge=0.0)
    net_exposure: float
    one_way_turnover: float = Field(ge=0.0)
    n_long_positions: int = Field(ge=0)
    n_short_positions: int = Field(ge=0)
    holdings_artifact_path: str
    holdings_artifact_sha256: str
    realized_next_open_gross_return: float | None = None
    realized_next_open_net_return: float | None = None
    missing_data_events: list[dict[str, Any]] = Field(default_factory=list)
    corporate_action_events: list[dict[str, Any]] = Field(default_factory=list)
    system_errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_causality(self) -> DailyDecisionRecord:
        if not (
            self.signal_data_cutoff_utc
            < self.prediction_generated_utc
            < self.portfolio_optimization_utc
            < self.intended_entry_utc
        ):
            raise ValueError(
                "Strict causal timestamp chain violated: signal_data_cutoff_utc < "
                "prediction_generated_utc < portfolio_optimization_utc < intended_entry_utc"
            )
        if self.actual_open_reference_utc < self.intended_entry_utc:
            raise ValueError(
                "actual_open_reference_utc cannot precede intended_entry_utc"
            )
        if self.intended_exit_utc <= self.actual_open_reference_utc:
            raise ValueError(
                "intended_exit_utc must be strictly after actual_open_reference_utc"
            )
        return self


class ProspectivePaperLedger:
    """Append-only SHA-256 hash-chained prospective paper-trading ledger."""

    GENESIS_HASH = "0" * 64

    def __init__(self, ledger_dir: Path, manifest: FreezeManifest) -> None:
        self.ledger_dir = Path(ledger_dir)
        self.manifest = manifest
        self._manifest_hash = manifest.manifest_hash()
        self.manifest_path = self.ledger_dir / "freeze_manifest.json"
        self.ledger_path = self.ledger_dir / "prospective_ledger.jsonl"

    def initialize(self) -> str:
        """Write immutable FreezeManifest if not yet initialized; fail if modified."""
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        payload = self.manifest.model_dump(mode="json")
        payload["manifest_hash"] = self._manifest_hash
        if self.manifest_path.exists():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing.get("manifest_hash") != self._manifest_hash:
                raise ValueError(
                    "FreezeManifest mismatch: cannot mutate a frozen prospective ledger manifest"
                )
        else:
            self.manifest_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
            )
        return self._manifest_hash

    def _last_hash(self) -> str:
        if not self.ledger_path.exists():
            return self.GENESIS_HASH
        lines = [
            ln.strip()
            for ln in self.ledger_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not lines:
            return self.GENESIS_HASH
        return str(json.loads(lines[-1])["record_hash"])

    def append_record(
        self, record: DailyPredictionBatch | DailyDecisionRecord
    ) -> dict[str, Any]:
        """Validate post-freeze date & manifest hash, then append hash-chained entry."""
        if not self.manifest_path.exists():
            self.initialize()
        if record.manifest_hash != self._manifest_hash:
            raise ValueError(
                f"Record manifest_hash {record.manifest_hash!r} != ledger manifest_hash {self._manifest_hash!r}"
            )
        if record.trade_date < self.manifest.first_allowed_prospective_date:
            raise ValueError(
                f"Pre-freeze trade_date {record.trade_date} < first_allowed_prospective_date "
                f"{self.manifest.first_allowed_prospective_date}"
            )
        prev_hash = self._last_hash()
        body = {
            "record_type": type(record).__name__,
            "prev_record_hash": prev_hash,
            "payload": record.model_dump(mode="json"),
        }
        rec_hash = _canonical_hash(body)
        envelope = {**body, "record_hash": rec_hash}
        with open(self.ledger_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(envelope, sort_keys=True) + "\n")
        return envelope

    def verify_chain(self) -> tuple[bool, int, str]:
        """Verify SHA-256 hash chain integrity across all appended ledger records."""
        if not self.ledger_path.exists():
            return True, 0, "empty_ledger"
        expected_prev = self.GENESIS_HASH
        n_records = 0
        for idx, line in enumerate(
            self.ledger_path.read_text(encoding="utf-8").splitlines()
        ):
            line = line.strip()
            if not line:
                continue
            env = json.loads(line)
            if env.get("prev_record_hash") != expected_prev:
                return False, idx, f"broken_prev_hash_at_row_{idx}"
            recomputed = _canonical_hash(
                {
                    "record_type": env["record_type"],
                    "prev_record_hash": env["prev_record_hash"],
                    "payload": env["payload"],
                }
            )
            if env.get("record_hash") != recomputed:
                return False, idx, f"tampered_record_hash_at_row_{idx}"
            expected_prev = recomputed
            n_records += 1
        return True, n_records, "valid_hash_chain"
