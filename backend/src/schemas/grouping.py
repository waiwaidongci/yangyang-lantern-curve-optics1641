from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.enums import InspectionVerdict, TrialState


class GroupingTrialInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: UUID
    xi_a: float = Field(default=0.05, ge=0.025, le=0.20)
    xi_b: float = Field(default=0.10, ge=0.025, le=0.20)


class InspectionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    observation_id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    verdict: InspectionVerdict
    note: str = Field(min_length=1, max_length=600)


class PartitionItem(BaseModel):
    observation_id: str
    template_series: str
    role: str
    ordinal: int


class InspectionItem(BaseModel):
    observation_id: str
    verdict: InspectionVerdict
    note: str
    inspector: str
    created_at: datetime


class ArmSummary(BaseModel):
    arm: str
    xi: float
    metrics: dict[str, Any]
    threshold_met: bool


class GroupingTrialItem(BaseModel):
    id: UUID
    dataset_id: UUID
    state: TrialState
    xi_a: float
    xi_b: float
    winner_arm: str | None
    failure: str | None
    backfill_swaps: dict[str, str]
    backfill_shortage: list[str]
    finalized_inspected: list[str]
    created_at: datetime
    finalized_at: datetime | None


class GroupingTrialDetail(GroupingTrialItem):
    checksum: str
    assignments: dict[str, str]
    arm_results: dict[str, Any] | None
    partitions: list[PartitionItem]
    inspections: list[InspectionItem]
