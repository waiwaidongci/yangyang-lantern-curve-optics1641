from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from src.cache import write_allowed
from src.enums import Role, TrialState
from src.errors import Problem
from src.security import current_user, require
from src.schemas.grouping import (
    GroupingTrialDetail,
    GroupingTrialInput,
    GroupingTrialItem,
    InspectionInput,
    InspectionItem,
)
from src.services import grouping


router = APIRouter(prefix="/grouping-trials", tags=["Two-parameter grouping trials"])


@router.post("", response_model=GroupingTrialItem, status_code=201)
def open_trial(data: GroupingTrialInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"trial:{user['id']}", 20):
        raise Problem(429, "trial_limited", "Trial quota reached.")
    trial_id = grouping.create_trial(data, user["id"])
    return grouping.detail(trial_id)


@router.get("", response_model=list[GroupingTrialItem])
def list_trials(
    dataset_id: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    return grouping.list_trials(dataset_id, limit, offset)


@router.get("/{trial_id}", response_model=GroupingTrialDetail)
def read_trial(trial_id: UUID, _user=Depends(current_user)):
    return grouping.detail(trial_id)


@router.put("/{trial_id}/inspections", response_model=InspectionItem, status_code=201)
def inspect_sample(trial_id: UUID, data: InspectionInput, user=Depends(require(Role.REVIEWER))):
    grouping.record_inspection(trial_id, user["id"], data)
    detail = grouping.detail(trial_id)
    return next(item for item in detail["inspections"] if item["observation_id"] == data.observation_id)


@router.post("/{trial_id}/finalize", response_model=GroupingTrialDetail)
def finalize_trial(trial_id: UUID, user=Depends(require(Role.REVIEWER))):
    trial, completed = grouping.finalize_trial(trial_id, user["id"])
    if not completed and trial["state"] == TrialState.AWAITING_BACKFILL:
        raise Problem(
            409, "backfill_unavailable",
            "Not enough untouched reserve samples of the same template series; the trial waits for backfill. "
            f"Missing replacements: {', '.join(trial['backfill_shortage'])}.",
        )
    return grouping.detail(trial_id)
