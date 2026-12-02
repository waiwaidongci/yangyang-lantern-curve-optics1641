from enum import StrEnum


class Role(StrEnum):
    ANALYST = "analyst"
    REVIEWER = "reviewer"
    READER = "reader"


class RunState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Verdict(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"


class InspectionVerdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"


class TrialState(StrEnum):
    OPEN = "open"
    AWAITING_BACKFILL = "awaiting_backfill"
    FINALIZED = "finalized"
    FAILED = "failed"
