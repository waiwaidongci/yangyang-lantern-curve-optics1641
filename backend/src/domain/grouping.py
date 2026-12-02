"""Two-parameter grouping trials, holdout replacement and final selection.

流程：
1. 同一批次按固定分样得到拟合样 / 盲留样 / 备用样（见 :mod:`src.domain.splitting`）。
2. 两套分群参数在同一份拟合样上各自拟合，在同一份盲留样上按原门槛 0.70 与
   归族率 ``holdout_supported_share`` 择优。
3. 工位逐张查样会让被查盲留样失去盲性。定案时只替换被查过的留样：备用样须
   同模板系列且判定从未被查过；两套参数在原拟合样上重算（拟合照旧）。
4. 备用样补不齐则保持等待，不做定案；已定案的成绩与留样冻结，按原单回读。
"""
from src.domain.algorithm import evaluate_partition
from src.domain.decision import RULE
from src.domain.splitting import FIT, HOLDOUT, RESERVE

TRIAL_OPEN = "open"
TRIAL_AWAITING = "awaiting_backfill"
TRIAL_FINALIZED = "finalized"
TRIAL_FAILED = "failed"

ARM_A = "a"
ARM_B = "b"
ARMS = (ARM_A, ARM_B)

# 两套分群参数：同一调优字段 xi 的两个取值，均落在合同允许区间内。
ARM_XI = {ARM_A: 0.05, ARM_B: 0.10}
DEFAULT_XI_PAIR = (ARM_XI[ARM_A], ARM_XI[ARM_B])


def backfill_candidates(rows, assignments, inspected_ids):
    """Per-series replacement plan for holdout samples whose verdict was seen."""
    inspected_ids = set(inspected_ids)
    contaminated = sorted(
        identifier for identifier, role in assignments.items()
        if role == HOLDOUT and identifier in inspected_ids
    )
    row_by_id = {row["id"]: row for row in rows}
    reserves = sorted(
        identifier for identifier, role in assignments.items()
        if role == RESERVE and identifier not in inspected_ids
    )
    swaps = {}
    shortages = []
    for holdout_id in contaminated:
        series = row_by_id[holdout_id]["template_series"]
        for position, reserve_id in enumerate(reserves):
            if row_by_id[reserve_id]["template_series"] == series:
                swaps[holdout_id] = reserve_id
                reserves.pop(position)
                break
        else:
            shortages.append(holdout_id)
    return swaps, shortages


def apply_swaps(assignments, swaps):
    """Swap contaminated holdout ids with untouched reserves of the same series."""
    next_assignments = dict(assignments)
    for old_id, new_id in swaps.items():
        if next_assignments.get(old_id) != HOLDOUT or next_assignments.get(new_id) != RESERVE:
            raise ValueError("Replacement samples must come from the reserve of the same template series.")
        next_assignments[old_id] = RESERVE
        next_assignments[new_id] = HOLDOUT
    return next_assignments


def _indexes(rows, assignments):
    by_id = {row["id"]: i for i, row in enumerate(rows)}
    return {
        role: [by_id[identifier] for identifier in sorted(by_id) if assignments[identifier] == role]
        for role in (FIT, HOLDOUT, RESERVE)
    }


def run_arms(rows, assignments, xi_pair=None):
    """Evaluate both parameter arms on the shared fit and holdout samples."""
    xi_pair = xi_pair or DEFAULT_XI_PAIR
    indexes = _indexes(rows, assignments)
    fit_idx, holdout_idx = indexes[FIT], indexes[HOLDOUT]
    if len(fit_idx) < 14:
        raise ValueError("Collect more different folding signatures before estimating neighborhood structure.")
    if not holdout_idx:
        raise ValueError("The blind holdout is empty; reserve more samples before opening a trial.")
    arms = {}
    for label, xi in zip(ARMS, xi_pair):
        result = evaluate_partition(rows, xi, fit_idx, holdout_idx)
        share = result["metrics"]["holdout_supported_share"]
        arms[label] = {
            "arm": label,
            "xi": xi,
            "metrics": result["metrics"],
            "diagnostics": result["diagnostics"],
            "records": result["records"],
            "threshold_met": share >= RULE["threshold"],
        }
    return arms, indexes


def select_winner(arms):
    """原门槛先筛，再按盲留样归族率择优；并列时噪声率低者优先，仍并列取 a 组。"""
    eligible = [label for label in ARMS if arms[label]["threshold_met"]]
    if not eligible:
        return None
    def ranking(label):
        arm = arms[label]
        return (
            -arm["metrics"]["holdout_supported_share"],
            arm["metrics"]["optics_fit_noise_share"],
            0 if label == ARM_A else 1,
        )
    return min(eligible, key=ranking)
