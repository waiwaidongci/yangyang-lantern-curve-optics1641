"""Deterministic three-way split of a paper batch: fitting / blind holdout / reserve.

两个参数族共用同一份拟合样与同一份盲留样，因此分样在创建试算时完成一次并落库；
备用样仅在盲留样被工位逐张查过后，按同模板系列换样时启用。
"""
from src.domain.algorithm import REF_LIMIT, SEED

HOLDOUT_SHARE = 0.20
FIT = "fit"
HOLDOUT = "holdout"
RESERVE = "reserve"
ROLES = (FIT, HOLDOUT, RESERVE)


def partition_rows(rows):
    """Return ``{row_id: role}`` plus ordered index lists for each role.

    每个模板系列内独立分层，保证备用样与被换留样同系列；分样顺序由固定种子与
    观测 id 决定，同一批次重复试算得到完全一致的分样。
    """
    import numpy as np

    ordered = sorted(range(len(rows)), key=lambda i: rows[i]["id"])
    rng = np.random.default_rng(SEED)
    roles = [RESERVE] * len(rows)
    by_series = {}
    for position in ordered:
        by_series.setdefault(rows[position]["template_series"], []).append(position)

    for series_positions in by_series.values():
        shuffled = list(rng.permutation(np.array(series_positions, dtype=int)))
        holdout_quota = max(1, round(len(shuffled) * HOLDOUT_SHARE))
        for position in shuffled[:holdout_quota]:
            roles[position] = HOLDOUT
        for position in shuffled[holdout_quota:]:
            roles[position] = FIT

    # 拟合样沿用算法既有的 420 条上限；被截出的拟合样转为备用样。
    fit_order = [i for i in ordered if roles[i] == FIT]
    for position in fit_order[REF_LIMIT:]:
        roles[position] = RESERVE

    assignments = {rows[i]["id"]: roles[i] for i in ordered}
    indexes = {
        role: [i for i in ordered if roles[i] == role]
        for role in ROLES
    }
    return assignments, indexes
