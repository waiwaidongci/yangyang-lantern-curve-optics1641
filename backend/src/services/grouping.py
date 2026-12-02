"""Orchestration for two-parameter grouping trials and blind-holdout inspections."""
from src.database import pool
from src.domain import grouping, splitting
from src.enums import TrialState
from src.errors import Problem
from src.models import audit, datasets, grouping as group_model, inspections as inspect_model


def _partition_rows(rows, assignments):
    order = {row["id"]: index for index, row in enumerate(sorted(rows, key=lambda row: row["id"]))}
    return [
        {
            "observation_id": row["id"],
            "template_series": row["template_series"],
            "role": assignments[row["id"]],
            "ordinal": order[row["id"]],
        }
        for row in sorted(rows, key=lambda row: row["id"])
    ]


def _serialize_arms(arms):
    return {
        label: {
            "arm": arm["arm"],
            "xi": arm["xi"],
            "metrics": arm["metrics"],
            "diagnostics": arm["diagnostics"],
            "records": arm["records"],
            "threshold_met": arm["threshold_met"],
        }
        for label, arm in arms.items()
    }


def create_trial(data, actor_id):
    with pool.connection() as conn:
        dataset = datasets.retrieve(conn, data.dataset_id)
        if dataset is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        if data.xi_a == data.xi_b:
            raise Problem(422, "parameters_identical", "The two grouping parameter sets must differ.")
        rows = dataset["rows"]
        try:
            assignments, _ = splitting.partition_rows(rows)
            arms, _ = grouping.run_arms(rows, assignments, (data.xi_a, data.xi_b))
        except ValueError as error:
            raise Problem(422, "trial_not_computable", str(error)[:300]) from None
        winner = grouping.select_winner(arms)
        trial_id = group_model.create(
            conn,
            dataset_id=data.dataset_id,
            actor_id=actor_id,
            xi_a=data.xi_a,
            xi_b=data.xi_b,
            checksum=dataset["checksum"],
            assignments=assignments,
            arm_results=_serialize_arms(arms),
            winner_arm=winner,
        )
        group_model.insert_partitions(conn, trial_id, _partition_rows(rows, assignments))
        audit.record(
            conn, actor_id, "grouping_trial.created", trial_id,
            {"dataset_id": str(data.dataset_id), "xi_pair": [data.xi_a, data.xi_b], "winner_arm": winner},
        )
    return trial_id


def record_inspection(trial_id, actor_id, data):
    with pool.connection() as conn:
        trial = group_model.retrieve(conn, trial_id, lock=True)
        if trial is None:
            raise Problem(404, "trial_missing", "Grouping trial was not found.")
        if trial["state"] == TrialState.FINALIZED:
            # 已定案成绩与留样按原单回读，不再接受新的查样。
            raise Problem(409, "trial_finalized", "The trial is finalized; its samples and results are frozen.")
        if data.observation_id not in trial["assignments"]:
            raise Problem(404, "observation_missing", "This observation does not belong to the trial batch.")
        if trial["assignments"][data.observation_id] != splitting.HOLDOUT:
            raise Problem(422, "not_a_holdout", "Only blind holdout samples carry per-sheet verdicts at the workstation.")
        if inspect_model.exists(conn, trial_id, data.observation_id):
            raise Problem(409, "inspection_recorded", "This holdout sample already has a recorded verdict.")
        inspect_model.record(
            conn, trial_id, data.observation_id, actor_id, data.verdict.value, data.note,
        )
        audit.record(
            conn, actor_id, "holdout.inspected", trial_id,
            {"observation_id": data.observation_id, "verdict": data.verdict.value},
        )
        return {
            "trial_id": trial_id,
            "observation_id": data.observation_id,
            "verdict": data.verdict,
            "note": data.note,
        }


def finalize_trial(trial_id, actor_id):
    with pool.connection() as conn:
        # 查样与定案并发：锁试算行并锁定查样行，以本事务内查到的判定为准。
        trial = group_model.retrieve(conn, trial_id, lock=True)
        if trial is None:
            raise Problem(404, "trial_missing", "Grouping trial was not found.")
        if trial["state"] == TrialState.FINALIZED:
            raise Problem(409, "trial_finalized", "The trial is already finalized; read the frozen record.")
        if trial["state"] == TrialState.FAILED:
            raise Problem(409, "trial_failed", "The trial failed; open a new trial on a valid batch.")

        dataset = datasets.retrieve(conn, trial["dataset_id"])
        rows = dataset["rows"]
        inspected = inspect_model.inspected_ids(conn, trial_id, lock=True)
        assignments = dict(trial["assignments"])
        swaps, shortage = grouping.backfill_candidates(rows, assignments, inspected)

        if shortage:
            # 补不齐就等：保留缺口清单，不改动任何成绩。
            group_model.mark_awaiting(conn, trial_id, swaps, shortage)
            audit.record(
                conn, actor_id, "grouping_trial.backfill_waiting", trial_id,
                {"shortage": shortage, "inspected": sorted(inspected)},
            )
            refreshed = group_model.retrieve(conn, trial_id)
            return refreshed, False

        next_assignments = grouping.apply_swaps(assignments, swaps)
        try:
            # 两套旧成绩失效，换样后重算；拟合样集合保持不变。
            arms, _ = grouping.run_arms(rows, next_assignments, (trial["xi_a"], trial["xi_b"]))
        except ValueError as error:
            group_model.mark_failed(conn, trial_id, str(error))
            audit.record(conn, actor_id, "grouping_trial.failed", trial_id, {"reason": str(error)[:300]})
            refreshed = group_model.retrieve(conn, trial_id)
            return refreshed, False

        winner = grouping.select_winner(arms)
        if winner is None:
            group_model.mark_failed(conn, trial_id, "Neither parameter arm met the holdout threshold after replacement.")
            audit.record(conn, actor_id, "grouping_trial.failed", trial_id, {"reason": "threshold_unmet"})
            refreshed = group_model.retrieve(conn, trial_id)
            return refreshed, False

        group_model.finalize(
            conn, trial_id, actor_id, inspected, swaps, next_assignments,
            _serialize_arms(arms), winner,
        )
        group_model.replace_partitions(conn, trial_id, _partition_rows(rows, next_assignments))
        audit.record(
            conn, actor_id, "grouping_trial.finalized", trial_id,
            {"winner_arm": winner, "replaced": sorted(swaps), "inspected": sorted(inspected)},
        )
        return group_model.retrieve(conn, trial_id), True


def _detail(conn, trial):
    return {
        **trial,
        "partitions": group_model.partitions(conn, trial["id"]),
        "inspections": inspect_model.list_for_trial(conn, trial["id"]),
    }


def detail(trial_id):
    with pool.connection() as conn:
        trial = group_model.retrieve(conn, trial_id)
        if trial is None:
            raise Problem(404, "trial_missing", "Grouping trial was not found.")
        return _detail(conn, trial)


def list_trials(dataset_id, limit, offset):
    with pool.connection() as conn:
        if dataset_id is not None:
            return group_model.list_for_dataset(conn, dataset_id, limit, offset)
        return group_model.list_recent(conn, limit, offset)
