from datetime import datetime, timezone
from uuid import uuid4

import fakeredis
import pytest
from fastapi.testclient import TestClient

from src import cache
from src import app as app_module
from src.app import app
from src.domain import grouping as grouping_domain
from src.domain import splitting
from src.domain.fixture import sample_rows
from src.enums import Role
from src.routes import grouping as grouping_routes
from src.security import current_user
from src.services import grouping as grouping_service


ANALYST = {"id": uuid4(), "username": "analyst", "role": Role.ANALYST.value}
REVIEWER = {"id": uuid4(), "username": "reviewer", "role": Role.REVIEWER.value}
READER = {"id": uuid4(), "username": "reader", "role": Role.READER.value}
ACTIVE_USER = {"value": ANALYST}


@pytest.fixture
def client(monkeypatch):
    ACTIVE_USER["value"] = ANALYST
    fake = fakeredis.FakeRedis()
    # 各路由模块以 `from src.cache import ...` 绑定，统一替换它们看到的 Redis 客户端。
    monkeypatch.setattr(cache, "client", fake)
    monkeypatch.setattr(grouping_routes, "write_allowed", lambda *args, **kwargs: True)
    # 没有本地 PostgreSQL：app.py 以 `from ... import` 绑定了池与迁移，需 patch 其命名空间。
    monkeypatch.setattr(app_module.pool, "open", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_module.pool, "close", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_module, "migrate", lambda: None)
    # require() 每次生成新的依赖对象，无法按键覆盖；直接覆盖其内部的 current_user。
    app.dependency_overrides[current_user] = lambda: ACTIVE_USER["value"]
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class MemoryStore:
    def __init__(self):
        self.rows = sample_rows()
        self.dataset_id = uuid4()
        self.trials = {}
        self.inspections = {}

    def reset(self):
        self.trials.clear()
        self.inspections.clear()


STORE = MemoryStore()


def _arm_stub(assignments, xi_pair):
    arms, indexes = grouping_domain.run_arms(STORE.rows, assignments, xi_pair)
    return arms, indexes


@pytest.fixture
def wired(monkeypatch):
    STORE.reset()
    assignments, _ = splitting.partition_rows(STORE.rows)

    def fake_create_trial(data, actor_id):
        if data.xi_a == data.xi_b:
            from src.errors import Problem
            raise Problem(422, "parameters_identical", "The two parameter sets must differ.")
        arms, _ = _arm_stub(assignments, (data.xi_a, data.xi_b))
        trial_id = uuid4()
        STORE.trials[trial_id] = {
            "id": trial_id,
            "dataset_id": data.dataset_id,
            "state": "open",
            "xi_a": data.xi_a,
            "xi_b": data.xi_b,
            "checksum": "0" * 64,
            "assignments": dict(assignments),
            "arm_results": arms,
            "winner_arm": grouping_domain.select_winner(arms),
            "failure": None,
            "backfill_swaps": {},
            "backfill_shortage": [],
            "finalized_inspected": [],
            "finalized_at": None,
            "finalized_by": None,
            "created_at": datetime.now(timezone.utc),
        }
        STORE.inspections[trial_id] = {}
        return trial_id

    def fake_record(trial_id, actor_id, data):
        trial = STORE.trials[trial_id]
        if trial["state"] == "finalized":
            from src.errors import Problem
            raise Problem(409, "trial_finalized", "frozen")
        if trial["assignments"][data.observation_id] != splitting.HOLDOUT:
            from src.errors import Problem
            raise Problem(422, "not_a_holdout", "holdout only")
        if data.observation_id in STORE.inspections[trial_id]:
            from src.errors import Problem
            raise Problem(409, "inspection_recorded", "duplicate")
        STORE.inspections[trial_id][data.observation_id] = {
            "observation_id": data.observation_id,
            "verdict": data.verdict,
            "note": data.note,
            "inspector": REVIEWER["username"],
            "created_at": datetime.now(timezone.utc),
        }
        return {}

    def fake_finalize(trial_id, actor_id):
        trial = STORE.trials[trial_id]
        if trial["state"] == "finalized":
            from src.errors import Problem
            raise Problem(409, "trial_finalized", "already done")
        inspected = set(STORE.inspections[trial_id])
        swaps, shortage = grouping_domain.backfill_candidates(
            STORE.rows, trial["assignments"], inspected,
        )
        if shortage:
            trial["state"] = "awaiting_backfill"
            trial["backfill_swaps"] = swaps
            trial["backfill_shortage"] = shortage
            return trial, False
        next_assignments = grouping_domain.apply_swaps(trial["assignments"], swaps)
        arms, _ = _arm_stub(next_assignments, (trial["xi_a"], trial["xi_b"]))
        trial.update({
            "state": "finalized",
            "assignments": next_assignments,
            "arm_results": arms,
            "winner_arm": grouping_domain.select_winner(arms),
            "backfill_swaps": swaps,
            "finalized_inspected": sorted(inspected),
            "finalized_at": datetime.now(timezone.utc),
        })
        return trial, True

    def fake_detail(trial_id):
        trial = STORE.trials[trial_id]
        partitions = [
            {"observation_id": row["id"], "template_series": row["template_series"],
             "role": trial["assignments"][row["id"]], "ordinal": index}
            for index, row in enumerate(sorted(STORE.rows, key=lambda r: r["id"]))
        ]
        return {**trial, "partitions": partitions,
                "inspections": list(STORE.inspections[trial_id].values())}

    monkeypatch.setattr(grouping_service, "create_trial", fake_create_trial)
    monkeypatch.setattr(grouping_service, "record_inspection", fake_record)
    monkeypatch.setattr(grouping_service, "finalize_trial", fake_finalize)
    monkeypatch.setattr(grouping_service, "detail", fake_detail)
    monkeypatch.setattr(grouping_service, "list_trials",
                        lambda dataset_id, limit, offset: list(STORE.trials.values())[offset:offset + limit])
    monkeypatch.setattr(grouping_routes, "grouping", grouping_service)
    return STORE


def _open_trial(client):
    response = client.post("/api/grouping-trials", json={"dataset_id": str(STORE.dataset_id)})
    assert response.status_code == 201, response.text
    return response.json()


def test_open_trial_and_read_back(client, wired):
    body = _open_trial(client)
    assert body["state"] == "open"
    assert body["winner_arm"] in ("a", "b")
    detail = client.get(f"/api/grouping-trials/{body['id']}").json()
    roles = {item["role"] for item in detail["partitions"]}
    assert roles == {"fit", "holdout", "reserve"} or roles == {"fit", "holdout"}
    assert detail["arm_results"]["a"]["xi"] != detail["arm_results"]["b"]["xi"]
    # 两套参数共用同一份拟合样与盲留样。
    for arm in detail["arm_results"].values():
        assert arm["diagnostics"]["fit_rows"] == detail["arm_results"]["a"]["diagnostics"]["fit_rows"]


def test_identical_parameters_rejected(client, wired):
    response = client.post(
        "/api/grouping-trials",
        json={"dataset_id": str(STORE.dataset_id), "xi_a": 0.07, "xi_b": 0.07},
    )
    assert response.status_code == 422


def test_inspection_requires_holdout_and_blocks_duplicates(client, wired):
    trial = _open_trial(client)  # analyst 开试算
    ACTIVE_USER["value"] = REVIEWER  # reviewer 在工位逐张查样
    detail = client.get(f"/api/grouping-trials/{trial['id']}").json()
    holdout_id = next(p["observation_id"] for p in detail["partitions"] if p["role"] == "holdout")
    fit_id = next(p["observation_id"] for p in detail["partitions"] if p["role"] == "fit")

    bad = client.put(
        f"/api/grouping-trials/{trial['id']}/inspections",
        json={"observation_id": fit_id, "verdict": "pass", "note": "fit samples are blind-free"},
    )
    assert bad.status_code == 422

    ok = client.put(
        f"/api/grouping-trials/{trial['id']}/inspections",
        json={"observation_id": holdout_id, "verdict": "fail", "note": "edge offset beyond tolerance"},
    )
    assert ok.status_code == 201
    assert ok.json()["verdict"] == "fail"

    duplicate = client.put(
        f"/api/grouping-trials/{trial['id']}/inspections",
        json={"observation_id": holdout_id, "verdict": "pass", "note": "second look"},
    )
    assert duplicate.status_code == 409


def test_finalize_without_inspection_keeps_results(client, wired):
    trial = _open_trial(client)
    ACTIVE_USER["value"] = REVIEWER
    response = client.post(f"/api/grouping-trials/{trial['id']}/finalize")
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "finalized"
    assert body["finalized_inspected"] == []
    assert body["backfill_swaps"] == {}

    # 已定案后查样被拒绝，成绩按原单回读。
    detail = client.get(f"/api/grouping-trials/{trial['id']}").json()
    holdout_id = next(p["observation_id"] for p in detail["partitions"] if p["role"] == "holdout")
    blocked = client.put(
        f"/api/grouping-trials/{trial['id']}/inspections",
        json={"observation_id": holdout_id, "verdict": "pass", "note": "too late"},
    )
    assert blocked.status_code == 409
    again = client.post(f"/api/grouping-trials/{trial['id']}/finalize")
    assert again.status_code == 409


def test_finalize_waits_when_backfill_cannot_cover(client, wired):
    # 演示批次只有 fit/holdout、没有 reserve：查到留样即补不齐，必须等待。
    trial = _open_trial(client)
    ACTIVE_USER["value"] = REVIEWER
    detail = client.get(f"/api/grouping-trials/{trial['id']}").json()
    holdout_id = next(p["observation_id"] for p in detail["partitions"] if p["role"] == "holdout")
    client.put(
        f"/api/grouping-trials/{trial['id']}/inspections",
        json={"observation_id": holdout_id, "verdict": "pass", "note": "workstation verdict seen"},
    )
    response = client.post(f"/api/grouping-trials/{trial['id']}/finalize")
    assert response.status_code == 409
    assert response.json()["code"] == "backfill_unavailable"
    state = client.get(f"/api/grouping-trials/{trial['id']}").json()
    assert state["state"] == "awaiting_backfill"
    assert holdout_id in state["backfill_shortage"]


def test_reader_cannot_open_or_finalize(client, wired):
    ACTIVE_USER["value"] = READER
    response = client.post("/api/grouping-trials", json={"dataset_id": str(STORE.dataset_id)})
    assert response.status_code == 403
