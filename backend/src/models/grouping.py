from uuid import uuid4

from psycopg.types.json import Jsonb


SUMMARY = (
    "id, dataset_id, created_by, state, xi_a, xi_b, checksum, winner_arm, failure, "
    "finalized_by, finalized_at, backfill_swaps, backfill_shortage, created_at"
)


def create(conn, *, dataset_id, actor_id, xi_a, xi_b, checksum, assignments, arm_results, winner_arm):
    trial_id = uuid4()
    conn.execute(
        """INSERT INTO grouping_trials
        (id,dataset_id,created_by,xi_a,xi_b,checksum,assignments,arm_results,winner_arm,state)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'open')""",
        (
            trial_id, dataset_id, actor_id, xi_a, xi_b, checksum, Jsonb(assignments),
            Jsonb(arm_results), winner_arm,
        ),
    )
    return trial_id


def replace_partitions(conn, trial_id, partition_rows):
    conn.execute("DELETE FROM trial_partitions WHERE trial_id=%s", (trial_id,))
    conn.executemany(
        """INSERT INTO trial_partitions(trial_id,observation_id,template_series,role,ordinal)
        VALUES (%s,%s,%s,%s,%s)""",
        [
            (trial_id, row["observation_id"], row["template_series"], row["role"], row["ordinal"])
            for row in partition_rows
        ],
    )


def insert_partitions(conn, trial_id, partition_rows):
    conn.executemany(
        """INSERT INTO trial_partitions(trial_id,observation_id,template_series,role,ordinal)
        VALUES (%s,%s,%s,%s,%s)""",
        [
            (trial_id, row["observation_id"], row["template_series"], row["role"], row["ordinal"])
            for row in partition_rows
        ],
    )


def retrieve(conn, trial_id, lock=False):
    statement = "SELECT * FROM grouping_trials WHERE id=%s" + (" FOR UPDATE" if lock else "")
    return conn.execute(statement, (trial_id,)).fetchone()


def list_for_dataset(conn, dataset_id, limit, offset):
    return conn.execute(
        f"SELECT {SUMMARY} FROM grouping_trials WHERE dataset_id=%s "
        "ORDER BY created_at DESC,id DESC LIMIT %s OFFSET %s",
        (dataset_id, limit, offset),
    ).fetchall()


def list_recent(conn, limit, offset):
    return conn.execute(
        f"SELECT {SUMMARY} FROM grouping_trials ORDER BY created_at DESC,id DESC LIMIT %s OFFSET %s",
        (limit, offset),
    ).fetchall()


def partitions(conn, trial_id, role=None):
    if role is None:
        return conn.execute(
            "SELECT observation_id,template_series,role,ordinal FROM trial_partitions "
            "WHERE trial_id=%s ORDER BY ordinal",
            (trial_id,),
        ).fetchall()
    return conn.execute(
        "SELECT observation_id,template_series,role,ordinal FROM trial_partitions "
        "WHERE trial_id=%s AND role=%s ORDER BY ordinal",
        (trial_id, role),
    ).fetchall()


def mark_awaiting(conn, trial_id, swaps, shortage):
    conn.execute(
        "UPDATE grouping_trials SET state='awaiting_backfill', backfill_swaps=%s, backfill_shortage=%s WHERE id=%s",
        (Jsonb(swaps), Jsonb(shortage), trial_id),
    )


def finalize(conn, trial_id, actor_id, inspected, swaps, assignments, arm_results, winner_arm):
    conn.execute(
        """UPDATE grouping_trials SET state='finalized', finalized_by=%s, finalized_at=now(),
        finalized_inspected=%s, backfill_swaps=%s, backfill_shortage='[]'::jsonb,
        assignments=%s, arm_results=%s, winner_arm=%s, failure=NULL WHERE id=%s""",
        (
            actor_id, Jsonb(sorted(inspected)), Jsonb(swaps), Jsonb(assignments),
            Jsonb(arm_results), winner_arm, trial_id,
        ),
    )


def mark_failed(conn, trial_id, failure):
    conn.execute(
        "UPDATE grouping_trials SET state='failed', failure=%s WHERE id=%s",
        (failure[:300], trial_id),
    )
