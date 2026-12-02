from uuid import uuid4


def record(conn, trial_id, observation_id, inspector_id, verdict, note):
    inspection_id = uuid4()
    conn.execute(
        """INSERT INTO sample_inspections(id,trial_id,observation_id,inspector_id,verdict,note)
        VALUES (%s,%s,%s,%s,%s,%s)
        ON CONFLICT (trial_id, observation_id) DO NOTHING RETURNING id""",
        (inspection_id, trial_id, observation_id, inspector_id, verdict, note),
    )
    return inspection_id


def list_for_trial(conn, trial_id):
    return conn.execute(
        """SELECT s.observation_id, s.verdict, s.note, s.created_at, u.username AS inspector
        FROM sample_inspections s JOIN users u ON u.id=s.inspector_id
        WHERE s.trial_id=%s ORDER BY s.created_at, s.observation_id""",
        (trial_id,),
    ).fetchall()


def inspected_ids(conn, trial_id, lock=False):
    clause = " FOR UPDATE" if lock else ""
    rows = conn.execute(
        f"SELECT observation_id FROM sample_inspections WHERE trial_id=%s{clause}",
        (trial_id,),
    ).fetchall()
    return {row["observation_id"] for row in rows}


def exists(conn, trial_id, observation_id):
    return conn.execute(
        "SELECT 1 FROM sample_inspections WHERE trial_id=%s AND observation_id=%s",
        (trial_id, observation_id),
    ).fetchone() is not None
