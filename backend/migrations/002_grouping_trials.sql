-- 双参数分群试算：同一批次上比较两套分群参数，共用同一份盲留样。
CREATE TABLE grouping_trials (
    id uuid PRIMARY KEY,
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    created_by uuid NOT NULL REFERENCES users(id),
    state text NOT NULL DEFAULT 'open'
        CHECK (state IN ('open','awaiting_backfill','finalized','failed')),
    xi_a double precision NOT NULL CHECK (xi_a BETWEEN 0.025 AND 0.20),
    xi_b double precision NOT NULL CHECK (xi_b BETWEEN 0.025 AND 0.20),
    checksum char(64) NOT NULL,
    -- 每个观测在本次试算中的角色：fit / holdout / reserve。
    assignments jsonb NOT NULL CHECK (jsonb_typeof(assignments) = 'object'),
    -- 两套参数的成绩与逐张记录，以及择优结果。
    arm_results jsonb,
    winner_arm text CHECK (winner_arm IS NULL OR winner_arm IN ('a','b')),
    failure text,
    finalized_by uuid REFERENCES users(id),
    finalized_at timestamptz,
    -- 定案时刻已被工位查过判定的留样（快照，定案后冻结）。
    finalized_inspected jsonb NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(finalized_inspected) = 'array'),
    backfill_swaps jsonb NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(backfill_swaps) = 'object'),
    backfill_shortage jsonb NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(backfill_shortage) = 'array'),
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (xi_a <> xi_b),
    CHECK ((state='finalized') = (finalized_at IS NOT NULL AND finalized_by IS NOT NULL
        AND arm_results IS NOT NULL AND winner_arm IS NOT NULL)),
    CHECK ((state='failed') = (failure IS NOT NULL))
);

-- 每个观测一行，角色与试算级 assignments 保持一致，便于按角色与系列查询。
CREATE TABLE trial_partitions (
    trial_id uuid NOT NULL REFERENCES grouping_trials(id) ON DELETE CASCADE,
    observation_id text NOT NULL,
    template_series text NOT NULL,
    role text NOT NULL CHECK (role IN ('fit','holdout','reserve')),
    ordinal integer NOT NULL,
    PRIMARY KEY (trial_id, observation_id)
);
CREATE INDEX trial_partitions_role ON trial_partitions (trial_id, role, template_series);

-- 工位对获批逐张判定的查样登记；查样与定案并发，定案以定案事务内查到的为准。
CREATE TABLE sample_inspections (
    id uuid PRIMARY KEY,
    trial_id uuid NOT NULL REFERENCES grouping_trials(id) ON DELETE CASCADE,
    observation_id text NOT NULL,
    inspector_id uuid NOT NULL REFERENCES users(id),
    verdict text NOT NULL CHECK (verdict IN ('pass','fail')),
    note text NOT NULL CHECK (char_length(note) BETWEEN 1 AND 600),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (trial_id, observation_id)
);
CREATE INDEX sample_inspections_trial ON sample_inspections (trial_id, created_at);
CREATE INDEX grouping_trials_dataset ON grouping_trials (dataset_id, created_at DESC);
