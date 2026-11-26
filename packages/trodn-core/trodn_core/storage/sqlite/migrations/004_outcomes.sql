
CREATE TABLE outcomes (
    experience_id TEXT PRIMARY KEY,

    status TEXT NOT NULL,
    summary TEXT,

    evaluated_at TEXT NOT NULL,
    evaluator TEXT,

    evidence_event_ids TEXT NOT NULL DEFAULT '[]',
    metrics TEXT NOT NULL DEFAULT '{}',
    metadata TEXT NOT NULL DEFAULT '{}',

    FOREIGN KEY (experience_id)
        REFERENCES experiences(id)
        ON DELETE RESTRICT
);

CREATE INDEX idx_outcomes_status
    ON outcomes(status);

CREATE INDEX idx_outcomes_evaluated_at
    ON outcomes(evaluated_at);
