CREATE TABLE learning_cycles (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    trigger TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    experience_ids TEXT NOT NULL DEFAULT '[]',
    diagnosis_ids TEXT NOT NULL DEFAULT '[]',
    candidate_procedure_ids TEXT NOT NULL DEFAULT '[]',
    metrics TEXT NOT NULL DEFAULT '{}',
    scope_key TEXT,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX idx_learning_cycles_status
    ON learning_cycles(status);

CREATE INDEX idx_learning_cycles_started_at
    ON learning_cycles(started_at);