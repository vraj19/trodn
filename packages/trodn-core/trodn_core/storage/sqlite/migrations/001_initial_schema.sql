
CREATE TABLE experiences (
    id TEXT PRIMARY KEY,

    agent_id TEXT NOT NULL,
    task TEXT NOT NULL,

    parent_experience_id TEXT,
    root_experience_id TEXT NOT NULL,

    task_type TEXT,

    started_at TEXT NOT NULL,
    completed_at TEXT,

    metadata TEXT NOT NULL DEFAULT '{}',

    FOREIGN KEY (parent_experience_id)
        REFERENCES experiences(id)
        ON DELETE RESTRICT
);

CREATE INDEX idx_experiences_agent_id
    ON experiences(agent_id);

CREATE INDEX idx_experiences_parent_id
    ON experiences(parent_experience_id);

CREATE INDEX idx_experiences_root_id
    ON experiences(root_experience_id);

CREATE INDEX idx_experiences_started_at
    ON experiences(started_at);
