
CREATE TABLE execution_events (
    id TEXT PRIMARY KEY,

    experience_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    sequence_number INTEGER NOT NULL,

    event_type TEXT NOT NULL,
    name TEXT NOT NULL,

    procedure_version_id TEXT,

    occurred_at TEXT NOT NULL,

    input TEXT NOT NULL DEFAULT '{}',
    output TEXT NOT NULL DEFAULT '{}',
    metadata TEXT NOT NULL DEFAULT '{}',

    FOREIGN KEY (experience_id)
        REFERENCES experiences(id)
        ON DELETE RESTRICT,

    UNIQUE (experience_id, sequence_number)
);

CREATE INDEX idx_execution_events_experience_id
    ON execution_events(experience_id);

CREATE INDEX idx_execution_events_event_type
    ON execution_events(event_type);

CREATE INDEX idx_execution_events_occurred_at
    ON execution_events(occurred_at);

CREATE INDEX idx_execution_events_procedure_version
    ON execution_events(procedure_version_id, experience_id);
