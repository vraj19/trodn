
CREATE TABLE procedures (
    id TEXT PRIMARY KEY,

    name TEXT NOT NULL,
    description TEXT NOT NULL,

    origin TEXT NOT NULL,
    current_version INTEGER NOT NULL DEFAULT 0,

    created_at TEXT NOT NULL
);

CREATE TABLE procedure_versions (
    id TEXT PRIMARY KEY,

    procedure_id TEXT NOT NULL,
    version INTEGER NOT NULL,

    status TEXT NOT NULL,
    created_at TEXT NOT NULL,

    applicability TEXT NOT NULL DEFAULT '[]',
    preconditions TEXT NOT NULL DEFAULT '[]',
    expected_outcomes TEXT NOT NULL DEFAULT '[]',

    constraints_json TEXT NOT NULL DEFAULT '[]',
    warnings TEXT NOT NULL DEFAULT '[]',

    source_finding_ids TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}',

    FOREIGN KEY (procedure_id)
        REFERENCES procedures(id)
        ON DELETE RESTRICT,

    UNIQUE (procedure_id, version)
);

CREATE TABLE procedure_steps (
    id TEXT PRIMARY KEY,

    procedure_version_id TEXT NOT NULL,
    position INTEGER NOT NULL,

    instruction TEXT NOT NULL,
    condition TEXT,
    expected_result TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',

    FOREIGN KEY (procedure_version_id)
        REFERENCES procedure_versions(id)
        ON DELETE CASCADE,

    UNIQUE (procedure_version_id, position)
);

CREATE INDEX idx_procedure_versions_procedure_id
    ON procedure_versions(procedure_id);

CREATE INDEX idx_procedure_versions_status
    ON procedure_versions(status);

CREATE INDEX idx_procedure_steps_version_id
    ON procedure_steps(procedure_version_id);
