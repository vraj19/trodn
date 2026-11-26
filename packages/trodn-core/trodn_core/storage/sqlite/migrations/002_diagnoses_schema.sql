
CREATE TABLE diagnoses (
    id TEXT PRIMARY KEY,
    experience_id TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    evaluator TEXT,
    created_at TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',

    FOREIGN KEY (experience_id)
        REFERENCES experiences(id)
        ON DELETE RESTRICT
);

CREATE INDEX idx_diagnoses_experience_id
    ON diagnoses(experience_id);

CREATE TABLE findings (
    id TEXT PRIMARY KEY,
    diagnosis_id TEXT NOT NULL,
    position INTEGER NOT NULL,

    finding_type TEXT NOT NULL,
    description TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL NOT NULL,
    evidence_event_ids TEXT NOT NULL DEFAULT '[]',

    FOREIGN KEY (diagnosis_id)
        REFERENCES diagnoses(id)
        ON DELETE CASCADE,

    UNIQUE (diagnosis_id, position)
);

CREATE INDEX idx_findings_diagnosis_id
    ON findings(diagnosis_id);

CREATE INDEX idx_findings_type
    ON findings(finding_type);

CREATE INDEX idx_findings_source
    ON findings(source);
