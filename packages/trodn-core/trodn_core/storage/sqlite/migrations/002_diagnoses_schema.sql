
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

    position INTEGER NOT NULL
        CHECK (position >= 0),

    finding_type TEXT NOT NULL
        CHECK (
            finding_type IN (
                'success',
                'failure',
                'inefficiency',
                'risk'
            )
        ),

    code TEXT NOT NULL
        CHECK (length(trim(code)) > 0),

    description TEXT NOT NULL
        CHECK (length(trim(description)) > 0),

    source TEXT NOT NULL
        CHECK (
            source IN (
                'observed',
                'inferred'
            )
        ),

    confidence REAL NOT NULL
        CHECK (
            confidence >= 0.0
            AND confidence <= 1.0
        ),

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
