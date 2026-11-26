CREATE TABLE learning_claims (
    experience_id TEXT PRIMARY KEY,
    learning_cycle_id TEXT NOT NULL,
    claimed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (experience_id)
        REFERENCES experiences(id)
        ON DELETE RESTRICT,

    FOREIGN KEY (learning_cycle_id)
        REFERENCES learning_cycles(id)
        ON DELETE RESTRICT
);

CREATE INDEX idx_learning_claims_cycle_id
    ON learning_claims(learning_cycle_id);