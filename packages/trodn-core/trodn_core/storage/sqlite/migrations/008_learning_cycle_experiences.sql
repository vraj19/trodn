CREATE TABLE learning_cycle_experiences (
    learning_cycle_id TEXT NOT NULL,
    experience_id TEXT NOT NULL,

    processing_status TEXT NOT NULL DEFAULT 'discovered'
        CHECK (
            processing_status IN (
                'discovered',
                'processed',
                'skipped',
                'failed'
            )
        ),

    PRIMARY KEY (learning_cycle_id, experience_id),

    FOREIGN KEY (learning_cycle_id)
        REFERENCES learning_cycles(id)
        ON DELETE RESTRICT,

    FOREIGN KEY (experience_id)
        REFERENCES experiences(id)
        ON DELETE RESTRICT
);

CREATE INDEX idx_cycle_experiences_experience_status
    ON learning_cycle_experiences(
        experience_id,
        processing_status
    );