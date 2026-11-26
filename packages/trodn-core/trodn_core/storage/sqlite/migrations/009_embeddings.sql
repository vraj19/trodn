CREATE TABLE procedure_embeddings (
    procedure_version_id TEXT PRIMARY KEY,
    vector BLOB NOT NULL,
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (procedure_version_id)
        REFERENCES procedure_versions(id)
        ON DELETE CASCADE
);

CREATE INDEX idx_procedure_embeddings_model
    ON procedure_embeddings(provider, model, model_version);