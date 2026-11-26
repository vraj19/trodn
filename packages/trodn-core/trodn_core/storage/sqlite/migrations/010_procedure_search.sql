CREATE VIRTUAL TABLE procedure_search USING fts5(
    procedure_version_id UNINDEXED,
    procedure_id UNINDEXED,
    content,
    tokenize = 'unicode61'
);