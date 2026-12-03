-- Answers from one LLM must not be served after switching to another (e.g. fake -> real).
-- Existing rows have no known model, so drop them: it is only a cache.
TRUNCATE semantic_cache;
ALTER TABLE semantic_cache ADD COLUMN model TEXT NOT NULL;
