-- Which PDF the question was limited to ('' = all PDFs). "What is the conclusion?" has a
-- different answer per document, so a cached answer may only be reused in the same scope.
ALTER TABLE semantic_cache ADD COLUMN doc_id TEXT NOT NULL DEFAULT '';
