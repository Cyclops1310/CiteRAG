from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    doc_id: str
    doc_title: str
    page: int
    chunk_index: int
    text: str
    score: float  # meaning depends on the retriever: cosine sim, ts_rank, RRF or reranker score

    def with_score(self, score: float) -> "Hit":
        return replace(self, score=score)


def row_to_hit(row) -> Hit:
    return Hit(chunk_id=row[0], doc_id=row[1], doc_title=row[2], page=row[3], chunk_index=row[4], text=row[5], score=float(row[6]))
