import pytest

from app.ingest.chunking import chunk_pages, normalize, window


def words(n):
    return [f"w{i}" for i in range(n)]


def test_window_exact_fit_is_one_chunk():
    assert window(words(10), 10, 2) == [words(10)]


def test_window_overlap_and_no_tail_duplicate():
    out = window(words(12), 5, 2)  # step 3: [0-4] [3-7] [6-10] [9-11]
    assert [c[0] for c in out] == ["w0", "w3", "w6", "w9"]
    assert out[-1] == ["w9", "w10", "w11"]
    assert out[0][-2:] == out[1][:2]  # overlap of 2 words


def test_window_stops_when_window_reaches_end():
    # 8 words, size 5, overlap 2 -> [0-4], [3-7]; NOT a third chunk [6-7] (subset of the 2nd)
    assert len(window(words(8), 5, 2)) == 2


def test_window_every_word_covered():
    ws = words(101)
    covered = {w for c in window(ws, 17, 4) for w in c}
    assert covered == set(ws)


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, 5), (5, 7), (5, -1)])
def test_window_rejects_bad_params(size, overlap):
    with pytest.raises(ValueError):
        window(words(10), size, overlap)


def test_empty_input():
    assert window([], 5, 1) == []
    assert chunk_pages([]) == []


def test_chunks_never_cross_pages_and_keep_page_numbers():
    pages = [" ".join(words(7)), "", "   ", " ".join(f"p4w{i}" for i in range(3))]
    chunks = chunk_pages(pages, size=5, overlap=1)
    assert [c.page for c in chunks] == [1, 1, 4]  # blank pages 2,3 produce nothing but keep numbering
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert all("p4" not in c.text for c in chunks if c.page == 1)


def test_normalize_strips_nul_and_control_chars():
    assert normalize("block\x00chain\x07 ledger") == "block chain ledger"


def test_normalize_joins_hyphenated_line_breaks_and_whitespace():
    assert normalize("regu-\nlation  of\n\n exams\t") == "regulation of exams"
