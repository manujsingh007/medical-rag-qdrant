import pytest

from medrag.chunking import chunk_topic, split_text
from medrag.medlineplus import HealthTopic


def _paragraph(n_words: int, word: str = "word") -> str:
    return " ".join(f"{word}{i}" for i in range(n_words))


def test_short_text_is_one_chunk():
    assert split_text("one two three\n\nfour five") == ["one two three\n\nfour five"]


def test_chunks_never_exceed_max_words():
    text = "\n\n".join(_paragraph(n) for n in (50, 120, 30, 400, 10))
    for chunk in split_text(text, max_words=100, overlap_words=20):
        assert len(chunk.split()) <= 100


def test_long_paragraph_windows_overlap():
    chunks = split_text(_paragraph(250), max_words=100, overlap_words=20)
    assert len(chunks) == 3
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunks[-1].split()[-1] == "word249"


def test_short_previous_paragraph_is_carried_as_context():
    text = "\n\n".join([_paragraph(90, "a"), _paragraph(10, "b"), _paragraph(80, "c")])
    chunks = split_text(text, max_words=100, overlap_words=20)
    assert len(chunks) == 2
    assert chunks[1].startswith("b0")  # the 10-word paragraph appears in both chunks


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("x", max_words=10, overlap_words=10)


def test_chunk_ids_and_header():
    topic = HealthTopic(
        id="104",
        title="Kidney Stones",
        url="https://medlineplus.gov/kidneystones.html",
        summary="Para one.\n\nPara two.",
        also_called=("Renal calculi",),
    )
    [chunk] = chunk_topic(topic)
    assert chunk.id == "104-0"
    assert chunk.embedding_text().startswith("Kidney Stones (also called: Renal calculi)\n")
