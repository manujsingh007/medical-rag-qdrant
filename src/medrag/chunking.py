"""Split topic summaries into retrieval chunks.

Strategy (see docs/adr/0001-chunking.md):
* keep paragraphs together and pack them up to ``max_words``;
* split a paragraph only if it is longer than ``max_words`` (sliding window with overlap);
* carry a short previous paragraph into the next chunk for context;
* prefix every chunk with its topic title and synonyms before embedding, so that a
  chunk like "Treatment includes rest and fluids" still knows which disease it is about.
"""

from __future__ import annotations

from dataclasses import dataclass

from medrag.medlineplus import HealthTopic


@dataclass(frozen=True)
class Chunk:
    id: str
    topic_id: str
    title: str
    url: str
    text: str
    position: int
    also_called: tuple[str, ...] = ()

    @property
    def header(self) -> str:
        if self.also_called:
            return f"{self.title} (also called: {', '.join(self.also_called)})"
        return self.title

    def embedding_text(self) -> str:
        return f"{self.header}\n{self.text}"


def _word_windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    step = max(size - overlap, 1)
    windows = []
    for start in range(0, len(words), step):
        windows.append(words[start : start + size])
        if start + size >= len(words):
            break
    return windows


def split_text(text: str, max_words: int = 180, overlap_words: int = 40) -> list[str]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    units: list[str] = []
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        words = paragraph.split()
        if len(words) <= max_words:
            units.append(paragraph)
        else:
            units.extend(" ".join(w) for w in _word_windows(words, max_words, overlap_words))

    chunks: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        n = len(unit.split())
        if current and current_len + n > max_words:
            chunks.append(current)
            previous = current[-1]
            prev_len = len(previous.split())
            # carry a short previous paragraph over as context
            if prev_len <= overlap_words and prev_len + n <= max_words:
                current, current_len = [previous], prev_len
            else:
                current, current_len = [], 0
        current.append(unit)
        current_len += n
    if current:
        chunks.append(current)
    return ["\n\n".join(c) for c in chunks]


def chunk_topic(topic: HealthTopic, max_words: int = 180, overlap_words: int = 40) -> list[Chunk]:
    return [
        Chunk(
            id=f"{topic.id}-{i}",
            topic_id=topic.id,
            title=topic.title,
            url=topic.url,
            text=text,
            position=i,
            also_called=topic.also_called,
        )
        for i, text in enumerate(split_text(topic.summary, max_words, overlap_words))
    ]


def chunk_topics(
    topics: list[HealthTopic], max_words: int = 180, overlap_words: int = 40
) -> list[Chunk]:
    return [c for t in topics for c in chunk_topic(t, max_words, overlap_words)]
