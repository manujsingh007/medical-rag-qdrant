"""Answer generation with grounded, numbered citations."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from medrag.store import SearchHit

SYSTEM_PROMPT = """\
You are a careful medical information assistant for the general public.
Answer the question using ONLY the numbered sources you are given.
Rules:
- Cite every factual sentence with the source number in square brackets, e.g. [1] or [2][3].
- If the sources do not contain the answer, say that you could not find it in MedlinePlus
  and do not guess.
- Do not diagnose, do not recommend doses, and remind the reader to talk to a doctor
  or other health professional when it matters.
- Keep the answer under 200 words and write in plain language.
"""

NO_CONTEXT_ANSWER = (
    "I could not find information about this in the indexed MedlinePlus topics. "
    "Please ask a doctor or other health professional."
)

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def build_prompt(question: str, hits: Sequence[SearchHit]) -> str:
    sources = "\n\n".join(
        f"[{i}] {hit.chunk.header} ({hit.chunk.url})\n{hit.chunk.text}"
        for i, hit in enumerate(hits, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question.strip()}\n\nAnswer:"


def cited_sources(answer: str, n_sources: int) -> list[int]:
    """Source numbers (1-based) cited in the answer, ignoring numbers that don't exist."""
    cited = set()
    for group in _CITATION_RE.findall(answer):
        for number in group.split(","):
            n = int(number)
            if 1 <= n <= n_sources:
                cited.add(n)
    return sorted(cited)


class Generator(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> str: ...


class GeminiGenerator:
    def __init__(
        self, api_key: str, model: str = "gemini-3.5-flash-lite", temperature: float = 0.2
    ):
        from google import genai

        self.name = model
        self._client = genai.Client(api_key=api_key)
        self._temperature = temperature

    def generate(self, system: str, prompt: str) -> str:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self.name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=self._temperature
            ),
        )
        return (response.text or "").strip()
