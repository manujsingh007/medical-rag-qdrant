"""Download and parse the MedlinePlus health topic XML.

MedlinePlus publishes the full set of health topics as one XML file
(``mplus_topics_YYYY-MM-DD.xml``) on https://medlineplus.gov/xml.html.
Each ``<health-topic>`` has a title, URL, language and a ``<full-summary>``
written in HTML. We keep the English topics and turn the summary into plain text.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import httpx

XML_INDEX_URL = "https://medlineplus.gov/xml.html"
XML_BASE_URL = "https://medlineplus.gov/xml/"
_TOPICS_FILE_RE = re.compile(r"mplus_topics_(\d{4}-\d{2}-\d{2})\.xml")


@dataclass(frozen=True)
class HealthTopic:
    id: str
    title: str
    url: str
    summary: str
    also_called: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    mesh_terms: tuple[str, ...] = ()
    date_created: str = ""


# ---------------------------------------------------------------- download


def latest_topics_filename(index_html: str) -> str:
    """Pick the newest ``mplus_topics_<date>.xml`` linked from the XML index page."""
    dates = set(_TOPICS_FILE_RE.findall(index_html))
    if not dates:
        raise ValueError("No mplus_topics_<date>.xml link found on the MedlinePlus XML page")
    return f"mplus_topics_{max(dates)}.xml"


def download_latest(dest_dir: Path, client: httpx.Client | None = None) -> Path:
    """Download the newest health topic XML into ``dest_dir`` (skipped if already there)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    try:
        index = client.get(XML_INDEX_URL)
        index.raise_for_status()
        filename = latest_topics_filename(index.text)
        target = dest_dir / filename
        if target.exists() and target.stat().st_size > 0:
            return target
        tmp = target.with_suffix(".part")
        with client.stream("GET", XML_BASE_URL + filename) as response:
            response.raise_for_status()
            with tmp.open("wb") as fh:
                for block in response.iter_bytes():
                    fh.write(block)
        tmp.replace(target)
        return target
    finally:
        if own_client:
            client.close()


# ---------------------------------------------------------------- HTML -> text

_BLOCK_TAGS = {
    "p",
    "div",
    "ul",
    "ol",
    "li",
    "br",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "tr",
}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n\n")
        if tag == "li":
            self.parts.append("- ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_to_text(html: str) -> str:
    """Strip tags and return paragraphs separated by a blank line."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    raw = "".join(parser.parts)
    paragraphs = []
    for block in re.split(r"\n\s*\n", raw):
        line = re.sub(r"\s+", " ", block).strip()
        if line and line != "-":
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


# ---------------------------------------------------------------- XML parsing


def _inner_markup(elem: ET.Element) -> str:
    """Return the element's content as markup.

    Works whether the summary HTML is escaped (``&lt;p&gt;``, arrives as text) or
    embedded as real child elements.
    """
    return (elem.text or "") + "".join(ET.tostring(child, encoding="unicode") for child in elem)


def _texts(topic: ET.Element, tag: str) -> tuple[str, ...]:
    return tuple(t for e in topic.findall(tag) if (t := (e.text or "").strip()))


def parse_topic(elem: ET.Element) -> HealthTopic | None:
    summary_elem = elem.find("full-summary")
    summary = html_to_text(_inner_markup(summary_elem)) if summary_elem is not None else ""
    title = (elem.get("title") or "").strip()
    if not summary or not title:
        return None
    return HealthTopic(
        id=elem.get("id", ""),
        title=title,
        url=elem.get("url", ""),
        summary=summary,
        also_called=_texts(elem, "also-called"),
        groups=_texts(elem, "group"),
        mesh_terms=_texts(elem, "mesh-heading/descriptor"),
        date_created=elem.get("date-created", ""),
    )


def parse_topics(path: Path, language: str = "English") -> list[HealthTopic]:
    """Parse all topics in ``language`` from a MedlinePlus health topic XML file."""
    topics: list[HealthTopic] = []
    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag != "health-topic":
            continue
        if elem.get("language", "English") == language and (topic := parse_topic(elem)):
            topics.append(topic)
        elem.clear()
    return topics
