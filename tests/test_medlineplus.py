import pytest

from medrag.medlineplus import html_to_text, latest_topics_filename


def test_parses_only_english_topics_with_summary(topics):
    titles = [t.title for t in topics]
    assert titles == ["Migraine", "Gout", "Asthma", "Kidney Stones"]


def test_escaped_html_summary_becomes_paragraphs_and_bullets(topics):
    migraine = topics[0]
    assert "<p>" not in migraine.summary
    assert migraine.summary.startswith("A migraine is a type of headache")
    assert "- Stress" in migraine.summary
    assert migraine.also_called == ("Sick headache",)
    assert migraine.mesh_terms == ("Migraine Disorders",)
    assert migraine.groups == ("Brain and Nerves",)


def test_raw_html_summary_is_also_handled(topics):
    gout = topics[1]
    assert gout.summary.split("\n\n") == [
        "Gout is a form of arthritis. Uric acid crystals build up in a joint, often the big "
        "toe, and cause sudden attacks of pain, redness and swelling.",
        "Medicines and changes in diet can help prevent new attacks.",
    ]


def test_html_to_text_collapses_whitespace_and_entities():
    assert html_to_text("<p>Hello   &amp;\n world</p><p></p><p>Bye</p>") == "Hello & world\n\nBye"


def test_latest_topics_filename_picks_newest_date():
    html = (
        '<a href="xml/mplus_topics_2026-12-17.xml">a</a>'
        '<a href="xml/mplus_topics_2026-12-19.xml">b</a>'
        '<a href="xml/mplus_topics_compressed_2026-12-20.zip">zip</a>'
    )
    assert latest_topics_filename(html) == "mplus_topics_2026-12-19.xml"


def test_latest_topics_filename_raises_without_links():
    with pytest.raises(ValueError):
        latest_topics_filename("<html>nothing here</html>")
