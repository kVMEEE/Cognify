import re
from app.answering import extractive_answer


def evidence(text, source_id="src_answer"):
    return [{"sources":[{"source_id":source_id,"text":text}]}]


def test_definition_does_not_return_other_topics_in_the_same_block():
    text = "Machine learning is a method of learning patterns from data. Supervised learning uses labeled examples. DNS translates domain names into IP addresses. Photosynthesis converts sunlight into chemical energy."
    ml = extractive_answer("What is machine learning?", evidence(text))
    dns = extractive_answer("What is DNS?", evidence(text))
    assert ml.supported and dns.supported
    assert "Machine learning is a method" in ml.answer
    assert "DNS" not in ml.answer and "Photosynthesis" not in ml.answer
    assert "DNS translates domain names" in dns.answer
    assert "Machine learning" not in dns.answer and "Photosynthesis" not in dns.answer
    assert ml.answer != dns.answer and text not in ml.answer


def test_why_question_includes_nearby_explanation_without_dumping_block():
    text = "TTL controls DNS cache duration. A TTL value can be 300 seconds. Caching reduces repeated queries. Photosynthesis converts light into energy."
    result = extractive_answer("Why does DNS use TTL?", evidence(text))
    assert result.supported and "Caching reduces repeated queries." in result.answer
    assert "300 seconds" not in result.answer and "Photosynthesis" not in result.answer


def test_long_sentence_is_bounded_and_remains_an_exact_source_span():
    text = "Background " * 90 + "DNS translates domain names to IP addresses " + "additional content " * 180 + "."
    result = extractive_answer("What is DNS?", evidence(text))
    assert result.supported and len(result.answer.split()) <= 151
    quote = re.sub(r"\s*\[src_answer\]", "", result.answer).strip("…")
    assert quote in text and "DNS" in quote
    assert len(result.answer) < len(text) / 2


def test_duplicate_quotes_are_not_repeated_across_sources():
    text = "DNS translates domain names into IP addresses."
    result = extractive_answer("What is DNS?", evidence(text,"src_a") + evidence(text,"src_b"))
    assert result.answer.count(text) == 1 and len(result.source_refs) == 1


def test_no_matching_sentence_abstains():
    result = extractive_answer("Explain quantum entanglement", evidence("DNS translates domain names into IP addresses."))
    assert not result.supported and result.source_refs == []


def test_existing_ingested_block_produces_question_specific_answers(client, kb):
    text = "Machine learning is a method of learning patterns from data. DNS translates domain names into IP addresses. " + "Photosynthesis converts sunlight into chemical energy. " * 25
    uploaded = client.post(f"/api/knowledge-bases/{kb}/documents",files={"file":("mixed.txt",text.encode())})
    assert uploaded.status_code == 201
    source_ids = {s["source_id"] for s in uploaded.json()["sources"]}
    for query, expected, unrelated in [("What is machine learning?","Machine learning is a method","DNS"),("What is DNS?","DNS translates","Machine learning")]:
        result = client.post(f"/api/knowledge-bases/{kb}/query",json={"query":query}).json()
        assert result["status"] == "answered", result
        assert expected in result["answer"] and unrelated not in result["answer"]
        assert "Photosynthesis" not in result["answer"] and len(result["answer"].split()) < 50
        assert result["sources"] and {s["source_id"] for s in result["sources"]} <= source_ids
