import pytest
from app import store
from app.config import settings
from app.security import principal
from app.retrieval import tokens, evidence_for_sources
from app.topics import is_bibliography, topic_label
from app import workflows

REFERENCES = '[38] A. BELFKI, and P. CLOSAS, "GNSS spoofing," IEEE conference, 2023. [39] M. Kato, T. Abe, and T. Suganuma, "Radio frequency," Journal of Networks, vol. 2, pp. 12, 2024.'


def test_labels_do_not_stop_at_initials_or_leading_punctuation():
    assert topic_label(". The intersection of these spheres defines the feasible region for the true position.").startswith("The intersection")
    assert topic_label("A. Consensus protocols coordinate agreement between distributed nodes.").startswith("Consensus protocols")
    assert is_bibliography(REFERENCES) and topic_label(REFERENCES) == "References"


def test_legacy_bad_topics_are_repaired_without_reupload(client, kb):
    material = '. Consensus protocols coordinate agreement between distributed nodes. A majority vote helps nodes select a consistent leader.\n\n' + REFERENCES
    response = client.post(f"/api/knowledge-bases/{kb}/documents",files={"file":("consensus.txt",material.encode())})
    assert response.status_code == 201
    document = response.json()
    education = document["sources"][0]["source_id"]
    bibliography = document["sources"][1]["source_id"]
    # Reproduce canonical metadata saved by the old period-splitting parser.
    document["topics"][0]["name"] = ""
    document["topics"][1]["name"] = "A"
    owner = principal(settings.api_key)
    store.put(document["document_id"],"document",owner,kb,document)
    result = client.post(f"/api/knowledge-bases/{kb}/assessments",json={"subject":"Consensus","question_count":3,"total_marks":12}).json()
    assert result["status"] == "assessment_created", result
    questions = result["assessment"]["questions"]
    assert len(questions) == 3 and sum(q["marks"] for q in questions) == 12
    assert all(tokens(q["topic"]) and q["topic"] not in {"A","References"} for q in questions)
    assert all(q["source_refs"] == [education] and bibliography not in q["source_refs"] for q in questions)
    assert all("BELFKI" not in q["answer"] for q in questions)


def test_explicit_stopword_topic_fails_before_generation(client, populated, monkeypatch):
    kb, _ = populated
    def unexpected(*args):
        raise AssertionError("Invalid topic should never enter generation retries")
    monkeypatch.setattr(workflows,"generate_question",unexpected)
    result = client.post(f"/api/knowledge-bases/{kb}/assessments",json={"subject":"DNS","question_count":1,"total_marks":2,"topics":["A"]})
    assert result.status_code == 422 and "not meaningful" in result.json()["detail"]


def test_explicit_absent_topic_fails_before_generation(client, populated):
    kb, _ = populated
    result = client.post(f"/api/knowledge-bases/{kb}/assessments",json={"subject":"DNS","question_count":1,"total_marks":2,"topics":["Quantum entanglement"]})
    assert result.status_code == 422 and "No educational source evidence" in result.json()["detail"]


def test_source_resolution_respects_knowledge_base_and_owner(client, populated, kb):
    existing, document = populated
    owner = principal(settings.api_key)
    refs = [s["source_id"] for s in document["sources"]]
    other_kb = client.post("/api/knowledge-bases",json={"name":"Other"}).json()["knowledge_base_id"]
    assert evidence_for_sources(refs,other_kb,owner) == []
    assert evidence_for_sources(refs,existing,"another-owner") == []
    assert evidence_for_sources(refs,existing,owner)


def test_repeated_question_types_rotate_through_distinct_topic_pairs(client, populated):
    kb, _ = populated
    result = client.post(f"/api/knowledge-bases/{kb}/assessments",json={"subject":"DNS","question_count":6,"total_marks":18,"topics":["DNS","TTL"]}).json()
    assert result["status"] == "assessment_created", result
    questions = result["assessment"]["questions"]
    assert len({(q["topic"],q["type"]) for q in questions}) == 6
