"""Structural topic labels and evidence-backed assessment candidates."""
import re
from .retrieval import tokens


def is_bibliography(text):
    citations = len(re.findall(r"\[\s*\d+\s*\]", text))
    years = len(re.findall(r"\b(?:19|20)\d{2}\b", text))
    initials = len(re.findall(r"\b[A-Z]\.\s*[A-Z][A-Za-z]+", text))
    markers = len(re.findall(r"\b(?:doi|isbn|arxiv|proceedings|journal|conference)\b|\b(?:vol|pp)\.", text, re.I))
    return bool(re.fullmatch(r"\W*(?:references|bibliography)\W*", text, re.I)) or (citations >= 2 and (years >= 2 or initials >= 2 or markers >= 2)) or (initials >= 2 and years >= 1 and markers >= 1)


def meaningful_name(name):
    return any(any(c.isalpha() for c in term) and (len(term) >= 2 or term in {"c", "r"}) for term in tokens(name))


def topic_label(text, fallback="Source material"):
    if is_bibliography(text):
        return "References"
    text = re.sub(r"^\s*(?:(?:\d+(?:\.\d+)*|[A-Z])[.)]\s+)+", "", text)
    text = text.lstrip(" .!?;:–—-\t\n")
    # A period in an initial or abbreviation is not enough to define a topic.
    pieces = re.split(r"(?<=[.!?])\s+", text)
    phrase = ""
    for piece in pieces:
        phrase = (phrase + " " + piece).strip()
        if len(tokens(phrase)) >= 3:
            break
    words = phrase.split()
    label = " ".join(words[:12]).strip(" .!?;:")
    if len(label) > 100:
        label = label[:100].rsplit(" ", 1)[0]
    return label if meaningful_name(label) else fallback


def assessment_catalog(documents, subject):
    """Reconcile old structural labels at read time; never rewrite original sources."""
    catalog = {}
    subject_terms = set(tokens(subject))
    for document in documents:
        sources = {s["source_id"]:s for s in document["sources"]}
        whole_subject = bool(subject_terms & set(tokens(document["subject"])))
        for topic in document["topics"]:
            refs = list(dict.fromkeys(r for c in topic["concepts"] for r in c["source_refs"]))
            if not refs:
                refs = list(dict.fromkeys(r for c in document["chunks"] if c["topic_id"] == topic["topic_id"] for r in c["source_refs"]))
            usable = [sources[r] for r in refs if r in sources and len(sources[r]["text"].split()) >= 6 and not is_bibliography(sources[r]["text"])]
            if not usable:
                continue
            content = " ".join(s["text"] for s in usable)
            if not whole_subject and not subject_terms & set(tokens(topic["name"] + " " + content)):
                continue
            structural = document.get("metadata", {}).get("normalization", "structural") == "structural"
            name = topic["name"].strip() if not structural and meaningful_name(topic["name"]) else topic_label(content)
            catalog.setdefault(name, set()).update(s["source_id"] for s in usable)
            # Multiple facts in one paragraph can support distinct source exercises.
            # This also avoids treating a whole PDF block as a single learning topic.
            for source in usable if structural else []:
                for sentence in re.split(r"(?<=[.!?])\s+", source["text"]):
                    if len(sentence.split()) < 6 or not meaningful_name(sentence) or is_bibliography(sentence):
                        continue
                    if not whole_subject and not subject_terms & set(tokens(sentence)):
                        continue
                    label = topic_label(sentence)
                    catalog.setdefault(label, set()).add(source["source_id"])
    return {name:sorted(refs) for name, refs in catalog.items() if meaningful_name(name) and name.lower() not in {"references", "bibliography"}}
