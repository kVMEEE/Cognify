"""Question-focused extractive answers for operation without a language model."""
import math
import re
from .retrieval import tokens
from .schemas import Answer

QUESTION_WORDS = set("can could would should will you your we our i my me many much define describe meaning meant work works working difference differences compare comparison versus vs between contain contains give details detail information know used use using purpose benefit benefits".split())
CAUSAL = re.compile(r"\b(because|therefore|reduces?|prevents?|allows?|enables?|helps?|ensures?|avoids?)\b|\bso that\b", re.I)
DEFINITION = re.compile(r"\b(is|are|means|refers to|defined as|stands for)\b", re.I)


def stem(word):
    if word.endswith("ility"):
        word = word[:-5] + "le"
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            word = word[:-len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def terms(text):
    return {stem(word) for word in tokens(text) if word not in QUESTION_WORDS}


def excerpt(text, focus, max_words):
    """Return a contiguous source span, with ellipses when a long sentence is cut."""
    words = list(re.finditer(r"\S+", text))
    if len(words) <= max_words:
        return text
    hits = [i for i, word in enumerate(words) if terms(word.group()) & focus]
    start = max(0, (hits[0] if hits else 0) - 12)
    start = min(start, len(words) - max_words)
    end = start + max_words
    return ("…" if start else "") + text[words[start].start():words[end-1].end()] + ("…" if end < len(words) else "")


def extractive_answer(query, evidence, max_words=150):
    focus = terms(query)
    if not focus:
        return Answer(answer="Please ask a specific question about your materials.", source_refs=[], supported=False)
    sources = {s["source_id"]: s for chunk in evidence for s in chunk["sources"]}
    sentences = []
    for source in sources.values():
        # Stored source blocks may contain a whole paragraph or several topics.
        # Split them at answer time, preserving the original source and citation.
        parts = re.split(r"(?<=[.!?])\s+|[\r\n]+", source["text"])
        for position, text in enumerate(parts):
            text = text.strip()
            if len(text.split()) < 3:
                continue
            sentences.append({"text":text, "source_id":source["source_id"], "position":position, "terms":terms(text)})
    if not sentences:
        return Answer(answer="No relevant answer passage was found.", source_refs=[], supported=False)
    weights = {term: math.log(1 + len(sentences) / (1 + sum(term in s["terms"] for s in sentences))) for term in focus}
    why = bool(re.search(r"\b(why|purpose|benefits?)\b", query, re.I))
    comparison = bool(re.search(r"\b(compare|comparison|differences?|versus|vs)\b", query, re.I))
    defining = bool(re.search(r"\b(what (?:is|are)|define|meaning)\b", query, re.I))
    for sentence in sentences:
        sentence["hits"] = focus & sentence["terms"]
        score = sum(weights[t] for t in sentence["hits"])
        score /= max(1, math.sqrt(len(sentence["text"].split()) / 35))
        if sentence["hits"] and defining and DEFINITION.search(sentence["text"]):
            score += 1
        if sentence["hits"] and defining and re.search(r"\([^)]+\)", sentence["text"]):
            score += 1.5
        sentence["score"] = score
    ranked = sorted((s for s in sentences if s["hits"]), key=lambda s:s["score"], reverse=True)
    if not ranked:
        return Answer(answer="No relevant answer passage was found.", source_refs=[], supported=False)
    selected = [ranked[0]]
    covered = set(ranked[0]["hits"])
    # Add complementary facts, rather than repeating every sentence with a keyword.
    for sentence in ranked[1:]:
        if len(selected) == 3:
            break
        if sentence["hits"] - covered and sentence["score"] >= ranked[0]["score"] * (.3 if comparison else .6):
            selected.append(sentence)
            covered.update(sentence["hits"])
    if why:
        # A following causal sentence can explain a term without repeating its name.
        anchor = selected[0]
        nearby = [s for s in sentences if s["source_id"] == anchor["source_id"] and 0 < s["position"]-anchor["position"] <= 3 and CAUSAL.search(s["text"])]
        for sentence in nearby:
            if sentence not in selected and len(selected) < 3:
                selected.append(sentence)
    output, refs, seen, remaining = [], [], set(), max_words
    for sentence in selected:
        normalized = " ".join(sentence["text"].lower().split())
        if normalized in seen or remaining < 10:
            continue
        seen.add(normalized)
        text = excerpt(sentence["text"], focus, min(65, remaining))
        remaining -= len(text.split())
        output.append(f'{text} [{sentence["source_id"]}]')
        if sentence["source_id"] not in refs:
            refs.append(sentence["source_id"])
    return Answer(answer="\n\n".join(output), source_refs=refs, supported=bool(output))
