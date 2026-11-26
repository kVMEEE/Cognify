import hashlib
import math
import re
from functools import lru_cache
import numpy as np
from rank_bm25 import BM25Okapi
from .config import settings
from . import store

STOP = set("a an the is are was were what why how does do of to in on for and or explain tell me about please generate questions assessment create answer from this it with".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model,device="cpu",trust_remote_code=False)


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(settings.reranker_model,device="cpu",trust_remote_code=False)


def vectors(texts,query=False):
    if settings.use_neural_retrieval:
        if query and "bge-" in settings.embedding_model.lower():
            texts=["Represent this sentence for searching relevant passages: "+text for text in texts]
        return encoder().encode(texts, normalize_embeddings=True).tolist()
    result = []
    for text in texts:
        v = np.zeros(384)
        for term in tokens(text):
            digest = hashlib.sha256(term.encode()).digest()
            v[int.from_bytes(digest[:4], "big") % 384] += 1 if digest[4] % 2 else -1
        norm = np.linalg.norm(v)
        result.append((v / norm if norm else v).tolist())
    return result


@lru_cache(maxsize=1)
def qdrant():
    from qdrant_client import QdrantClient
    return QdrantClient(url=settings.qdrant_url) if settings.qdrant_url else QdrantClient(path=str(settings.data_dir / "vectors"))


def collection(owner, kb):
    # Independent authorized collection; never accept collection name from clients.
    return "kb_" + hashlib.sha256((owner + kb + settings.embedding_model + str(settings.use_neural_retrieval)).encode()).hexdigest()[:32]


def index_document(document, owner):
    from qdrant_client.models import Distance, VectorParams, PointStruct
    client, name = qdrant(), collection(owner, document.knowledge_base_id)
    embeddings = vectors([c.text for c in document.chunks])
    if not client.collection_exists(name):
        client.create_collection(name, vectors_config=VectorParams(size=len(embeddings[0]), distance=Distance.COSINE))
    client.upsert(name, points=[PointStruct(id=c.chunk_id.removeprefix("chunk_"), vector=v, payload={"chunk_id": c.chunk_id, "document_id": document.document_id}) for c, v in zip(document.chunks, embeddings)])


def remove_document(document, owner):
    from qdrant_client.models import PointIdsList
    name = collection(owner, document["knowledge_base_id"])
    if qdrant().collection_exists(name):
        qdrant().delete(name, PointIdsList(points=[c["chunk_id"].removeprefix("chunk_") for c in document["chunks"]]))


def authorized_chunks(kb, owner):
    documents = store.listing("document", owner, kb)
    chunks = []
    for doc in documents:
        sources = {s["source_id"]: s for s in doc["sources"]}
        for chunk in doc["chunks"]:
            chunks.append({**chunk, "document_id": doc["document_id"], "filename": doc["metadata"]["filename"], "sources": [sources[s] for s in chunk["source_refs"]]})
    return chunks


def evidence_for_sources(source_refs, kb, owner):
    """Resolve only source IDs in the authorized KB, without searching a label."""
    wanted, seen, result = set(source_refs), set(), []
    for chunk in authorized_chunks(kb, owner):
        selected = [s for s in chunk["sources"] if s["source_id"] in wanted and s["source_id"] not in seen]
        if selected:
            refs = [s["source_id"] for s in selected]
            seen.update(refs)
            result.append({**chunk,"sources":selected,"source_refs":refs,"text":"\n\n".join(s["text"] for s in selected)})
    return result


def retrieve(query, kb, owner, limit=None):
    limit=limit or settings.context_chunks
    chunks = authorized_chunks(kb, owner)
    qt = set(tokens(query))
    if not chunks or not qt:
        return []
    corpus = [tokens(c["text"]) or ["empty"] for c in chunks]
    bm25 = BM25Okapi(corpus)
    sparse_scores = bm25.get_scores(list(qt))
    # Positive overlap also handles tiny corpora where BM25's IDF is zero/negative.
    sparse = sorted(range(len(chunks)), key=lambda i: (float(sparse_scores[i]), len(qt & set(corpus[i]))), reverse=True)[:settings.sparse_candidates]
    name = collection(owner, kb)
    dense_ids = []
    if qdrant().collection_exists(name):
        hits = qdrant().query_points(name, query=vectors([query],query=True)[0], limit=settings.dense_candidates).points
        index = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        dense_ids = [index[h.payload["chunk_id"]] for h in hits if h.payload["chunk_id"] in index]
    fusion = {}
    for ranking in [sparse, dense_ids]:
        for rank, idx in enumerate(ranking, 1):
            fusion[idx] = fusion.get(idx, 0) + 1 / (60 + rank)
    candidates = sorted(fusion, key=fusion.get, reverse=True)
    neural_scores = {}
    if settings.use_neural_retrieval and candidates:
        scores = reranker().predict([(query, chunks[i]["text"]) for i in candidates])
        neural_scores = dict(zip(candidates, map(float, scores)))
        candidates = [i for _, i in sorted(zip(scores, candidates), reverse=True)]
    else:
        candidates.sort(key=lambda i: (len(qt & set(corpus[i])) / math.sqrt(max(1, len(set(corpus[i])))), fusion[i]), reverse=True)
    results = []
    for i in candidates:
        overlap = len(qt & set(corpus[i]))
        # Conservative local gate; model answerability provides a second gate online.
        if overlap == 0 and neural_scores.get(i, -100) < settings.reranker_min_score:
            continue
        results.append({**chunks[i], "score": fusion[i], "term_coverage": overlap / len(qt)})
    return results[:limit]
