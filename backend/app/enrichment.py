import time
from . import store,jobs
from .schemas import KnowledgeDocument
from .knowledge import semantic_normalize
from .retrieval import index_document,remove_document
from .llm import calls
from .intelligence import require_intelligence
from .config import settings


def pending_documents(kb,owner):
    if settings.offline_mode:
        return []
    return [d["document_id"] for d in store.listing("document",owner,kb) if d["metadata"].get("normalization")!="semantic" or d["metadata"].get("index_profile",{}).get("neural")!=settings.use_neural_retrieval or (settings.use_neural_retrieval and d["metadata"].get("index_profile",{}).get("embedding_model")!=settings.embedding_model)]


def require_knowledge(kb,owner):
    if pending_documents(kb,owner):
        from .intelligence import IntelligenceUnavailable
        raise IntelligenceUnavailable("These materials need semantic enrichment and indexing for the active model profile. Use Enrich knowledge in the Library; existing files do not need to be uploaded again.")


def enrich(kb,owner,job):
    require_intelligence()
    ids=pending_documents(kb,owner)
    token=calls.set([])
    start=time.perf_counter()
    completed=[]
    status="error"
    try:
        for position,document_id in enumerate(ids):
            jobs.update(job["run_id"],owner,stage="semantic extraction",completed_documents=position,total_documents=len(ids),document_id=document_id)
            original=store.get(document_id,owner,"document")
            if not original:
                continue
            document=KnowledgeDocument.model_validate(original)
            normalized=semantic_normalize(document,owner)
            jobs.update(job["run_id"],owner,stage="embedding and indexing")
            index_document(normalized,owner)
            try:
                store.put(document_id,"document",owner,kb,normalized.model_dump())
            except Exception:
                remove_document(normalized.model_dump(),owner)
                raise
            remove_document(original,owner)
            completed.append(document_id)
        status="knowledge_enriched"
        return {"status":status,"document_ids":completed,"request_id":job["request_id"]}
    finally:
        telemetry=calls.get() or []
        trace={"request_id":job["request_id"],"intent":"ENRICH_KNOWLEDGE","status":status,"mode":"llm","latency_ms":round((time.perf_counter()-start)*1000),"calls":telemetry,"nodes":[],"retry_count":0,"input_tokens":sum(c["input_tokens"] for c in telemetry),"output_tokens":sum(c["output_tokens"] for c in telemetry),"cost_usd":sum(c["cost_usd"] or 0 for c in telemetry),"cost_complete":all(c["cost_usd"] is not None for c in telemetry)}
        store.put(job["request_id"],"trace",owner,kb,trace)
        calls.reset(token)
