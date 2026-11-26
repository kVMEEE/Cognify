from contextlib import asynccontextmanager
from pathlib import Path
import logging
import time
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse,Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from .config import settings
from .schemas import Query, AssessmentConfig, Revision, Slot, uid
from .security import principal, scan
from .ingestion import ingest, EXTENSIONS
from .retrieval import index_document, remove_document
from .workflows import execute
from . import store
from .llm import calls
from .intelligence import IntelligenceUnavailable, ModelCallFailed, ModelConfiguration, readiness, configure, probe, reload_configuration, require_intelligence,available_models
from . import jobs
from .enrichment import enrich,pending_documents


@asynccontextmanager
async def lifespan(app):
    store.initialize()
    yield


app = FastAPI(title="Cognify AI", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", "X-API-Key"])


@app.exception_handler(IntelligenceUnavailable)
async def intelligence_error(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=503,content={"detail":str(exc),"code":"intelligence_setup_required"})


@app.exception_handler(ModelCallFailed)
async def model_error(request,exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=503,content={"detail":str(exc),"code":"model_call_failed"})


@app.get("/api/intelligence")
def intelligence_status(owner=Depends(principal)):
    return readiness()


@app.post("/api/intelligence/configuration")
def intelligence_configuration(body:ModelConfiguration,owner=Depends(principal)):
    return configure(body)


@app.post("/api/intelligence/reload")
def intelligence_reload(owner=Depends(principal)):
    return reload_configuration()


@app.post("/api/intelligence/test")
def intelligence_test(owner=Depends(principal)):
    return probe()


@app.get("/api/intelligence/models")
def intelligence_models(provider:str="gemini",owner=Depends(principal)):
    return available_models(provider)


@app.exception_handler(ValueError)
async def validation_error(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def server_error(request, exc):
    from fastapi.responses import JSONResponse
    logging.getLogger(__name__).exception("Request failed", exc_info=exc)
    return JSONResponse(status_code=503, content={"detail": "Processing failed. Check server logs and configured model/service availability."})


def require_kb(kb, owner):
    result = store.get(kb, owner, "kb")
    if result is None:
        raise HTTPException(404, "Knowledge base not found")
    return result


class KBInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)


@app.get("/api/health")
def health():
    state=readiness()
    return {"status":"ok","mode":"offline" if settings.offline_mode else "setup_required" if state["status"]=="setup_required" else "llm","intelligence_status":state["status"],"neural_retrieval":settings.use_neural_retrieval}


@app.get("/api/capabilities")
def capabilities(owner=Depends(principal)):
    return {"formats": sorted(EXTENSIONS), "max_upload_mb": settings.max_upload_mb, "mode": "offline" if settings.offline_mode else "llm", "ocr": "Tesseract executable required", "retrieval": "BGE hybrid + cross-encoder" if settings.use_neural_retrieval else "BM25 + deterministic hash vectors (offline baseline)"}


@app.post("/api/knowledge-bases", status_code=201)
def create_kb(body: KBInput, owner=Depends(principal)):
    kb = {"knowledge_base_id": uid("kb"), "name": body.name}
    store.put(kb["knowledge_base_id"], "kb", owner, kb["knowledge_base_id"], kb)
    return kb


@app.get("/api/knowledge-bases")
def list_kbs(owner=Depends(principal)):
    return store.listing("kb", owner)


@app.get("/api/knowledge-bases/{kb}/documents")
def documents(kb: str, owner=Depends(principal)):
    require_kb(kb, owner)
    return store.listing("document", owner, kb)


@app.get("/api/knowledge-bases/{kb}/readiness")
def knowledge_readiness(kb:str,owner=Depends(principal)):
    require_kb(kb,owner)
    pending=pending_documents(kb,owner)
    return {"ready":not pending,"pending_document_ids":pending,"intelligence":readiness()}


@app.post("/api/knowledge-bases/{kb}/enrich",status_code=202)
def enrich_knowledge(kb:str,owner=Depends(principal)):
    require_kb(kb,owner)
    require_intelligence()
    return jobs.submit(owner,kb,"enrich",{},lambda job:enrich(kb,owner,job))


@app.post("/api/knowledge-bases/{kb}/runs",status_code=202)
def create_run(kb:str,body:Query,owner=Depends(principal)):
    require_kb(kb,owner)
    scan(body.query)
    require_intelligence()
    arguments=body.model_dump()
    return jobs.submit(owner,kb,"workflow",arguments,lambda job:execute(kb,owner,body.query,body.assessment_config.model_dump() if body.assessment_config else None,assessment_id=body.assessment_id,request_id=job["request_id"]))


@app.get("/api/runs/{run_id}")
def run_status(run_id:str,owner=Depends(principal)):
    jobs.recover_interrupted(owner)
    job=store.get(run_id,owner,"job")
    if not job:
        raise HTTPException(404,"Run not found")
    # The user can inspect their result and progress, not internal credentials/state.
    return job


@app.post("/api/runs/{run_id}/resume",status_code=202)
def resume_run(run_id:str,owner=Depends(principal)):
    job=run_status(run_id,owner)
    if job["status"]=="completed":
        return job
    require_kb(job["knowledge_base_id"],owner)
    require_intelligence()
    kb=job["knowledge_base_id"]
    if job["operation"]=="enrich":
        fn=lambda current:enrich(kb,owner,current)
    else:
        body=Query.model_validate(job["arguments"])
        fn=lambda current:execute(kb,owner,body.query,body.assessment_config.model_dump() if body.assessment_config else None,assessment_id=body.assessment_id,request_id=current["request_id"],resume=True)
    return jobs.submit(owner,kb,job["operation"],job["arguments"],fn,job_id=run_id)


@app.post("/api/knowledge-bases/{kb}/documents", status_code=201)
async def upload(kb: str, file: UploadFile = File(...), owner=Depends(principal)):
    require_kb(kb, owner)
    require_intelligence()
    started, request_id = time.perf_counter(), uid("request")
    telemetry_token = calls.set([])
    status = "error"
    try:
        content = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        document = await run_in_threadpool(ingest, file.filename or "upload", content, kb,owner)
        try:
            await run_in_threadpool(index_document, document, owner)
            store.put(document.document_id, "document", owner, kb, document.model_dump())
        except Exception:
            await run_in_threadpool(remove_document, document.model_dump(), owner)
            (settings.data_dir / "originals" / document.metadata["original_path"]).unlink(missing_ok=True)
            raise
        status = "document_indexed"
        return document
    finally:
        telemetry = calls.get() or []
        trace = {"request_id":request_id, "intent":"INGEST_DOCUMENT", "status":status, "mode":"offline" if settings.offline_mode else "llm", "latency_ms":round((time.perf_counter()-started)*1000), "calls":telemetry, "nodes":[], "retry_count":0, "input_tokens":sum(c["input_tokens"] for c in telemetry), "output_tokens":sum(c["output_tokens"] for c in telemetry), "cost_usd":sum(c["cost_usd"] or 0 for c in telemetry), "cost_complete":all(c["cost_usd"] is not None for c in telemetry)}
        store.put(request_id,"trace",owner,kb,trace)
        calls.reset(telemetry_token)
        await file.close()


@app.get("/api/documents/{doc_id}/original")
def original(doc_id: str, owner=Depends(principal)):
    doc = store.get(doc_id, owner, "document")
    if not doc:
        raise HTTPException(404, "Document not found")
    return FileResponse(settings.data_dir / "originals" / doc["metadata"]["original_path"], filename=doc["metadata"]["filename"], media_type="application/octet-stream")


@app.get("/api/documents/{doc_id}/pages/{page}")
def source_page(doc_id:str,page:int,owner=Depends(principal)):
    document=store.get(doc_id,owner,"document")
    if not document:
        raise HTTPException(404,"Document not found")
    if document["metadata"]["format"]!="pdf":
        raise ValueError("Page preview is available for PDF documents")
    from .ingestion import PDF_WORKER
    path=settings.data_dir/"originals"/document["metadata"]["original_path"]
    def render():
        import pymupdf
        with pymupdf.open(path) as pdf:
            if page<1 or page>len(pdf):
                raise ValueError("Source page is out of range")
            item=pdf[page-1]
            scale=min(1.5,1400/max(item.rect.width,item.rect.height))
            image=item.get_pixmap(matrix=pymupdf.Matrix(scale,scale))
            return image.tobytes("png"),item.rect.width,item.rect.height
    image,width,height=PDF_WORKER.submit(render).result()
    return Response(image,media_type="image/png",headers={"X-Page-Width":str(width),"X-Page-Height":str(height),"Cache-Control":"private, max-age=300"})


@app.get("/api/documents/{doc_id}/visual")
def source_visual(doc_id:str,ref:str,owner=Depends(principal)):
    document=store.get(doc_id,owner,"document")
    if not document:
        raise HTTPException(404,"Document not found")
    allowed={v.get("original_ref") for v in document["visual_elements"]}
    if ref not in allowed:
        raise HTTPException(404,"Visual source not found")
    path=settings.data_dir/ref if ref.startswith("visuals/") else settings.data_dir/"originals"/ref
    root=settings.data_dir.resolve()
    if not path.resolve().is_relative_to(root) or path.suffix.lower() not in {".png",".jpg",".jpeg",".webp"} or not path.is_file():
        raise HTTPException(404,"Visual source not available")
    return FileResponse(path,headers={"Cache-Control":"private, max-age=300"})


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, owner=Depends(principal)):
    doc = store.get(doc_id, owner, "document")
    if not doc:
        raise HTTPException(404, "Document not found")
    remove_document(doc, owner)
    store.delete(doc_id, owner)
    (settings.data_dir / "originals" / doc["metadata"]["original_path"]).unlink(missing_ok=True)


@app.post("/api/knowledge-bases/{kb}/query")
def query(kb: str, body: Query, owner=Depends(principal)):
    require_kb(kb, owner)
    return execute(kb, owner, body.query, body.assessment_config.model_dump() if body.assessment_config else None, assessment_id=body.assessment_id)


@app.post("/api/knowledge-bases/{kb}/assessments")
def generate(kb: str, body: AssessmentConfig, owner=Depends(principal)):
    require_kb(kb, owner)
    scan(body.subject + " " + " ".join(body.topics))
    return execute(kb, owner, f"Generate an assessment about {body.subject}", body.model_dump())


@app.get("/api/knowledge-bases/{kb}/assessments")
def assessments(kb: str, owner=Depends(principal)):
    require_kb(kb, owner)
    return store.listing("assessment", owner, kb)


@app.get("/api/assessments/{assessment_id}")
def assessment(assessment_id: str, owner=Depends(principal)):
    result = store.get(assessment_id, owner, "assessment")
    if not result:
        raise HTTPException(404, "Assessment not found")
    return result


@app.post("/api/assessments/{assessment_id}/revisions")
def revise(assessment_id: str, body: Revision, owner=Depends(principal)):
    old = assessment(assessment_id, owner)
    scan(body.instructions)
    ids = {q["question_id"] for q in old["questions"]}
    if not set(body.question_ids) <= ids:
        raise ValueError("Unknown revision question IDs")
    # A revision creates a new paper, preserving the original for comparison.
    state = {"assessment_id": uid("assessment"), "parent_assessment_id":old["assessment_id"], "config": old["config"], "assessment_plan": [Slot.model_validate(q).model_dump() for q in old["questions"]], "generated_questions": [{**q, "evidence": []} for q in old["questions"]], "evaluation_results": {"failed_question_ids": body.question_ids, "feedback": body.instructions}}
    return execute(old["knowledge_base_id"], owner, body.instructions, revision_state=state)


@app.get("/api/knowledge-bases/{kb}/traces")
def traces(kb: str, owner=Depends(principal)):
    require_kb(kb, owner)
    return store.listing("trace", owner, kb)


@app.get("/api/knowledge-bases/{kb}/metrics")
def measured_metrics(kb:str,owner=Depends(principal)):
    require_kb(kb,owner)
    from .observability import metrics
    return metrics(store.listing("trace",owner,kb))


class Simulation(BaseModel):
    requests: int = Field(default=1000, ge=1, le=100000000)
    advanced_fraction: float = Field(default=.2, ge=0, le=1)
    advanced_cost: float = Field(default=.04, ge=0)
    efficient_cost: float = Field(default=.002, ge=0)
    classification_cost: float = Field(default=.0002, ge=0)


@app.post("/api/cost-simulation")
def simulation(body: Simulation, owner=Depends(principal)):
    fixed = body.requests * body.advanced_cost
    routed = body.requests * (body.advanced_fraction * body.advanced_cost + (1-body.advanced_fraction)*body.efficient_cost + body.classification_cost)
    return {"fixed_cost": fixed, "routed_cost": routed, "savings": fixed-routed, "illustrative": True}
