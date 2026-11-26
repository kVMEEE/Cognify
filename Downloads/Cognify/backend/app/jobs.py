"""Small local executor with durable progress metadata and explicit restart handling."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context,ContextVar
from datetime import datetime,timezone
from threading import RLock
from . import store
from .schemas import uid

POOL=ThreadPoolExecutor(max_workers=2,thread_name_prefix="cognify-job")
ACTIVE=set()
LOCK=RLock()
CURRENT_JOB=ContextVar("current_job",default=None)


def now():
    return datetime.now(timezone.utc).isoformat()


def update(job_id,owner,**changes):
    with LOCK:
        job=store.get(job_id,owner,"job")
        if job:
            job.update(changes)
            job["updated_at"]=now()
            store.put(job_id,"job",owner,job["knowledge_base_id"],job)


def submit(owner,kb,operation,arguments,fn,job_id=None):
    with LOCK:
        if job_id and job_id in ACTIVE:
            return store.get(job_id,owner,"job")
        job_id=job_id or uid("run")
        previous=store.get(job_id,owner,"job")
        job={"run_id":job_id,"knowledge_base_id":kb,"operation":operation,"arguments":arguments,"request_id":previous["request_id"] if previous else uid("request"),"status":"queued","stage":"queued","created_at":previous["created_at"] if previous else now(),"updated_at":now(),"result":None,"error":None}
        store.put(job_id,"job",owner,kb,job)
        ACTIVE.add(job_id)
    def work():
        token=CURRENT_JOB.set(job_id)
        update(job_id,owner,status="running",stage="starting")
        try:
            result=fn(job)
            status="failed" if result.get("status") in {"validation_failed","error"} else "completed"
            update(job_id,owner,status=status,stage="finished",result=result)
        except Exception as error:
            import logging
            logging.getLogger(__name__).exception("Background operation failed")
            # Provider exceptions may include request bodies or credentials; never expose them.
            from .intelligence import IntelligenceUnavailable,ModelCallFailed
            public=str(error) if isinstance(error,(ValueError,IntelligenceUnavailable,ModelCallFailed)) else "Processing failed. Check provider access, limits and server logs, then resume this run."
            update(job_id,owner,status="failed",stage="failed",error=public)
        finally:
            CURRENT_JOB.reset(token)
            with LOCK:
                ACTIVE.discard(job_id)
    POOL.submit(copy_context().run,work)
    return job


def recover_interrupted(owner):
    for job in store.listing("job",owner):
        if job["status"] in {"queued","running"} and job["run_id"] not in ACTIVE:
            update(job["run_id"],owner,status="interrupted",stage="interrupted",error="Server restarted. Resume to continue from the saved checkpoint.")
