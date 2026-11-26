"""Measured local trace summaries and optional content-free Langfuse observations."""
from contextlib import contextmanager
import logging
import statistics
import math
from collections import Counter
from .config import settings


@contextmanager
def observation(name,kind="span"):
    if not settings.langfuse_enabled:
        yield None
        return
    try:
        from langfuse import get_client
        manager=get_client().start_as_current_observation(as_type=kind,name=name)
        span=manager.__enter__()
    except Exception:
        logging.getLogger(__name__).warning("Langfuse observation unavailable; local tracing remains active")
        yield None
        return
    try:
        yield span
    finally:
        manager.__exit__(None,None,None)


def metrics(traces):
    latency=sorted(t["latency_ms"] for t in traces)
    calls=[c for t in traces for c in t.get("calls",[])]
    verified=[t["grounding"] for t in traces if t.get("grounding",{}).get("claim_count")]
    total_claims=sum(g["claim_count"] for g in verified)
    quality=[q for t in traces for q in t.get("evaluation",{}).get("rubric",[])]
    return {"request_count":len(traces),"latency_median_ms":statistics.median(latency) if latency else 0,"latency_p95_ms":latency[math.ceil((len(latency)-1)*.95)] if latency else 0,"generation_calls":len(calls),"input_tokens":sum(c.get("input_tokens",0) for c in calls),"output_tokens":sum(c.get("output_tokens",0) for c in calls),"estimated_cost_usd":sum(c.get("cost_usd") or 0 for c in calls),"cost_complete":all(c.get("cost_usd") is not None for c in calls),"model_distribution":dict(Counter(c["model"] for c in calls)),"tier_distribution":dict(Counter(c.get("tier","unknown") for c in calls)),"retry_rate":sum(t.get("retry_count",0)>0 for t in traces)/len(traces) if traces else 0,"judge_claim_support":sum(g.get("claims_verified",0) for g in verified)/total_claims if total_claims else None,"assessment_rubric_mean":{field:statistics.mean(q[field] for q in quality) if quality else None for field in ["factual_correctness","answer_correctness","difficulty_alignment","clarity"]},"notes":["Costs are provider token-price estimates, not verified account billing.","Claim support and assessment scores are model judgments, not independently established accuracy."]}
