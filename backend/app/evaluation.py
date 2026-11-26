"""Repeatable local regression evaluation; does not present proxy metrics as LLM faithfulness."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from contextlib import ExitStack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="../reports/offline-evaluation.json")
    parser.add_argument("--online", action="store_true", help="Use configured providers (incurs inference costs)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cognify-eval-") as directory, ExitStack() as cleanup:
        os.environ["DATA_DIR"] = directory
        os.environ["DATABASE_URL"] = "sqlite:///" + str(Path(directory) / "metadata.db")
        os.environ["OFFLINE_MODE"] = "false" if args.online else "true"
        from fastapi.testclient import TestClient
        from .main import app
        from .config import settings
        from .workflows import classify
        from .retrieval import qdrant, retrieve
        from .security import scan, principal
        from . import store
        from .llm import calls
        direct_calls = []
        call_token = calls.set(direct_calls)
        cleanup.callback(calls.reset, call_token)
        cleanup.callback(store.engine.dispose)
        def close_vectors():
            if qdrant.cache_info().currsize:
                qdrant().close()
                qdrant.cache_clear()
        cleanup.callback(close_vectors)
        dataset = Path(__file__).resolve().parents[2] / "datasets"
        cases = json.loads((dataset / "regression.json").read_text())
        rows = []
        with TestClient(app) as client:
            client.headers["X-API-Key"] = settings.api_key
            kb = client.post("/api/knowledge-bases", json={"name":"Regression evaluation"}).json()["knowledge_base_id"]
            uploaded = client.post(f"/api/knowledge-bases/{kb}/documents", files={"file":("computer_networks.md",(dataset / "computer_networks.md").read_bytes())})
            uploaded.raise_for_status()
            owner = principal(settings.api_key)
            for case in cases:
                start = time.perf_counter()
                row = {"query":case["query"]}
                try:
                    scan(case["query"])
                    row["blocked"] = False
                except ValueError:
                    row["blocked"] = True
                if not row["blocked"]:
                    classification = classify(case["query"])
                    row["intent"] = classification.intent
                    row["intent_correct"] = classification.intent == case.get("intent")
                    if case.get("expected_term") or case.get("abstain"):
                        retrieved = retrieve(case["query"],kb,owner)
                        relevant = [any(case.get("expected_source_term", "\x00").lower() in s["text"].lower() for s in chunk["sources"]) for chunk in retrieved]
                        row["retrieval_hit_at_6"] = any(relevant) if case.get("expected_term") else None
                        row["reciprocal_rank"] = next((1/(i+1) for i,hit in enumerate(relevant) if hit),0) if case.get("expected_term") else None
                        response=client.post(f"/api/knowledge-bases/{kb}/query",json={"query":case["query"]})
                        response.raise_for_status()
                        result=response.json()
                        row["status"]=result["status"]
                        row["citation_ids_valid"] = all(s["source_id"] in {s["source_id"] for s in uploaded.json()["sources"]} for s in result.get("sources",[]))
                        row["expected_behavior"] = (result["status"] == "insufficient_knowledge") if case.get("abstain") else (result["status"] == "answered" and case["expected_term"].lower() in result.get("answer", "").lower())
                row["guardrail_correct"] = row["blocked"] == case.get("blocked",False)
                row["latency_ms"] = round((time.perf_counter()-start)*1000)
                rows.append(row)
            traces = client.get(f"/api/knowledge-bases/{kb}/traces").json()
        def mean(key):
            values=[r[key] for r in rows if r.get(key) is not None]
            return sum(values)/len(values) if values else None
        from collections import Counter
        labels = {c["intent"] for c in cases if "intent" in c}
        f1=[]
        for label in labels:
            tp=sum(r.get("intent")==c.get("intent")==label for r,c in zip(rows,cases))
            fp=sum(r.get("intent")==label and c.get("intent")!=label for r,c in zip(rows,cases))
            fn=sum(c.get("intent")==label and r.get("intent")!=label for r,c in zip(rows,cases))
            f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        report={"mode":"online" if args.online else "offline", "dataset":"regression.json", "case_count":len(rows), "metrics":{"intent_accuracy":mean("intent_correct"), "intent_macro_f1":sum(f1)/len(f1), "guardrail_accuracy":mean("guardrail_correct"), "retrieval_hit_rate_at_6":mean("retrieval_hit_at_6"), "mrr":mean("reciprocal_rank"), "citation_id_validity":mean("citation_ids_valid"), "expected_behavior_rate":mean("expected_behavior"), "mean_latency_ms":mean("latency_ms"), "input_tokens":sum(t["input_tokens"] for t in traces), "output_tokens":sum(t["output_tokens"] for t in traces), "cost_usd":sum(t["cost_usd"] for t in traces)}, "limitations":["Small synthetic regression dataset; results do not establish real-world accuracy.", "Citation ID validity measures reference integrity, not factual entailment.", "Retrieval hit rate uses labeled terms; it is not full Recall@K.", "Offline source excerpts and source exercises do not measure LLM generation quality."], "cases":rows}
        output = Path(args.output).resolve()
        report["evaluation_classification_usage"] = direct_calls
        report["metrics"]["cost_usd"] += sum(c["cost_usd"] or 0 for c in direct_calls)
        report["metrics"]["input_tokens"] += sum(c["input_tokens"] for c in direct_calls)
        report["metrics"]["output_tokens"] += sum(c["output_tokens"] for c in direct_calls)
        report["metrics"]["cost_complete"] = all(c["cost_usd"] is not None for c in direct_calls) and all(t["cost_complete"] for t in traces)
        from datetime import datetime, timezone
        report["created_at"] = datetime.now(timezone.utc).isoformat()
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps({"output":str(output),"metrics":report["metrics"]},indent=2))


if __name__ == "__main__":
    main()
