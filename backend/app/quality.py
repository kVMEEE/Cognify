"""Optional reference-backed faithfulness judges. These make billable model calls."""
import argparse
import asyncio
import json
from pathlib import Path


async def ragas_score(query, answer, contexts, model):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness
    client = AsyncOpenAI()
    try:
        metric = Faithfulness(llm=llm_factory(model, client=client))
        result = await metric.ascore(user_input=query, response=answer, retrieved_contexts=contexts)
        return {"faithfulness": float(result.value)}
    finally:
        await client.close()


def deepeval_score(query, answer, contexts, model):
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase
    metric = FaithfulnessMetric(threshold=0.8, model=model, include_reason=True)
    metric.measure(LLMTestCase(input=query, actual_output=answer, retrieval_context=contexts))
    return {"faithfulness": metric.score, "reason": metric.reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON list of {query, answer, contexts: list[str]}")
    parser.add_argument("--framework", choices=["ragas", "deepeval"], required=True)
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--output", default="../reports/quality.json")
    args = parser.parse_args()
    # Load provider credentials from the same environment as the application.
    from dotenv import load_dotenv
    load_dotenv()
    cases = json.loads(Path(args.input).read_text(encoding="utf-8"))
    results = []
    for case in cases:
        if not isinstance(case.get("contexts"), list) or not all(isinstance(c, str) for c in case["contexts"]):
            raise ValueError("Each case requires a list of context strings")
        result = asyncio.run(ragas_score(case["query"], case["answer"], case["contexts"], args.model)) if args.framework == "ragas" else deepeval_score(case["query"], case["answer"], case["contexts"], args.model)
        results.append({"query": case["query"], **result})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"framework":args.framework,"judge_model":args.model,"results":results,"limitations":"Model judgments require human review; external judge usage costs are separate from workflow traces."}, indent=2), encoding="utf-8")
    print(str(output.resolve()))


if __name__ == "__main__":
    main()
