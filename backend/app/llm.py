import json
import time
from pathlib import Path
from contextvars import ContextVar
import yaml
from threading import Lock
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel
from .config import settings
from .observability import observation

calls: ContextVar[list | None] = ContextVar("calls", default=None)
PROMPTS = Path(__file__).parent / "prompts"
PACE_LOCK=Lock()
NEXT_CALL={}


def pace(model):
    if not settings.model_requests_per_minute:
        return 0
    with PACE_LOCK:
        now=time.monotonic()
        due=max(now,NEXT_CALL.get(model,now))
        NEXT_CALL[model]=due+60/settings.model_requests_per_minute
    wait=due-now
    if wait>0:
        time.sleep(wait)
    return round(wait*1000)


def structured(task: str, schema: type[BaseModel], data: dict, tier="efficient", validator=None, model_override=None, image_url=None):
    import litellm
    prompt = yaml.safe_load((PROMPTS / f"{task}.yaml").read_text(encoding="utf-8"))
    system = Environment(undefined=StrictUndefined).from_string(prompt["system"]).render(schema=json.dumps(schema.model_json_schema()))
    model = model_override or (settings.model_advanced if settings.force_advanced else getattr(settings, f"model_{tier}"))
    user_content = json.dumps(data, ensure_ascii=False)
    if image_url:
        user_content = [{"type":"text","text":user_content},{"type":"image_url","image_url":{"url":image_url}}]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
    for attempt in range(3):
        start = time.perf_counter()
        queue_ms=pace(model)
        parameters = {"model":model,"messages":messages,"response_format":{"type":"json_object"},"temperature":0.1,"timeout":settings.model_timeout_seconds,"max_tokens":settings.model_max_output_tokens,"num_retries":0}
        if model.startswith(("openai/gpt-5","openai/gpt-6","openai/o")):
            parameters.pop("temperature")
            parameters["max_completion_tokens"]=parameters.pop("max_tokens")
        if settings.model_api_base:
            parameters["api_base"]=settings.model_api_base
        try:
            with observation(task,"generation") as generation:
                response = litellm.completion(**parameters)
                if generation:
                    generation.update(model=model,usage_details={"input":getattr(response.usage,"prompt_tokens",0) or 0,"output":getattr(response.usage,"completion_tokens",0) or 0},metadata={"prompt_version":prompt["version"],"tier":tier})
        except Exception as error:
            telemetry=calls.get()
            if telemetry is not None:
                telemetry.append({"task":task,"model":model,"prompt_version":prompt["version"],"latency_ms":round((time.perf_counter()-start)*1000),"input_tokens":0,"output_tokens":0,"cost_usd":None,"status":"error","error_type":type(error).__name__})
            from .intelligence import ModelCallFailed
            raise ModelCallFailed(f"{task}: model {model} could not complete the request ({type(error).__name__}). Check the credential, model access, provider quota and connectivity.") from None
        telemetry = calls.get()
        if telemetry is not None:
            try:
                cost = litellm.completion_cost(completion_response=response)
            except Exception:
                cost = None
            telemetry.append({"task": task, "model": model,"tier":tier, "prompt_version": prompt["version"], "latency_ms": round((time.perf_counter()-start)*1000),"queue_ms":queue_ms, "input_tokens": getattr(response.usage,"prompt_tokens",0) or 0, "output_tokens": getattr(response.usage,"completion_tokens",0) or 0, "cost_usd": cost,"status":"completed"})
        content = response.choices[0].message.content or ""
        try:
            parsed = schema.model_validate_json(content)
            if validator:
                validator(parsed)
            return parsed
        except ValueError as error:
            if attempt == 2:
                raise ValueError(f"{task}: invalid structured response after two corrections") from error
            messages.extend([{"role": "assistant", "content": content}, {"role": "user", "content": f"Correct this validation error and return JSON: {error}"}])
