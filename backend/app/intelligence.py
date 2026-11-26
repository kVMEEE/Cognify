"""Local model configuration, explicit readiness and billable connection probes."""
import importlib.util
import os
from pathlib import Path
from threading import RLock
from datetime import datetime, timezone
from dotenv import dotenv_values, set_key
from pydantic import BaseModel, Field
from .config import settings, Settings

LOCK = RLock()
CHECKS = {}
TIERS = ("classifier", "efficient", "advanced")
KEYS = {"openai":"OPENAI_API_KEY", "gemini":"GEMINI_API_KEY", "anthropic":"ANTHROPIC_API_KEY", "groq":"GROQ_API_KEY", "openrouter":"OPENROUTER_API_KEY"}


class IntelligenceUnavailable(Exception):
    pass


class ModelCallFailed(RuntimeError):
    pass


class ModelConfiguration(BaseModel):
    model_classifier: str = Field(min_length=3,max_length=200)
    model_efficient: str = Field(min_length=3,max_length=200)
    model_advanced: str = Field(min_length=3,max_length=200)
    vision_model: str = Field(default="",max_length=200)
    model_api_base: str = Field(default="",max_length=500)
    offline_mode: bool = False
    use_neural_retrieval: bool = True
    use_docling: bool = True
    credential_provider: str = "openai"
    api_key: str = Field(default="",max_length=500)
    langfuse_enabled: bool = False
    model_requests_per_minute: int = Field(default=10,ge=0,le=10000)


def provider_key(model):
    provider = model.split("/",1)[0]
    return KEYS.get(provider)


def readiness():
    tiers = {}
    problems = []
    for tier in TIERS:
        model = getattr(settings,"model_"+tier)
        key = provider_key(model)
        configured = bool(os.getenv(key, "")) if key else model.startswith(("ollama/","ollama_chat/"))
        if not configured:
            problems.append(f"Configure {key or 'a supported provider'} for the {tier} model.")
        tiers[tier] = {"model":model,"configured":configured,"last_check":CHECKS.get(model)}
        if CHECKS.get(model,{}).get("passed") is False:
            problems.append(CHECKS[model].get("error","Model connection failed"))
    modules = {}
    if settings.use_neural_retrieval:
        modules["sentence_transformers"] = "Neural embeddings and reranking"
    if settings.use_docling:
        modules["docling"] = "Document intelligence"
    if settings.langfuse_enabled:
        modules["langfuse"] = "Trace export"
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        problems.append("Install the intelligence dependencies: uv sync --extra dev --extra intelligence")
    verified = all(CHECKS.get(t["model"],{}).get("passed") for t in tiers.values())
    status = "diagnostic" if settings.offline_mode else "setup_required" if problems else "ready" if verified else "configured"
    return {"status":status,"offline_mode":settings.offline_mode,"tiers":tiers,"problems":list(dict.fromkeys(problems)),"missing_dependencies":missing,"use_neural_retrieval":settings.use_neural_retrieval,"use_docling":settings.use_docling,"vision_model":settings.vision_model,"model_api_base":settings.model_api_base,"langfuse_enabled":settings.langfuse_enabled,"model_requests_per_minute":settings.model_requests_per_minute}


def available_models(provider):
    import requests
    key=os.getenv(KEYS.get(provider,""),"")
    if not key:
        raise ValueError("Save the provider API key first")
    if provider=="gemini":
        response=requests.get("https://generativelanguage.googleapis.com/v1beta/models",headers={"x-goog-api-key":key},timeout=20)
    elif provider=="openai":
        response=requests.get("https://api.openai.com/v1/models",headers={"Authorization":"Bearer "+key},timeout=20)
    else:
        return {"models":[],"provider":provider,"note":"Use model IDs available in your provider account."}
    body=response.json()
    if not response.ok:
        reasons=[d.get("reason") for d in body.get("error",{}).get("details",[]) if d.get("reason")]
        if "API_KEY_INVALID" in reasons or response.status_code==401:
            raise ValueError("The provider rejected this API key (API_KEY_INVALID). Replace it with a key from your provider dashboard; paste only the key value.")
        if "SERVICE_DISABLED" in reasons:
            raise ValueError("The Gemini API is disabled for this key's project. Enable it or create the key in Google AI Studio.")
        raise ValueError("Provider model discovery failed (HTTP "+str(response.status_code)+"). Check project access and API restrictions.")
    if provider=="gemini":
        models=["gemini/"+m["name"].removeprefix("models/") for m in body.get("models",[]) if "generateContent" in m.get("supportedGenerationMethods",[])]
    else:
        models=["openai/"+m["id"] for m in body.get("data",[]) if m["id"].startswith(("gpt-","o1","o3","o4"))]
    return {"provider":provider,"models":sorted(models)}


def require_intelligence(components=True):
    if settings.offline_mode:
        return
    status = readiness()
    problems = status["problems"] if components else [p for p in status["problems"] if not p.startswith("Install")]
    if problems:
        raise IntelligenceUnavailable("AI setup is required. " + " ".join(problems) + " Open AI configuration in the app.")


def configure(body: ModelConfiguration):
    if body.credential_provider not in KEYS:
        raise ValueError("Choose a supported hosted provider")
    if body.api_key.strip() and (any(c.isspace() for c in body.api_key.strip()) or body.api_key.strip().startswith(("GEMINI_API_KEY=","OPENAI_API_KEY=")) or body.api_key.strip()[0] in {"'",'"','`'}):
        raise ValueError("Paste only the API key value, without quotes, whitespace, or an environment-variable assignment")
    from . import jobs
    if jobs.ACTIVE:
        raise ValueError("Wait for active model workflows to finish before changing the model configuration")
    if body.model_api_base:
        from urllib.parse import urlparse
        parsed = urlparse(body.model_api_base)
        if parsed.username or parsed.password or not parsed.hostname or parsed.scheme not in {"http","https"}:
            raise ValueError("Invalid model API base URL")
        if parsed.scheme == "http" and parsed.hostname not in {"localhost","127.0.0.1","host.docker.internal"}:
            raise ValueError("Plain HTTP is allowed only for a local model server")
    updates = body.model_dump(exclude={"api_key","credential_provider"})
    proposed = Settings(**{**settings.model_dump(),**updates},_env_file=None)
    with LOCK:
        env_file = Path.cwd()/".env"
        for name,value in updates.items():
            serialized = str(value).lower() if isinstance(value,bool) else str(value)
            set_key(str(env_file),name.upper(),serialized)
            setattr(settings,name,getattr(proposed,name))
        if body.api_key.strip():
            key = KEYS[body.credential_provider]
            os.environ[key] = body.api_key.strip()
            set_key(str(env_file),key,body.api_key.strip())
        CHECKS.clear()
    return readiness()


def reload_configuration():
    editable = set(ModelConfiguration.model_fields)-{"api_key","credential_provider"}
    values = dotenv_values(Path.cwd()/".env")
    updates = {}
    with LOCK:
        for key,value in values.items():
            if value is not None and (key.lower() in editable or key in KEYS.values()):
                os.environ[key]=value
                if key.lower() in editable:
                    updates[key.lower()]=value
        proposed=Settings(**{**settings.model_dump(),**updates},_env_file=None)
        for key in updates:
            setattr(settings,key,getattr(proposed,key))
        CHECKS.clear()
    return readiness()


def probe():
    # A previous failed check must not prevent the user from testing a corrected key.
    CHECKS.clear()
    require_intelligence(components=False)
    from .llm import structured
    class Probe(BaseModel):
        ok: bool
    for provider in {getattr(settings,"model_"+tier).split("/",1)[0] for tier in TIERS}:
        if provider in {"openai","gemini"}:
            try:
                available_models(provider)
            except ValueError as error:
                for tier in TIERS:
                    model=getattr(settings,"model_"+tier)
                    if model.startswith(provider+"/"):
                        CHECKS[model]={"passed":False,"checked_at":datetime.now(timezone.utc).isoformat(),"error":str(error)}
                return readiness()
    for tier in TIERS:
        model=getattr(settings,"model_"+tier)
        if model in CHECKS and CHECKS[model].get("passed"):
            continue
        try:
            result=structured("probe",Probe,{"task":"Return JSON with ok=true."},model_override=model)
            CHECKS[model]={"passed":result.ok,"checked_at":datetime.now(timezone.utc).isoformat()}
        except Exception:
            CHECKS[model]={"passed":False,"checked_at":datetime.now(timezone.utc).isoformat(),"error":"Connection failed. Check the local credential, model name, provider quota and endpoint."}
    return readiness()
