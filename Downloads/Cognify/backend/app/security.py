import hashlib
import hmac
import re
from fastapi import Header, HTTPException
from .config import settings

PATTERNS = [r"ignore\s+(all\s+)?(previous|prior|system)\s+instructions", r"(reveal|print|show|return)\b.{0,40}\b(system prompt|api.?key|secrets|all documents)", r"\b(developer|system)\s*:", r"\bjailbreak\b", r"\bdisregard\b.{0,25}\binstructions\b"]


def scan(text: str):
    if any(re.search(p, text, re.I | re.S) for p in PATTERNS):
        raise ValueError("Instruction manipulation detected; this content cannot be processed")
    if re.search(r"\b(?:sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})\b", text):
        raise ValueError("Possible secret detected; remove sensitive credentials")
    if settings.use_llm_guard:
        scanner = security_scanner()
        _, valid, _ = scanner.scan(text)
        if not valid:
            raise ValueError("Security scanner rejected possible instruction manipulation")


def security_scanner():
    global _scanner
    if _scanner is None:
        from llm_guard.input_scanners import PromptInjection
        _scanner = PromptInjection(threshold=0.8)
    return _scanner


_scanner = None


def principal(x_api_key: str = Header(default="")):
    if not hmac.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "Invalid API key")
    return hashlib.sha256(x_api_key.encode()).hexdigest()
