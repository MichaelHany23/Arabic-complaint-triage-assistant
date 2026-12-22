"""Cached structured-JSON LLM clients (Gemini, Groq zero-retention, and Local 8GB Ollama)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from nuzul.config import REPO_ROOT
from nuzul.data.cleaning import clean_review_text

DEFAULT_CACHE_DIR = REPO_ROOT / "artifacts" / "llm_cache"
_JSON_BLOCK_RE = re.compile(r"\{.*\}", flags=re.DOTALL)


def build_classification_prompt(review_text: str, category_slugs: list[str]) -> str:
    slug_list = ", ".join(f'"{s}"' for s in category_slugs)
    return (
        "You are an Arabic hotel operations triage classifier.\n"
        f"Valid category slugs: [{slug_list}].\n"
        "Rules:\n"
        "1. Return ONLY a valid JSON object with keys: "
        '"probabilities" (mapping each slug to a float in [0.0, 1.0]) and '
        '"urgency" ("critical", "standard", or "digest").\n'
        "2. Assign >=0.60 ONLY to departments with a specific actionable issue in the review.\n"
        "3. If the review is pure praise, 'لا شيء', or a vague non-specific rant, "
        "assign <=0.10 to all slugs.\n"
        "4. Route pure price/location remarks only to 'commercial_digest'.\n\n"
        f"Arabic Guest Review:\n{review_text}\n"
    )


def _extract_json_dict(raw_content: str) -> dict[str, Any]:
    match = _JSON_BLOCK_RE.search(raw_content)
    if not match:
        raise ValueError(f"LLM output contained no JSON object: {raw_content[:200]}")
    return json.loads(match.group(0))


class CachedLLMClassifier:
    """Unified Gemini / Groq / Local-Ollama classifier with PII scrubbing and disk caching."""

    def __init__(
        self,
        provider: str,
        model: str,
        category_slugs: list[str],
        cache_dir: Path = DEFAULT_CACHE_DIR,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.provider = provider.lower()
        self.model = model
        self.category_slugs = list(category_slugs)
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key
        self.base_url = base_url

    def _cache_path(self, prompt: str) -> Path:
        key = hashlib.sha256(f"{self.provider}|{self.model}|{prompt}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{self.provider}_{key[:24]}.json"

    def classify_one(self, text: str) -> dict[str, Any]:
        # Always scrub PII before any external provider call (Ticket 01 & 03 privacy rule)
        safe_text, _ = clean_review_text(text, scrub_pii=True)
        prompt = build_classification_prompt(safe_text, self.category_slugs)
        cpath = self._cache_path(prompt)
        if cpath.is_file():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            cached["cached"] = True
            return cached

        t0 = time.perf_counter()
        if self.provider == "gemini":
            resp_data = self._call_gemini(prompt)
        elif self.provider in {"groq", "ollama", "openai_compat"}:
            resp_data = self._call_openai_compatible(prompt)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        parsed = _extract_json_dict(resp_data["raw_text"])
        raw_probs = parsed.get("probabilities", {})
        probs = {
            slug: float(min(0.99, max(0.01, float(raw_probs.get(slug, 0.05)))))
            for slug in self.category_slugs
        }
        record = {
            "provider": self.provider,
            "model": self.model,
            "probabilities": probs,
            "urgency": str(parsed.get("urgency", "standard")),
            "input_tokens": int(resp_data.get("input_tokens", 0)),
            "output_tokens": int(resp_data.get("output_tokens", 0)),
            "latency_ms": latency_ms,
            "cached": False,
        }
        cpath.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    def _call_gemini(self, prompt: str) -> dict[str, Any]:
        key = self.api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set in environment.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=45.0) as client:
            r = client.post(url, params={"key": key}, json=payload)
            r.raise_for_status()
            data = r.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(
            usage.get("thoughtsTokenCount", 0)
        )
        return {
            "raw_text": raw_text,
            "input_tokens": int(usage.get("promptTokenCount", 0)),
            "output_tokens": out_tok,
        }

    def _call_openai_compatible(self, prompt: str) -> dict[str, Any]:
        if self.provider == "groq":
            url = (self.base_url or "https://api.groq.com/openai/v1") + "/chat/completions"
            key = self.api_key or os.environ.get("GROQ_API_KEY")
            if not key:
                raise RuntimeError("GROQ_API_KEY not set in environment.")
            headers = {"Authorization": f"Bearer {key}"}
        else:
            url = (self.base_url or "http://127.0.0.1:11434/v1") + "/chat/completions"
            headers = {}

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(timeout=60.0) as client:
            r = client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
        raw_text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return {
            "raw_text": raw_text,
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
        }
