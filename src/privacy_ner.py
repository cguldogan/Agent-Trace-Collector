"""Optional Local NER PII Plugin for Heuristic-Only Mode (`src/privacy_ner.py`).

Inspired by `NVIDIA-NeMo/Anonymizer` (GLiNER-PII + context-aware replacement).
Strictly opt-in (`LOCAL_NER_PII_ENABLED=false` by default) so the base Docker image
keeps +0 MB dependency bloat.

Supports two backends when enabled:
1. External HTTP NER endpoint (`LOCAL_NER_PII_URL`, e.g. a sidecar container running
   `NeMo Anonymizer`, Presidio, or GLiNER-PII): POST `{"text": "...", "labels": [...]}`
   returning `{"entities": [{"text": "...", "label": "person_name|org_name|location", "score": 0.9}]}`.
2. In-process `gliner` (`pip install .[ner]`, e.g. `nvidia/gliner-PII` or `urchade/gliner_multi_pii-v1`).

All detected entities are checked against a code-identifier allowlist (CamelCase,
snake_case, file paths, known OSS libraries, existing synthetic surrogates) and
replaced using deterministic, session-consistent format-preserving surrogates.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

_CODE_IDENT_RE = re.compile(
    r"(?:^[a-z]+_[a-z0-9_]+$|"       # snake_case
    r"^[a-z]+[A-Z][A-Za-z0-9]*$|"    # camelCase
    r"^[A-Z][a-z]+[A-Z][A-Za-z0-9]*$|"  # PascalCase
    r"^/|\\|\.[a-z]{1,5}$|::|->)"    # paths / file extensions / operators
)

_SAFE_OSS_ALLOWLIST = frozenset({
    "python", "pytorch", "tensorflow", "fastapi", "django", "flask", "react", "typescript",
    "javascript", "postgres", "postgresql", "sqlite", "redis", "docker", "kubernetes",
    "nvidia", "nemo", "megatron", "huggingface", "anthropic", "openai", "claude", "codex",
    "opencode", "github", "gitlab", "linux", "macos", "windows", "ubuntu", "debian",
    "swift", "kotlin", "android", "rust", "cargo", "golang", "dotnet", "xunit", "mediatr",
    "polly", "fluentvalidation", "tailwind", "vite", "vitest", "playwright", "pytest",
    "examplecorp", "alex dev", "sample city", "dev", "workspace",
})

_DEFAULT_NER_LABELS = ("person", "organization", "company", "street_address", "location")

_LABEL_TO_CATEGORY = {
    "person": "person_name",
    "person_name": "person_name",
    "per": "person_name",
    "name": "person_name",
    "organization": "org_name",
    "org": "org_name",
    "org_name": "org_name",
    "company": "org_name",
    "location": "location",
    "loc": "location",
    "address": "location",
    "street_address": "location",
}

_SURROGATE_POOLS = {
    "person_name": ("Alex Morgan", "Jordan Taylor", "Sam Rivera", "Casey Chen", "Riley Patel", "Morgan Ellis"),
    "org_name": ("ExampleCorp", "Northwind Labs", "Contoso Systems", "Acme Software", "Fabrikam Tech", "Globex Dev"),
    "location": ("Sample City", "Metropolis", "Springfield", "Riverside", "Oakridge", "Lakeside"),
}


def local_ner_pii_enabled() -> bool:
    return str(os.environ.get("LOCAL_NER_PII_ENABLED", "false")).strip().lower() in ("1", "true", "yes", "on")


def is_safe_code_or_surrogate_span(span: str) -> bool:
    s = span.strip()
    if len(s) < 4:
        return True
    low = s.lower()
    if low in _SAFE_OSS_ALLOWLIST:
        return True
    if "example.com" in low or low.startswith(("dev", "test_secret_", "sk-test-", "tok_test_")):
        return True
    if _CODE_IDENT_RE.search(s):
        return True
    return False


class LocalNerPiiScanner:
    """Pluggable local NER entity detector with HTTP sidecar or optional `gliner` backend."""

    def __init__(
        self,
        *,
        http_url: Optional[str] = None,
        model_id: Optional[str] = None,
        threshold: float = 0.65,
        custom_detector: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    ):
        self.http_url = (http_url if http_url is not None else os.environ.get("LOCAL_NER_PII_URL", "")).strip()
        self.model_id = (model_id or os.environ.get("LOCAL_NER_PII_MODEL") or "nvidia/gliner-PII").strip()
        self.threshold = float(threshold)
        self._custom_detector = custom_detector
        self._gliner_model: Any = None
        self._gliner_attempted = False
        self._lock = threading.Lock()

    def _load_gliner(self) -> Any:
        if self._gliner_attempted:
            return self._gliner_model
        with self._lock:
            if self._gliner_attempted:
                return self._gliner_model
            self._gliner_attempted = True
            try:
                from gliner import GLiNER  # type: ignore[import-not-found]

                self._gliner_model = GLiNER.from_pretrained(self.model_id)
            except Exception:
                self._gliner_model = None
        return self._gliner_model

    def detect_entities(self, text: str) -> List[Dict[str, Any]]:
        """Return list of `{"text": str, "category": str, "score": float}`."""
        if not text or len(text) < 8:
            return []
        raw_entities: List[Dict[str, Any]] = []
        if self._custom_detector is not None:
            raw_entities = self._custom_detector(text) or []
        elif self.http_url:
            try:
                payload = json.dumps({"text": text[:8000], "labels": list(_DEFAULT_NER_LABELS)}).encode("utf-8")
                req = urllib.request.Request(
                    self.http_url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    raw_entities = data.get("entities") if isinstance(data, dict) else (data if isinstance(data, list) else [])
            except Exception:
                return []
        else:
            model = self._load_gliner()
            if model is None:
                return []
            try:
                raw_entities = model.predict_entities(text[:8000], list(_DEFAULT_NER_LABELS), threshold=self.threshold)
            except Exception:
                return []

        out: List[Dict[str, Any]] = []
        for ent in raw_entities:
            if not isinstance(ent, dict):
                continue
            span = str(ent.get("text") or "").strip()
            score = float(ent.get("score") if ent.get("score") is not None else 1.0)
            lbl = str(ent.get("label") or ent.get("category") or "").strip().lower()
            cat = _LABEL_TO_CATEGORY.get(lbl)
            if not cat or score < self.threshold or is_safe_code_or_surrogate_span(span):
                continue
            out.append({"text": span, "category": cat, "score": score})
        return out

    def scrub_text_with_vault(
        self,
        text: str,
        vault: Dict[str, str],
        counts: Any = None,
    ) -> str:
        """Replace detected free-text PII spans with session-consistent realistic surrogates."""
        entities = self.detect_entities(text)
        if not entities:
            return text
        # Longest-first replacement prevents partial overlapping corruption
        unique_spans = sorted({(e["text"], e["category"]) for e in entities}, key=lambda x: len(x[0]), reverse=True)
        for span, cat in unique_spans:
            if span not in text:
                continue
            key = f"{cat}:{span.lower()}"
            if key not in vault:
                pool = _SURROGATE_POOLS.get(cat, _SURROGATE_POOLS["person_name"])
                idx = sum(1 for k in vault if k.startswith(f"{cat}:"))
                vault[key] = pool[idx % len(pool)] if idx < len(pool) else f"{pool[idx % len(pool)]} {idx + 1}"
            surrogate = vault[key]
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(span)}(?![A-Za-z0-9_])")
            text, n = pat.subn(surrogate, text)
            if n and counts is not None:
                counts[f"ner_{cat}"] += n
        return text


_DEFAULT_SCANNER: Optional[LocalNerPiiScanner] = None


def get_default_ner_scanner() -> Optional[LocalNerPiiScanner]:
    global _DEFAULT_SCANNER
    if not local_ner_pii_enabled():
        return None
    if _DEFAULT_SCANNER is None:
        _DEFAULT_SCANNER = LocalNerPiiScanner()
    return _DEFAULT_SCANNER
