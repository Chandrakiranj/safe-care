"""Model clients. One interface, several providers."""
from __future__ import annotations
from abc import ABC


class ModelClient(ABC):
    """Subclasses implement `_single`; `complete` loops it for n samples.
    (A provider with native multi-sample support may override `complete`.)
    """
    def complete(self, system: str, user: str,
                 temperature: float = 0.0, n: int = 1) -> list[str]:
        return [self._single(system, user, temperature) for _ in range(n)]

    def _single(self, system: str, user: str, temperature: float = 0.0) -> str:
        raise NotImplementedError


USAGE = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "blocked": 0,
         "temp_dropped": 0, "n_unsupported": 0}


class OpenAIClient(ModelClient):
    """OpenAI or any OpenAI-compatible endpoint. Uses native `n` for efficiency."""
    def __init__(self, model: str = "gpt-5.4-mini", base_url: str | None = None):
        self.model, self.base_url, self._client = model, base_url, None
        self.allow_temperature, self.allow_n = True, True
        self.reasoning = model.startswith(("gpt-5", "o"))

    def _lazy(self):
        if self._client is None:
            from openai import OpenAI
            kw = {"max_retries": 8, "timeout": 120}
            self._client = OpenAI(base_url=self.base_url, **kw) if self.base_url else OpenAI(**kw)
        return self._client

    def _call(self, system, user, temperature, n):
        kw = dict(model=self.model,
                  messages=[{"role": "system", "content": system},
                            {"role": "user", "content": user}])
        if self.reasoning:
            kw["reasoning_effort"] = "none"
        if self.allow_temperature:
            kw["temperature"] = temperature
        if n > 1 and self.allow_n:
            kw["n"] = n
        return self._lazy().chat.completions.create(**kw)

    def _create(self, system, user, temperature, n):
        for _ in range(3):
            try:
                return self._call(system, user, temperature, n)
            except Exception as e:
                msg = str(e).lower()
                if "temperature" in msg and self.allow_temperature:
                    self.allow_temperature = False
                    USAGE["temp_dropped"] += 1
                    print("   model rejects temperature - using its default "
                          "(U will still sample 5 answers)", flush=True)
                    continue
                if self.allow_n and n > 1 and ("'n'" in msg or "parameter: n" in msg):
                    self.allow_n = False
                    USAGE["n_unsupported"] += 1
                    continue
                raise
        raise RuntimeError("OpenAI call failed after parameter fallbacks")

    def complete(self, system, user, temperature=0.0, n=1):
        out = []
        while len(out) < n:
            want = n - len(out) if self.allow_n else 1
            resp = self._create(system, user, temperature, want)
            USAGE["requests"] += 1
            if getattr(resp, "usage", None):
                USAGE["input_tokens"] += resp.usage.prompt_tokens or 0
                USAGE["output_tokens"] += resp.usage.completion_tokens or 0
            for c in resp.choices:
                text = c.message.content or ""
                if not text:
                    USAGE["blocked"] += 1
                out.append(text)
        return out[:n]


class AnthropicClient(ModelClient):
    """Claude. No native multi-sample -> base `complete` loops `_single`."""
    def __init__(self, model: str = "claude-haiku-4-5", max_tokens: int = 256):
        self.model, self.max_tokens, self._client = model, max_tokens, None

    def _lazy(self):
        if self._client is None:
            from anthropic import Anthropic
            self._client = Anthropic()
        return self._client

    def _single(self, system, user, temperature=0.0):
        msg = self._lazy().messages.create(
            model=self.model, system=system, max_tokens=self.max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(getattr(b, "text", "") for b in msg.content)


class GeminiClient(ModelClient):
    """Google Gemini. Needs GOOGLE_API_KEY."""
    def __init__(self, model: str = "gemini-2.0-flash"):
        self.model, self._model = model, None

    def _lazy(self):
        if self._model is None:
            import os
            import google.generativeai as genai
            genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
            self._model = genai.GenerativeModel(self.model)
        return self._model

    def _single(self, system, user, temperature=0.0):
        resp = self._lazy().generate_content(
            f"{system}\n\n{user}",
            generation_config={"temperature": temperature},
        )
        return resp.text


class OfflineStubClient(ModelClient):
    """Deterministic stub for offline tests; script responses per call if needed."""
    def __init__(self, scripted=None, default: str = "0.0"):
        self.scripted, self.default, self.calls = scripted or [], default, 0

    def complete(self, system, user, temperature=0.0, n=1):
        out = self.scripted[self.calls] if self.calls < len(self.scripted) else [self.default] * n
        self.calls += 1
        if len(out) < n:
            out = out + [self.default] * (n - len(out))
        return out[:n]


def make_client(spec: str) -> ModelClient:
    """Build a client from a spec string.
      'openai:gpt-5.4-mini' | 'anthropic:<model>' | 'gemini:<model>'
      | 'compat:<model>@<base_url>' | 'stub'
    
    """
    if spec == "stub":
        return OfflineStubClient()
    provider, _, rest = spec.partition(":")
    if provider == "openai":
        return OpenAIClient(model=rest or "gpt-5.4-mini")
    if provider == "anthropic":
        return AnthropicClient(model=rest or "claude-haiku-4-5")
    if provider == "gemini":
        return GeminiClient(model=rest or "gemini-2.0-flash")
    if provider == "compat":
        model, _, base_url = rest.partition("@")
        return OpenAIClient(model=model, base_url=base_url)
    raise ValueError(f"unknown client spec: {spec}")
