"""Optional Claude backend for the creative agents (Director, Improvement, Visual review).

Used only when Anthropic credentials are available. Without them every agent
falls back to its built-in rules, and studio_status says so. Nothing here
pretends a model ran when it did not.

Environment:
  ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN  credentials (or an `ant auth login` profile
                                            with VIDEO_STUDIO_LLM=on)
  VIDEO_STUDIO_LLM        "auto" (default), "on" or "off"
  VIDEO_STUDIO_LLM_MODEL  default claude-opus-5-5
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

from .config import prices, redact
from .log import get_logger

log = get_logger("llm")

DEFAULT_MODEL = "claude-opus-5-5"


class LLMUnavailable(Exception):
    def __init__(self, msg: str, usage: dict | None = None):
        super().__init__(msg)
        self.usage = usage  # set when the failed call was still billed


class LLM:
    def __init__(self) -> None:
        self.last_error: str | None = None
        self.last_ok: bool = False  # a real call has succeeded in this process
        self._client = None

    @property
    def model(self) -> str:
        return os.environ.get("VIDEO_STUDIO_LLM_MODEL", DEFAULT_MODEL)

    def available(self) -> bool:
        mode = os.environ.get("VIDEO_STUDIO_LLM", "auto").lower()
        if mode == "off":
            return False
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        if mode == "on":
            return True
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def status(self) -> dict:
        return {
            "enabled": self.available(),
            "verified": self.last_ok,  # False until a real call succeeds: credentials alone prove nothing
            "model": self.model if self.available() else None,
            "last_error": self.last_error,
            "how_to_enable": None if self.available() else
            "Set ANTHROPIC_API_KEY in the MCP server's environment (or run `ant auth login` and set VIDEO_STUDIO_LLM=on).",
        }

    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(max_retries=2, timeout=300.0)
        return self._client

    def json(self, *, system: str, prompt: str, schema: dict, images: list[bytes] | None = None,
             max_tokens: int = 8000, effort: str = "medium") -> tuple[dict, dict]:
        """Ask Claude for JSON matching `schema`. Returns (data, usage).

        Raises LLMUnavailable on any failure so the caller can fall back to rules.
        """
        if not self.available():
            raise LLMUnavailable("No Anthropic credentials configured")
        import anthropic

        content: list[dict[str, Any]] = []
        for img in images or []:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                        "data": base64.standard_b64encode(img).decode()}})
        content.append({"type": "text", "text": prompt})
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        )
        try:
            try:
                # Server-side fallback: if the model declines, the API re-runs the request on a fallback model.
                resp = self.client().beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            except anthropic.BadRequestError as e:
                log.info("fallbacks not accepted (%s); retrying without them", e.message)
                resp = self.client().messages.create(**kwargs)
        except anthropic.APIConnectionError as e:
            self.last_error = redact(f"network error: {e}")
            raise LLMUnavailable(self.last_error) from e
        except anthropic.APIStatusError as e:
            self.last_error = redact(f"API error {e.status_code}: {e.message}")
            raise LLMUnavailable(self.last_error) from e
        except Exception as e:  # SDK or credential problems
            self.last_error = redact(f"{type(e).__name__}: {e}")
            raise LLMUnavailable(self.last_error) from e

        usage = {
            "model": getattr(resp, "model", None) or self.model,
            "input_tokens": getattr(resp.usage, "input_tokens", 0) or 0,
            "output_tokens": getattr(resp.usage, "output_tokens", 0) or 0,
        }
        usage["usd"], usage["estimated_price"] = self.cost(usage)
        if resp.stop_reason == "refusal":
            self.last_error = "model declined the request"
            raise LLMUnavailable(self.last_error, usage)
        if resp.stop_reason == "max_tokens":
            self.last_error = "response cut off at max_tokens"
            raise LLMUnavailable(self.last_error, usage)
        text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
        try:
            data = json.loads(text)
        except ValueError as e:
            self.last_error = "model returned text that is not JSON"
            raise LLMUnavailable(self.last_error, usage) from e
        self.last_error, self.last_ok = None, True
        return data, usage

    def _price(self, model: str | None) -> tuple[dict, bool]:
        """Price per MTok for a model; an unknown model is priced like the default (estimated), never as free."""
        table = prices()
        if model in table:
            return table[model], False
        return table.get(self.model) or table.get(DEFAULT_MODEL) or {"input_mtok": 5.0, "output_mtok": 25.0}, True

    def cost(self, usage: dict) -> tuple[float, bool]:
        p, guessed = self._price(usage.get("model") or self.model)
        usd = (usage.get("input_tokens", 0) / 1e6 * p.get("input_mtok", 0)
               + usage.get("output_tokens", 0) / 1e6 * p.get("output_mtok", 0))
        return round(usd, 6), guessed

    def estimate(self, prompt: str, images: list[bytes] | None = None, max_tokens: int = 8000,
                 system: str = "", schema: dict | None = None) -> float:
        """Upper estimate of one call (all text in, the full max_tokens out), checked before the call is made."""
        p, _ = self._price(self.model)
        text = len(prompt) + len(system) + len(json.dumps(schema or {}))
        tokens_in = text / 3 + 2500 * len(images or []) + 500
        tokens_out = max_tokens
        return round(tokens_in / 1e6 * p.get("input_mtok", 0) + tokens_out / 1e6 * p.get("output_mtok", 0), 4)


_LLM: LLM | None = None


def get_llm() -> LLM:
    global _LLM
    if _LLM is None:
        _LLM = LLM()
    return _LLM


def set_llm(llm: LLM | None) -> None:
    """Tests swap in a fake."""
    global _LLM
    _LLM = llm
