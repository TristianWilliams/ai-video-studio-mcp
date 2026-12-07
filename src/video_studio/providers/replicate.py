"""Replicate predictions API (https://replicate.com/docs/reference/http).

Create:  POST https://api.replicate.com/v1/models/{owner}/{name}/predictions
         Authorization: Bearer $REPLICATE_API_TOKEN, Prefer: wait=60, body {"input": {...}}
Poll:    GET https://api.replicate.com/v1/predictions/{id}
Status:  starting | processing | succeeded | failed | canceled; video URL in "output".

Models take different inputs. "prompt" is sent always; add model-specific fields
with REPLICATE_EXTRA_INPUT (a JSON object). Pick a model from
https://replicate.com/collections/text-to-video (research_methods can list them).

Implemented to the documented API and tested against a mocked server. It has not
been run against the live service from this repository; that needs a token.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

from ..config import redact
from .base import GenerationResult, Provider, ProviderError, ShotRequest, download, poll

API = "https://api.replicate.com/v1"


class ReplicateProvider(Provider):
    name = "replicate"
    paid = True

    def __init__(self, transport: httpx.BaseTransport | None = None, sleep=None):
        self._transport = transport
        self._sleep = sleep

    @property
    def model(self) -> str | None:
        return os.environ.get("REPLICATE_VIDEO_MODEL")

    def available(self) -> tuple[bool, str]:
        if not os.environ.get("REPLICATE_API_TOKEN"):
            return False, "Set REPLICATE_API_TOKEN in the MCP server environment (replicate.com > API tokens)."
        if not self.model or "/" not in self.model:
            return False, ("Set REPLICATE_VIDEO_MODEL to owner/name of a text-to-video model "
                           "(see replicate.com/collections/text-to-video).")
        return True, f"Replicate predictions API, model {self.model} (paid)."

    def _client(self) -> httpx.Client:
        return httpx.Client(headers={"Authorization": f"Bearer {os.environ['REPLICATE_API_TOKEN']}"},
                            timeout=90, transport=self._transport)

    def build_input(self, req: ShotRequest) -> dict:
        inp: dict = {"prompt": req.prompt}
        extra = os.environ.get("REPLICATE_EXTRA_INPUT")
        if extra:
            try:
                inp.update(json.loads(extra))
            except ValueError as e:
                raise ProviderError("REPLICATE_EXTRA_INPUT is not valid JSON") from e
        return inp

    @staticmethod
    def _output_url(output) -> str | None:
        if isinstance(output, str):
            return output
        if isinstance(output, list) and output and isinstance(output[0], str):
            return output[0]
        if isinstance(output, dict):
            for k in ("video", "url", "output"):
                if isinstance(output.get(k), str):
                    return output[k]
        return None

    def generate(self, req: ShotRequest, out_path: Path) -> GenerationResult:
        return self._charged_on_failure(self._generate, req, out_path)

    def _generate(self, req: ShotRequest, out_path: Path, state: dict) -> GenerationResult:
        ok, why = self.available()
        if not ok:
            raise ProviderError(why)
        try:
            with self._client() as c:
                r = c.post(f"{API}/models/{self.model}/predictions", json={"input": self.build_input(req)},
                           headers={"Prefer": "wait=60"})
                if r.status_code >= 400:
                    raise ProviderError(redact(f"Replicate create failed: HTTP {r.status_code} {r.text[:300]}"))
                pred = r.json()
                pid = pred.get("id")
                state["accepted"] = bool(pid)

                def check():
                    nonlocal pred
                    if pred.get("status") not in ("succeeded", "failed", "canceled"):
                        g = c.get(f"{API}/predictions/{pid}")
                        if g.status_code >= 400:
                            raise ProviderError(f"Replicate poll failed: HTTP {g.status_code}")
                        pred = g.json()
                    st = pred.get("status")
                    if st == "succeeded":
                        return pred
                    if st in ("failed", "canceled"):
                        raise ProviderError(redact(f"Replicate prediction {st}: {pred.get('error')}"))
                    return None

                kw = {"sleep": self._sleep} if self._sleep else {}
                pred = poll(check, timeout=1800, **kw)
        except httpx.HTTPError as e:
            raise ProviderError(redact(f"Replicate request failed: {e}")) from e
        except ValueError as e:  # a response that is not JSON
            raise ProviderError(redact(f"Replicate sent an unreadable response: {e}")) from e
        url = self._output_url(pred.get("output"))
        if not url:
            raise ProviderError("Replicate output had no video URL")
        download(url, out_path, transport=self._transport)
        return GenerationResult(path=str(out_path), cost_usd=self.estimate_cost(req.duration), estimated_cost=True,
                                meta={"provider": "replicate", "model": self.model, "prediction_id": pid,
                                      "predict_time": (pred.get("metrics") or {}).get("predict_time")})


def list_text_to_video_models(transport: httpx.BaseTransport | None = None) -> list[dict]:
    """Live list of Replicate's text-to-video collection (needs REPLICATE_API_TOKEN)."""
    token = os.environ.get("REPLICATE_API_TOKEN")
    if not token:
        raise ProviderError("REPLICATE_API_TOKEN is not set")
    try:
        with httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=30, transport=transport) as c:
            r = c.get(f"{API}/collections/text-to-video")
            if r.status_code >= 400:
                raise ProviderError(f"Replicate collections failed: HTTP {r.status_code}")
            models = r.json().get("models", [])
    except (httpx.HTTPError, ValueError) as e:
        raise ProviderError(redact(f"Replicate collections failed: {e}")) from e
    return [{"model": f"{m.get('owner')}/{m.get('name')}", "description": (m.get("description") or "")[:160],
             "runs": m.get("run_count")} for m in models]
