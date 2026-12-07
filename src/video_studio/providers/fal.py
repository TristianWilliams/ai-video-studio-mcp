"""fal.ai queue API (https://fal.ai/docs/model-apis/model-endpoints/queue).

Submit:  POST https://queue.fal.run/{model_id}   Authorization: Key $FAL_KEY
         -> {request_id, status_url, response_url, cancel_url}
Status:  GET status_url -> {"status": "IN_QUEUE" | "IN_PROGRESS" | "COMPLETED"}
Result:  GET response_url -> {"video": {"url": ...}}

Implemented to the documented API and tested against a mocked server. It has
not been run against the live service from this repository; that needs a key.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx

from ..config import redact
from .base import GenerationResult, Provider, ProviderError, ShotRequest, download, poll

DEFAULT_MODEL = "fal-ai/kling-video/v2.5-turbo/pro/text-to-video"


class FalProvider(Provider):
    name = "fal"
    paid = True

    def __init__(self, transport: httpx.BaseTransport | None = None, sleep=None):
        self._transport = transport
        self._sleep = sleep

    @property
    def model(self) -> str:
        return os.environ.get("FAL_VIDEO_MODEL", DEFAULT_MODEL)

    def available(self) -> tuple[bool, str]:
        if not os.environ.get("FAL_KEY"):
            return False, "Set FAL_KEY in the MCP server environment (fal.ai dashboard > API keys)."
        return True, f"fal.ai queue API, model {self.model} (paid)."

    def _client(self) -> httpx.Client:
        return httpx.Client(headers={"Authorization": f"Key {os.environ['FAL_KEY']}"}, timeout=60,
                            transport=self._transport)

    @staticmethod
    def billed_seconds(duration: float) -> float:
        """fal's Kling endpoints make (and bill) 5 s or 10 s clips, whatever the shot length."""
        return 10.0 if duration > 7.5 else 5.0

    def estimate_cost(self, duration: float) -> float:
        return super().estimate_cost(self.billed_seconds(duration))

    def build_input(self, req: ShotRequest) -> dict:
        body: dict = {"prompt": req.prompt, "aspect_ratio": req.aspect,
                      "duration": str(int(self.billed_seconds(req.duration)))}
        if req.negative_prompt:
            body["negative_prompt"] = req.negative_prompt
        return body

    def generate(self, req: ShotRequest, out_path: Path) -> GenerationResult:
        return self._charged_on_failure(self._generate, req, out_path)

    def _generate(self, req: ShotRequest, out_path: Path, state: dict) -> GenerationResult:
        ok, why = self.available()
        if not ok:
            raise ProviderError(why)
        body = self.build_input(req)
        try:
            with self._client() as c:
                r = c.post(f"https://queue.fal.run/{self.model}", json=body)
                if r.status_code >= 400:
                    raise ProviderError(redact(f"fal submit failed: HTTP {r.status_code} {r.text[:300]}"))
                sub = r.json()
                status_url, response_url = sub.get("status_url"), sub.get("response_url")
                if not status_url or not response_url:
                    raise ProviderError("fal did not return status_url/response_url")
                state["accepted"] = True

                def check():
                    s = c.get(status_url)
                    if s.status_code >= 400:
                        raise ProviderError(redact(f"fal status failed: HTTP {s.status_code}"))
                    st = s.json().get("status")
                    if st == "COMPLETED":
                        return True
                    if st not in ("IN_QUEUE", "IN_PROGRESS"):
                        raise ProviderError(f"fal request ended with status {st}")
                    return None

                kw = {"sleep": self._sleep} if self._sleep else {}
                poll(check, timeout=1800, **kw)
                res = c.get(response_url)
                if res.status_code >= 400:
                    raise ProviderError(redact(f"fal result failed: HTTP {res.status_code} {res.text[:300]}"))
                data = res.json()
        except httpx.HTTPError as e:
            raise ProviderError(redact(f"fal request failed: {e}")) from e
        except ValueError as e:  # a response that is not JSON
            raise ProviderError(redact(f"fal sent an unreadable response: {e}")) from e
        url = (data.get("video") or {}).get("url")
        if not url:
            raise ProviderError("fal result had no video.url")
        download(url, out_path, transport=self._transport)
        seconds = float(body["duration"])
        return GenerationResult(path=str(out_path), cost_usd=self.estimate_cost(seconds), estimated_cost=True,
                                meta={"provider": "fal", "model": self.model, "request_id": sub.get("request_id"),
                                      "billed_seconds_estimate": seconds})
