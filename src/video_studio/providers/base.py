"""Common provider interface and a safe downloader."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..config import LIMITS, prices, redact


class ProviderError(Exception):
    def __init__(self, msg: object = "", billed_usd: float | None = None):
        super().__init__(msg)
        self.billed_usd = billed_usd  # set when the provider accepted (and may have charged) the job before failing


@dataclass
class ShotRequest:
    shot_id: str
    prompt: str
    duration: float
    width: int
    height: int
    aspect: str
    negative_prompt: str = ""
    reference_image: str | None = None
    seed: int | None = None
    title: str = ""  # what happens in the shot, for storyboard renderers
    camera_note: str = ""


@dataclass
class GenerationResult:
    path: str
    cost_usd: float
    estimated_cost: bool
    meta: dict = field(default_factory=dict)


class Provider:
    name = "base"
    paid = False
    supports_reference_image = False

    def available(self) -> tuple[bool, str]:
        raise NotImplementedError

    def estimate_cost(self, duration: float) -> float:
        return round(prices().get(self.name, {}).get("per_second", 0.0) * duration, 4)

    def generate(self, req: ShotRequest, out_path: Path) -> GenerationResult:
        raise NotImplementedError

    def _charged_on_failure(self, run, req: ShotRequest, out_path: Path) -> GenerationResult:
        """Run a paid job; if it fails after the provider accepted it, report the likely charge."""
        state = {"accepted": False}
        try:
            return run(req, out_path, state)
        except ProviderError as e:
            if state["accepted"] and e.billed_usd is None:
                e.billed_usd = self.estimate_cost(req.duration)
            raise


def download(url: str, out_path: Path, *, headers: dict | None = None, timeout: float = 600,
             transport: httpx.BaseTransport | None = None) -> Path:
    """Stream an https URL to disk with a size cap. Writes to a temp name first."""
    u = urlparse(url)
    if u.scheme != "https":
        raise ProviderError(f"Refusing to download from a non-https URL ({u.scheme or 'no scheme'}).")
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    size = 0
    try:
        with httpx.Client(transport=transport, timeout=timeout, follow_redirects=True) as client, \
                client.stream("GET", url, headers=headers) as r:
            if r.status_code != 200:
                raise ProviderError(f"Download failed: HTTP {r.status_code} from {u.netloc}")
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    size += len(chunk)
                    if size > LIMITS.max_download_bytes:
                        raise ProviderError("Download is larger than the 1 GB limit.")
                    f.write(chunk)
    except httpx.HTTPError as e:
        tmp.unlink(missing_ok=True)
        raise ProviderError(redact(f"Download failed from {u.netloc}: {e}")) from e
    except ProviderError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out_path)
    return out_path


def poll(fn, *, timeout: float, first_wait: float = 2.0, max_wait: float = 15.0, sleep=time.sleep):
    """Call fn() until it returns a non-None value, backing off between calls."""
    deadline = time.monotonic() + timeout
    wait = first_wait
    while True:
        out = fn()
        if out is not None:
            return out
        if time.monotonic() > deadline:
            raise ProviderError(f"Generation did not finish within {timeout:.0f}s")
        sleep(wait)
        wait = min(max_wait, wait * 1.5)
