"""Paths, limits, prices and secret handling.

Secrets are read only from environment variables and are never written to the
database, the logs, reports or tool output. `redact()` scrubs them from any text
that leaves the process.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

SECRET_ENV_VARS = ("FAL_KEY", "REPLICATE_API_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

# Patterns for credentials that might appear in error text from HTTP libraries.
_SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"r8_[A-Za-z0-9]{8,}"),
    re.compile(r"(?i)(authorization:\s*(?:key|bearer|token)\s+)[^\s'\"]+"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret)[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9_\-\.]{12,}"),
]


def redact(text: object) -> str:
    """Remove known secret values and credential-looking strings from text."""
    s = str(text)
    for var in SECRET_ENV_VARS:
        val = os.environ.get(var)
        if val and len(val) >= 6:
            s = s.replace(val, f"[{var} hidden]")
    for pat in _SECRET_PATTERNS:
        if pat.groups:
            s = pat.sub(lambda m: m.group(1) + "[hidden]", s)
        else:
            s = pat.sub("[hidden]", s)
    return s


def studio_home() -> Path:
    home = Path(os.environ.get("VIDEO_STUDIO_HOME", Path.home() / ".video-studio")).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    return home


def projects_dir() -> Path:
    p = studio_home() / "projects"
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_path() -> Path:
    return studio_home() / "studio.db"


ASPECTS = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (1080, 1080)}
FPS = 30
AUDIO_RATE = 48000


@dataclass(frozen=True)
class Limits:
    max_revisions_cap: int = 10  # hard ceiling no matter what a caller asks for
    max_budget_usd_cap: float = 200.0
    max_download_bytes: int = 1_000_000_000
    max_shots: int = 40
    max_shot_seconds: float = 20.0
    max_video_seconds: float = 600.0


LIMITS = Limits()

# Cost estimates in USD. Providers bill differently and change prices; these
# numbers are only used to stop a run before it overspends. Put your real prices
# in $VIDEO_STUDIO_HOME/prices.json to override them, e.g.
# {"fal": {"per_second": 0.07}, "replicate": {"per_second": 0.10}}.
DEFAULT_PRICES = {
    "local": {"per_second": 0.0},
    "external": {"per_second": 0.0},
    "imported": {"per_second": 0.0},
    "fal": {"per_second": 0.07},
    "replicate": {"per_second": 0.10},
    # Anthropic API, USD per million tokens (input, output).
    "claude-opus-5-5": {"input_mtok": 4.0, "output_mtok": 20.0},
    "claude-sonnet-5-5": {"input_mtok": 2.0, "output_mtok": 10.0},
    "claude-haiku-5-5": {"input_mtok": 0.10, "output_mtok": 0.50},
}


def prices() -> dict:
    merged = {k: dict(v) for k, v in DEFAULT_PRICES.items()}
    f = studio_home() / "prices.json"
    if f.exists():
        try:
            user = json.loads(f.read_text())
            for k, v in user.items():
                if isinstance(v, dict):
                    merged.setdefault(k, {}).update(v)
        except (OSError, ValueError):
            pass
    return merged


# Quality scoring weights (sum to 100).
SCORE_WEIGHTS = {
    "visual": 25,
    "audio": 20,
    "consistency": 15,
    "editing": 15,
    "cinematography": 10,
    "brief": 15,
}

# Without a semantic (vision) review nobody has checked that the picture shows the
# right thing, so the score is capped: the studio never calls a video perfect.
UNVERIFIED_SEMANTIC_CAP = 90

LOUDNESS_TARGET_LUFS = -14.0  # YouTube / most web platforms
TRUE_PEAK_MAX_DBTP = -1.0
