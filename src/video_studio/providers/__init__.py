"""Video generation providers.

- local:     free storyboard animatic (always available, not AI footage)
- fal:       fal.ai queue API (needs FAL_KEY)
- replicate: Replicate predictions API (needs REPLICATE_API_TOKEN and REPLICATE_VIDEO_MODEL)
- external:  you make the clip anywhere (another MCP, an app, a camera) and hand it
             to the studio with register_clip
"""

from __future__ import annotations

from .base import GenerationResult, Provider, ProviderError, ShotRequest
from .fal import FalProvider
from .local import LocalAnimatic
from .replicate import ReplicateProvider

_REGISTRY: dict[str, Provider] = {}


def get_provider(name: str) -> Provider:
    if name in _REGISTRY:
        return _REGISTRY[name]
    factories = {"local": LocalAnimatic, "fal": FalProvider, "replicate": ReplicateProvider}
    if name not in factories:
        raise ProviderError(f"Unknown provider '{name}'. Use one of: local, fal, replicate, external.")
    _REGISTRY[name] = factories[name]()
    return _REGISTRY[name]


def register_provider(provider: Provider) -> None:
    """Add or replace a provider (used by tests and by custom integrations)."""
    _REGISTRY[provider.name] = provider


def provider_status() -> dict:
    out = {}
    for name in ("local", "fal", "replicate"):
        ok, why = get_provider(name).available()
        out[name] = {"available": ok, "detail": why, "paid": get_provider(name).paid}
    out["external"] = {"available": True, "paid": False,
                       "detail": "Generate a clip with any tool, then call register_clip(project, shot, path_or_url)."}
    return out


__all__ = ["GenerationResult", "Provider", "ProviderError", "ShotRequest", "get_provider", "register_provider",
           "provider_status"]
