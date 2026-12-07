"""Shared types for the agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..analysis import Analysis
    from ..llm import LLM
    from ..store import Store

SEVERITY_WEIGHT = {"low": 3, "medium": 8, "high": 20, "critical": 40}
SEVERITIES = ("low", "medium", "high", "critical")


@dataclass
class Finding:
    agent: str
    category: str
    severity: str
    message: str
    shot_id: str | None = None
    t_start: float | None = None
    t_end: float | None = None
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("t_start", "t_end"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 3)
        d["metrics"] = _plain(d["metrics"])
        return d


@dataclass
class Recommendation:
    action: str
    category: str
    reason: str
    proposed_by: str
    shot_id: str | None = None
    params: dict = field(default_factory=dict)
    priority: float = 0.0
    est_cost: float = 0.0
    severity: str = "medium"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["params"] = _plain(d["params"])
        d["priority"] = round(d["priority"], 3)
        return d


@dataclass
class Objection:
    by: str
    reason: str
    alternative: Recommendation | None = None
    veto: bool = False

    def to_dict(self) -> dict:
        return {"by": self.by, "reason": self.reason, "veto": self.veto,
                "alternative": self.alternative.to_dict() if self.alternative else None}


@dataclass
class AgentReport:
    agent: str
    mode: str  # measured | rules | llm | measured+llm
    summary: str
    score: float | None = None
    findings: list[Finding] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)
    patches: list[dict] = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"agent": self.agent, "mode": self.mode, "summary": self.summary,
                "score": None if self.score is None else round(self.score, 1),
                "findings": [f.to_dict() for f in self.findings],
                "recommendations": [r.to_dict() for r in self.recommendations],
                "patches": _plain(self.patches), "data": _plain(self.data)}


@dataclass
class Context:
    store: "Store"
    project: dict
    shots: list[dict]
    llm: "LLM"
    version: dict | None = None
    analysis: "Analysis | None" = None
    provider: str | None = None
    findings: list[Finding] = field(default_factory=list)
    semantic_checked: bool = False
    brief_match: float | None = None
    llm_usage: list[dict] = field(default_factory=list)

    def shot(self, shot_id: str | None) -> dict | None:
        return next((s for s in self.shots if s["shot_id"] == shot_id), None)

    def remaining_budget(self) -> float:
        return round(self.project["budget_usd"] - self.store.spent(self.project["id"]), 4)

    def record_llm(self, agent: str, usage: dict) -> None:
        self.llm_usage.append({"agent": agent, **usage})
        self.store.add_cost(self.project["id"], "anthropic", f"{agent} reasoning", usage.get("usd", 0.0),
                            units=usage.get("input_tokens", 0) + usage.get("output_tokens", 0), unit="tokens",
                            estimated=bool(usage.get("estimated_price")))

    def llm_json(self, agent: str, **kw: Any) -> dict:
        """One Claude call, checked against the project budget first and recorded after (even if it failed)."""
        from ..llm import LLMUnavailable
        if not self.llm.available():
            raise LLMUnavailable("No Anthropic credentials configured")
        est = self.llm.estimate(kw.get("prompt", ""), kw.get("images"), kw.get("max_tokens", 8000),
                                kw.get("system", ""), kw.get("schema"))
        left = self.remaining_budget()
        if est > left + 1e-9:
            raise LLMUnavailable(f"budget: a Claude call needs about ${est:.2f} and ${max(0, left):.2f} is left")
        try:
            data, usage = self.llm.json(**kw)
        except LLMUnavailable as e:
            if e.usage:
                self.record_llm(agent, e.usage)
            raise
        self.record_llm(agent, usage)
        return data


class Agent:
    name = "agent"
    role = ""

    def challenge(self, rec: Recommendation, ctx: Context) -> Objection | None:
        """Look at another agent's recommendation and object if it is a bad idea."""
        return None


def _plain(x: Any) -> Any:
    """Make numpy values JSON-safe."""
    import numpy as np
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x
