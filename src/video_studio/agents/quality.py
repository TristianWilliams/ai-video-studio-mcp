"""Quality Control: one score from 1 to 100, with the weakest areas always named.

The studio never calls a video perfect. Without a semantic (vision) review the
score is capped, an open high-severity issue caps it below the default target,
and the report always lists what was not verified.
"""

from __future__ import annotations

from ..config import SCORE_WEIGHTS, UNVERIFIED_SEMANTIC_CAP
from .base import SEVERITY_WEIGHT, Agent, AgentReport, Context, Finding

AREA_OF = {
    "visual_inspection": "visual", "audio": "audio", "character": "consistency", "editing": "editing",
    "cinematography": "cinematography",
}


class QualityControl(Agent):
    name = "quality_control"
    role = "Scores the video 1-100 and names its weakest areas"

    def score(self, ctx: Context, findings: list[Finding]) -> AgentReport:
        sub = {k: 100.0 for k in SCORE_WEIGHTS}
        for f in findings:
            area = "brief" if f.category in ("semantic", "missing_shot", "duration") else AREA_OF.get(f.agent)
            if area:
                sub[area] -= SEVERITY_WEIGHT.get(f.severity, 8) * (1.5 if f.severity in ("high", "critical") else 1)
        if ctx.brief_match is not None:
            sub["brief"] = (sub["brief"] + ctx.brief_match) / 2
        sub = {k: round(max(0.0, min(100.0, v)), 1) for k, v in sub.items()}
        total = sum(sub[k] * w for k, w in SCORE_WEIGHTS.items()) / sum(SCORE_WEIGHTS.values())
        caps, unverified = [], []
        if not ctx.semantic_checked:
            unverified.append("Nobody checked that the picture shows the right things (no vision review). "
                              "Watch it, or enable Claude (ANTHROPIC_API_KEY) for an automatic review.")
            caps.append((UNVERIFIED_SEMANTIC_CAP, "semantic content not verified"))
        if any(f.severity == "critical" for f in findings):
            caps.append((49, "a critical issue is open"))
        elif any(f.severity == "high" for f in findings):
            caps.append((79, "a high-severity issue is open"))
        sources = {t.get("source") for t in ctx.store.takes(ctx.project["id"])} if ctx.version else set()
        if "local" in sources:
            unverified.append("Some shots are storyboard animatics from the local renderer, not final footage.")
        unverified.append("Lip sync, voice quality and music taste are not measured.")
        total = min([total] + [c for c, _ in caps])
        total = round(max(1.0, min(100.0, total)), 1)
        weakest = sorted(sub.items(), key=lambda kv: kv[1])[:3]
        return AgentReport(self.name, "measured", f"Score {total}/100.", score=total,
                           data={"subscores": sub, "weights": SCORE_WEIGHTS,
                                 "weakest_areas": [{"area": k, "score": v} for k, v in weakest],
                                 "caps": [{"cap": c, "reason": r} for c, r in caps], "unverified": unverified,
                                 "open_issues": {s: sum(1 for f in findings if f.severity == s)
                                                 for s in ("critical", "high", "medium", "low")}})
