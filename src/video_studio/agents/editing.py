"""Editing: coverage, pacing, total length, trims and transitions."""

from __future__ import annotations

from .base import Agent, AgentReport, Context, Finding, Objection, Recommendation

EDGE = 0.6  # a defect this close to a shot's start or end can be trimmed off


def trim_params(span_start: float, span_end: float, t0: float, t1: float, min_keep: float = 1.0) -> dict | None:
    """Shot-relative trim that removes a defect at the head or tail, or None if it is mid-shot."""
    length = span_end - span_start
    rel0, rel1 = t0 - span_start, t1 - span_start
    if rel0 <= EDGE and length - rel1 >= min_keep:
        return {"start": round(rel1 + 0.05, 3), "end": None}
    if length - rel1 <= EDGE and rel0 >= min_keep:
        return {"start": 0.0, "end": round(rel0 - 0.05, 3)}
    return None


class Editing(Agent):
    name = "editing"
    role = "Story flow, pacing, total length, trims and transitions"

    def review_plan(self, ctx: Context) -> AgentReport:
        findings, patches = [], []
        for s in ctx.shots:
            if s["duration"] < 1.5 or s["duration"] > 12:
                new = min(12.0, max(1.5, s["duration"]))
                patches.append({"shot_id": s["shot_id"], "field": "duration", "value": new,
                                "reason": "Shots under 1.5s feel like glitches; over 12s most models drift"})
                findings.append(Finding(self.name, "pacing", "low", f"{s['shot_id']} length {s['duration']}s "
                                        f"clamped to {new}s.", s["shot_id"]))
        return AgentReport(self.name, "rules", f"Pacing review: {len(findings)} notes.",
                           score=100 - 4 * len(findings), findings=findings, patches=patches)

    def inspect(self, ctx: Context) -> AgentReport:
        A, F = ctx.analysis, []
        missing = [s["shot_id"] for s in ctx.shots if not s.get("current_take")]
        for sid in missing:
            F.append(Finding(self.name, "missing_shot", "critical", f"Shot {sid} has no clip.", sid))
        target = float(ctx.project["target_seconds"])
        dur = A.info["duration"]
        off = abs(dur - target) / max(target, 0.1)
        if ctx.version and off > 0.15:
            F.append(Finding(self.name, "duration", "medium" if off > 0.25 else "low",
                             f"Video is {dur:.1f}s; the target is {target:.0f}s.", metrics={"off_ratio": round(off, 3)}))
        planned = {s["shot_id"]: s["duration"] for s in ctx.shots}
        for span in A.spans:
            p = planned.get(span.shot_id)
            if p and abs(span.duration - p) / p > 0.4:
                F.append(Finding(self.name, "pacing", "low", f"Shot {span.shot_id} runs {span.duration:.1f}s; planned "
                                 f"{p:.1f}s.", span.shot_id, span.start, span.end))
            if span.duration < 1.0 and len(A.spans) > 1:
                F.append(Finding(self.name, "pacing", "low", f"Shot {span.shot_id} is only {span.duration:.2f}s.",
                                 span.shot_id, span.start, span.end))
        score = 100 - sum({"low": 3, "medium": 10, "high": 20, "critical": 40}[f.severity] for f in F)
        return AgentReport(self.name, "measured", f"Edit check: {len(F)} issues.", score=max(0, score), findings=F)

    def challenge(self, rec: Recommendation, ctx: Context) -> Objection | None:
        """Prefer a cheap trim over re-generating a whole shot when the defect sits at its edge."""
        if rec.action != "regenerate_shot" or rec.category not in ("black_frames", "frozen_frames") or not ctx.analysis:
            return None
        f = next((f for f in ctx.findings if f.category == rec.category and f.shot_id == rec.shot_id
                  and f.t_start is not None), None)
        span = next((s for s in ctx.analysis.spans if s.shot_id == rec.shot_id), None)
        if not f or not span:
            return None
        tp = trim_params(span.start, span.end, f.t_start, f.t_end)
        if tp:
            return Objection(self.name, "The defect is at the edge of the shot; trimming it is free and keeps the "
                             "rest of a good take.",
                             Recommendation("trim_shot", rec.category, "Trim the bad frames off the shot edge",
                                            self.name, rec.shot_id, tp, severity=rec.severity))
        return None
