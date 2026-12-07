"""Visual Inspection: frame-level defects, measured; plus an optional Claude vision review."""

from __future__ import annotations

import numpy as np

from .. import media
from ..config import ASPECTS
from ..llm import LLMUnavailable
from .base import Agent, AgentReport, Context, Finding, Objection, Recommendation

BLUR_T = 25.0  # variance of Laplacian at 320 px wide

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "brief_match": {"type": "integer", "description": "0-100: how well the frames match the brief"},
        "issues": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "time": {"type": "number"},
                "kind": {"type": "string", "enum": ["wrong_content", "anatomy", "garbled_text", "artifact",
                                                    "continuity", "unsuitable_for_audience", "other"]},
                "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                "description": {"type": "string"}},
            "required": ["time", "kind", "severity", "description"], "additionalProperties": False}}},
    "required": ["brief_match", "issues"], "additionalProperties": False,
}


class VisualInspection(Agent):
    name = "visual_inspection"
    role = "Black, frozen, flickering, blurry or glitching frames; technical spec; vision review"

    def inspect(self, ctx: Context, semantic: bool = True) -> AgentReport:
        A, F = ctx.analysis, []
        dur = A.info["duration"]
        for s, e in A.black:
            span, d = A.shot_for(s, e), e - s
            sev = "high" if d >= 0.5 else "medium"
            if (s <= 0.05 or abs(e - dur) <= 0.05) and d < 0.6:
                sev = "low"  # a short fade at the very start or end is usually intentional
            F.append(Finding(self.name, "black_frames", sev, f"Black frames for {d:.2f}s at {s:.2f}-{e:.2f}s.",
                             span.shot_id, s, e, {"duration": round(d, 3)}))
        for s, e in A.freeze:
            if any(min(e, be) - max(s, bs) > 0.5 * (e - s) for bs, be in A.black):
                continue
            span, d = A.shot_for(s, e), e - s
            F.append(Finding(self.name, "frozen_frames", "high" if d >= 2 else "medium",
                             f"Picture frozen for {d:.2f}s at {s:.2f}-{e:.2f}s.", span.shot_id, s, e,
                             {"duration": round(d, 3)}))
        flicker_by_cuts: set[str] = set()
        if len(A.spans) > 1:
            inside: dict[str, list[float]] = {}
            for t in A.cuts:
                if not A.near_boundary(t, 0.35) and not any(bs - 0.3 <= t <= be + 0.3 for bs, be in A.black):
                    inside.setdefault(A.span_at(t).shot_id, []).append(t)
            for sid, ts in inside.items():
                span = next(s for s in A.spans if s.shot_id == sid)
                if len(ts) >= 3:  # many jumps in one shot = the whole picture is pulsing, not one glitch
                    flicker_by_cuts.add(sid)
                    F.append(Finding(self.name, "flicker", "high", f"Shot {sid}: the picture jumps {len(ts)} times "
                                     "(strong flicker or strobing).", sid, span.start, span.end, {"jumps": len(ts)}))
                    continue
                for t in ts:
                    F.append(Finding(self.name, "glitch_cut", "medium", f"Sudden jump at {t:.2f}s inside shot "
                                     f"{sid} (morph or glitch).", sid, t, t))
        ex = A.exposure
        for span in A.spans:
            idx = A.frame_idx(span)
            if idx.size < 6:
                continue
            mean = ex["mean"][idx]
            d = np.diff(mean)
            near_cut = np.array([any(abs(A.times[i] - c) < 0.4 for c in A.cuts) or mean[k] < 12
                                 for k, i in enumerate(idx[:-1])])
            big = (np.abs(d) > 6) & ~near_cut
            flips = int(sum(1 for k in range(len(d) - 1) if big[k] and big[k + 1] and np.sign(d[k]) != np.sign(d[k + 1])))
            rate = flips / max(1, len(d))
            if flips >= 2 and rate > 0.08 and span.shot_id not in flicker_by_cuts:
                F.append(Finding(self.name, "flicker", "high" if rate > 0.25 else "medium",
                                 f"Shot {span.shot_id}: brightness flickers ({flips} flips).", span.shot_id,
                                 span.start, span.end, {"flips": flips, "rate": round(rate, 3)}))
            lit = [i for i in idx if ex["contrast"][i] > 12 and ex["mean"][i] > 12]
            if len(lit) >= 2:
                sharp = float(np.median(A.sharpness[lit]))
                if sharp < BLUR_T:
                    F.append(Finding(self.name, "blurry", "high" if sharp < BLUR_T / 3 else "medium",
                                     f"Shot {span.shot_id} is soft or blurry (sharpness {sharp:.0f}).", span.shot_id,
                                     span.start, span.end, {"sharpness": round(sharp, 1)}))
        if A.bpp is not None and A.bpp < 0.012:
            F.append(Finding(self.name, "compression", "high" if A.bpp < 0.006 else "medium",
                             f"Very low bitrate ({A.bpp:.4f} bits/pixel): expect blocky compression artifacts.",
                             metrics={"bits_per_pixel": A.bpp}))
        if A.info["fps"] and A.info["fps"] < 23.5:
            F.append(Finding(self.name, "low_fps", "medium", f"Frame rate is only {A.info['fps']:.1f} fps."))
        if ctx.version:
            frame = (ctx.project.get("post") or {}).get("frame")
            w, h = frame if frame else ASPECTS.get(ctx.project["aspect"], (0, 0))
            if w and (A.info["width"], A.info["height"]) != (w, h):
                F.append(Finding(self.name, "resolution_mismatch", "low",
                                 f"Video is {A.info['width']}x{A.info['height']}, project expects {w}x{h}."))
        mode = "measured"
        if semantic and ctx.llm.available():
            mode = self._semantic(ctx, F) or mode
        score = 100 - sum({"low": 3, "medium": 8, "high": 20, "critical": 40}[f.severity] for f in F)
        return AgentReport(self.name, mode, f"Frame check: {len(F)} issues.", score=max(0, score), findings=F,
                           data={"semantic_checked": ctx.semantic_checked, "brief_match": ctx.brief_match})

    def _semantic(self, ctx: Context, F: list[Finding]) -> str | None:
        A = ctx.analysis
        try:
            png, times = media.contact_sheet(A.path, count=12, cols=4)
            shots = "\n".join(f"{s.shot_id} {s.start:.1f}-{s.end:.1f}s: {(ctx.shot(s.shot_id) or {}).get('description', '')}"
                              for s in A.spans)
            brief = (ctx.project.get("brief") or {}).get("optimized_prompt") or ctx.project["idea"]
            prompt = (f"Brief: {brief}\nAudience: {(ctx.project.get('brief') or {}).get('audience', 'general')}\n"
                      f"Shots:\n{shots}\nThe image is a contact sheet; each tile is labelled with its time in "
                      f"seconds ({', '.join(f'{t:.1f}' for t in times)}). Find real mistakes only: wrong content, "
                      "broken anatomy, garbled text, visual artifacts, continuity breaks, anything unsuitable for the "
                      "audience. Do not invent problems.")
            data = ctx.llm_json(self.name, system="You are the Visual Inspection agent of a video studio. Be strict "
                                       "and specific.", prompt=prompt, schema=REVIEW_SCHEMA, images=[png])
        except (LLMUnavailable, media.MediaError):
            return None
        ctx.semantic_checked = True
        ctx.brief_match = float(max(0, min(100, data.get("brief_match", 0))))
        for it in data.get("issues", []):
            t = float(it.get("time", 0))
            span = A.span_at(t)
            F.append(Finding(self.name, "semantic", it.get("severity", "medium"),
                             f"{it.get('kind', 'issue')}: {it.get('description', '')}", span.shot_id, t, t,
                             {"kind": it.get("kind"), "source": "claude-vision"}))
        return "measured+llm"

    def challenge(self, rec: Recommendation, ctx: Context) -> Objection | None:
        """A trim that throws away most of a shot is worse than a new take."""
        if rec.action != "trim_shot" or not ctx.analysis:
            return None
        span = next((s for s in ctx.analysis.spans if s.shot_id == rec.shot_id), None)
        if not span:
            return None
        start = float(rec.params.get("start") or 0)
        end = rec.params.get("end")
        keep = (float(end) if end is not None else span.duration) - start
        if keep < 0.5 * span.duration:
            shot = ctx.shot(rec.shot_id)
            alt = (Recommendation("regenerate_shot", rec.category, "Trim would cut more than half the shot",
                                  self.name, rec.shot_id, {}, severity=rec.severity)
                   if shot and shot.get("regenerable") else None)
            return Objection(self.name, f"Trim keeps only {keep:.1f}s of {span.duration:.1f}s.", alt, veto=False)
        return None
