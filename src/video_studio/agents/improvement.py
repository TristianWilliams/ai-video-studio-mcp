"""Improvement: turns findings into the cheapest correction likely to work.

It ranks each possible fix by severity x learned success rate x cost, never
proposes regenerating the whole video, and escalates (trim -> regenerate) when a
fix has already failed for that shot.
"""

from __future__ import annotations

from ..config import LOUDNESS_TARGET_LUFS
from ..llm import LLMUnavailable
from .base import SEVERITY_WEIGHT, Agent, AgentReport, Context, Finding, Recommendation
from .editing import trim_params

ACTIONS: dict[str, list[str]] = {
    "black_frames": ["trim_shot", "regenerate_shot"],
    "frozen_frames": ["trim_shot", "regenerate_shot"],
    "glitch_cut": ["regenerate_shot", "trim_shot"],
    "flicker": ["deflicker_shot", "regenerate_shot"],
    "blurry": ["sharpen_shot", "regenerate_shot"],
    "overexposed": ["exposure_fix_shot", "regenerate_shot"],
    "underexposed": ["exposure_fix_shot", "regenerate_shot"],
    "flat_look": ["exposure_fix_shot"],
    "camera_shake": ["stabilize_shot", "regenerate_shot"],
    "consistency": ["color_match_shot", "regenerate_shot"],
    "compression": ["regenerate_shot"],
    "semantic": ["regenerate_shot"],
    "missing_shot": ["regenerate_shot"],
    "loudness": ["normalize_audio"],
    "true_peak": ["limit_audio"],
    "clipping": ["declip_audio"],
    "silence": ["add_music_bed"],
    "no_audio": ["add_music_bed"],
    "audio_jump": ["crossfade_transitions", "normalize_audio"],
    "dc_offset": ["highpass_audio"],
    "av_length": ["reassemble"],
}

PROMPT_FIX = {
    "black_frames": "continuous action from the very first frame",
    "frozen_frames": "continuous natural motion until the last frame",
    "glitch_cut": "single continuous shot, no cuts, no morphing",
    "flicker": "stable, even lighting, no flicker",
    "blurry": "sharp focus, crisp detail",
    "overexposed": "balanced exposure, no blown highlights",
    "underexposed": "well lit, balanced exposure",
    "camera_shake": "steady camera on a tripod",
    "consistency": "same character design, colours and lighting as the other shots",
    "compression": "high detail, clean image",
}

SHOT_LEVEL = {"trim_shot", "deflicker_shot", "stabilize_shot", "sharpen_shot", "exposure_fix_shot", "color_match_shot",
              "regenerate_shot"}
POST_LEVEL = {"normalize_audio", "limit_audio", "declip_audio", "add_music_bed", "crossfade_transitions",
              "highpass_audio", "reassemble"}

PROMPT_SCHEMA = {
    "type": "object",
    "properties": {"prompts": {"type": "array", "items": {
        "type": "object", "properties": {"shot_id": {"type": "string"}, "prompt": {"type": "string"}},
        "required": ["shot_id", "prompt"], "additionalProperties": False}}},
    "required": ["prompts"], "additionalProperties": False,
}


class Improvement(Agent):
    name = "improvement"
    role = "Chooses corrections for each mistake, cheapest effective fix first"

    def recommend(self, ctx: Context, findings: list[Finding]) -> AgentReport:
        pid = ctx.project["id"]
        past = ctx.store.corrections(pid)
        failed = {(c["category"], c["shot_id"], c["action"]) for c in past if c["outcome"] == "failed"}
        post = ctx.project.get("post") or {}
        best: dict[tuple, Recommendation] = {}
        skipped = []
        for f in findings:
            if f.severity == "low" and f.category not in ("dc_offset", "audio_jump", "flat_look"):
                continue
            for action in ACTIONS.get(f.category, []):
                if (f.category, f.shot_id, action) in failed:
                    continue
                rec = self._build(ctx, f, action, post)
                if rec is None:
                    continue
                rate, n = ctx.store.success_rate(f.category, action)
                cost = 1.0
                if action == "regenerate_shot":
                    remaining = max(0.01, ctx.remaining_budget())
                    cost = 0.5 + min(1.0, rec.est_cost / remaining)
                rec.priority = SEVERITY_WEIGHT[f.severity] * rate / cost
                key = (f.category, f.shot_id) if action in SHOT_LEVEL else (action,)
                if key not in best or rec.priority > best[key].priority:
                    best[key] = rec
                break
            else:
                if ACTIONS.get(f.category):
                    skipped.append(f"{f.category} on {f.shot_id or 'video'}: every known fix already failed")
        recs = sorted(best.values(), key=lambda r: -r.priority)
        # One shot-level change per shot per round, so outcomes can be measured cleanly.
        seen, final = set(), []
        for r in recs:
            if r.action in SHOT_LEVEL and r.shot_id in seen:
                continue
            if r.action in SHOT_LEVEL:
                seen.add(r.shot_id)
            final.append(r)
        mode = "rules"
        if ctx.llm.available() and any(r.action == "regenerate_shot" for r in final):
            mode = self._llm_prompts(ctx, final, findings) or mode
        return AgentReport(self.name, mode, f"{len(final)} corrections proposed.", recommendations=final,
                           data={"skipped": skipped})

    def _build(self, ctx: Context, f: Finding, action: str, post: dict) -> Recommendation | None:
        shot = ctx.shot(f.shot_id) if f.shot_id else None
        reason = f.message
        if action in SHOT_LEVEL and not shot:
            return None
        if action == "regenerate_shot":
            if not shot.get("regenerable") or not ctx.provider:
                return None
            from ..providers import get_provider
            est = 0.0 if ctx.provider == "external" else get_provider(ctx.provider).estimate_cost(shot["duration"])
            add = PROMPT_FIX.get(f.category, "")
            return Recommendation(action, f.category, reason, self.name, f.shot_id,
                                  {"prompt_addition": add, "provider": ctx.provider}, est_cost=est, severity=f.severity)
        if action == "trim_shot":
            span = next((s for s in ctx.analysis.spans if s.shot_id == f.shot_id), None) if ctx.analysis else None
            if not span or f.t_start is None:
                return None
            tp = trim_params(span.start, span.end, f.t_start, f.t_end)
            return Recommendation(action, f.category, reason, self.name, f.shot_id, tp, severity=f.severity) if tp else None
        if action == "exposure_fix_shot":
            params = {"overexposed": {"brightness": -0.06, "contrast": 0.95, "gamma": 0.9},
                      "underexposed": {"brightness": 0.08, "gamma": 1.2},
                      "flat_look": {"contrast": 1.15}}.get(f.category, {})
            return Recommendation(action, f.category, reason, self.name, f.shot_id, params, severity=f.severity)
        if action == "color_match_shot":
            m = f.metrics
            return Recommendation(action, f.category, reason, self.name, f.shot_id,
                                  {"brightness": m.get("brightness_shift", 0.0),
                                   "saturation": m.get("saturation_ratio", 1.0)}, severity=f.severity)
        if action in ("deflicker_shot", "stabilize_shot", "sharpen_shot"):
            return Recommendation(action, f.category, reason, self.name, f.shot_id, {}, severity=f.severity)
        # version-level audio and assembly fixes; skip ones already switched on
        already = {"normalize_audio": post.get("normalize_lufs") is not None, "limit_audio": post.get("limiter"),
                   "declip_audio": post.get("declip"), "add_music_bed": post.get("music_bed_db") is not None,
                   "crossfade_transitions": post.get("transition") == "fade", "highpass_audio": post.get("highpass"),
                   "reassemble": False}
        if already.get(action):
            return None
        params = {"normalize_audio": {"lufs": LOUDNESS_TARGET_LUFS}, "add_music_bed": {"db": -28}}.get(action, {})
        return Recommendation(action, f.category, reason, self.name, None, params, severity=f.severity)

    def _llm_prompts(self, ctx: Context, recs: list[Recommendation], findings: list[Finding]) -> str | None:
        regen = [r for r in recs if r.action == "regenerate_shot"]
        lines = []
        for r in regen:
            s = ctx.shot(r.shot_id)
            probs = "; ".join(f.message for f in findings if f.shot_id == r.shot_id)
            lines.append(f"{r.shot_id}: current prompt: {s.get('prompt')}\n   problems: {probs}")
        try:
            data = ctx.llm_json(
                self.name, system="You are the Improvement agent of a video studio. Rewrite text-to-video prompts so the "
                       "listed problems do not happen again. Keep the story, characters and style.",
                prompt="Rewrite each prompt:\n" + "\n".join(lines), schema=PROMPT_SCHEMA)
        except LLMUnavailable:
            return None
        new = {p["shot_id"]: p["prompt"] for p in data.get("prompts", [])}
        for r in regen:
            if new.get(r.shot_id):
                r.params["prompt"] = new[r.shot_id]
        return "llm"
