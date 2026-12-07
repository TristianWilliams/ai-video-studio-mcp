"""Director: turns an idea into a clear brief, a story and a shot list."""

from __future__ import annotations

import math
import re

from ..llm import LLMUnavailable
from .base import Agent, AgentReport, Context, Finding

TONES = {
    "funny": "playful and funny", "silly": "silly and playful", "scary": "spooky but gentle", "spooky": "spooky but gentle",
    "epic": "epic and grand", "calm": "calm and soothing", "relax": "calm and soothing", "sad": "gentle and emotional",
    "happy": "bright and cheerful", "mystery": "mysterious", "adventure": "adventurous", "dramatic": "dramatic",
    "romantic": "warm and romantic", "action": "energetic", "learn": "clear and friendly", "explain": "clear and friendly",
}
KID_WORDS = ("kid", "kids", "child", "children", "toddler", "preschool", "family", "cartoon", "nursery", "baby")
NEGATIVE = ["blurry", "low quality", "distorted faces", "extra limbs", "warped hands", "flicker", "jump cuts",
            "morphing", "on-screen text", "watermark", "logo"]

BRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "logline": {"type": "string"}, "subject": {"type": "string"}, "audience": {"type": "string"},
        "tone": {"type": "string"}, "style": {"type": "string"}, "setting": {"type": "string"},
        "optimized_prompt": {"type": "string"}, "negative_prompt": {"type": "string"},
        "beats": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["logline", "subject", "audience", "tone", "style", "setting", "optimized_prompt",
                 "negative_prompt", "beats"],
    "additionalProperties": False,
}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"shots": {"type": "array", "items": {
        "type": "object",
        "properties": {"scene": {"type": "integer"}, "description": {"type": "string"},
                       "duration": {"type": "number"}, "characters": {"type": "array", "items": {"type": "string"}}},
        "required": ["scene", "description", "duration", "characters"], "additionalProperties": False}}},
    "required": ["shots"], "additionalProperties": False,
}

SYSTEM = ("You are the Director agent in an AI video production studio. You write briefs and shot lists that "
          "text-to-video models can follow: concrete, visual, one clear action per shot, consistent characters. "
          "Keep content suitable for the stated audience.")


def split_beats(idea: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|;\s*|\s+then\s+|,\s*and then\s+|\s+after that\s+", idea.strip())
    out = []
    for p in parts:
        p = re.sub(r"^(?:and then|then|and|so|next|finally)\s+", "", p.strip(" .!?,"), flags=re.I)
        if len(p) > 3:
            out.append(p[0].upper() + p[1:])
    return out


class Director(Agent):
    name = "director"
    role = "Prompt optimisation, story structure and the shot list"

    # ----- prompt -----
    def optimize(self, ctx: Context) -> AgentReport:
        p = ctx.project
        chars = ctx.project.get("characters") or []
        if ctx.llm.available():
            try:
                prompt = (f"Idea: {p['idea']}\nStyle wish: {p.get('style') or 'none given'}\n"
                          f"Target length: {p['target_seconds']} seconds, aspect {p['aspect']}\n"
                          f"Characters: {chars or 'none defined'}\n"
                          "Write the production brief. optimized_prompt is one paragraph a video model can follow. "
                          "beats are the story beats in order, one sentence each.")
                data = ctx.llm_json(self.name, system=SYSTEM, prompt=prompt, schema=BRIEF_SCHEMA)
                return AgentReport(self.name, "llm", "Brief written with Claude.", data={"brief": data})
            except LLMUnavailable as e:
                note = f"Claude unavailable ({e}); used rules."
        else:
            note = "Rules mode (no Claude credentials)."
        return AgentReport(self.name, "rules", note, data={"brief": self.rules_brief(p)})

    def rules_brief(self, p: dict) -> dict:
        idea = re.sub(r"\s+", " ", p["idea"]).strip()
        low = idea.lower()
        tone = next((v for k, v in TONES.items() if k in low), "engaging")
        kids = any(re.search(rf"\b{w}", low) for w in KID_WORDS)
        audience = "kids and families" if kids else "general audience"
        style = p.get("style") or ("bright colourful 3D animation" if kids else "cinematic, natural light, high detail")
        negative = NEGATIVE + (["violence", "scary imagery", "weapons"] if kids else [])
        beats = split_beats(idea) or [idea]
        subject = beats[0][:120]
        setting_m = re.search(r"\b(?:in|at|on|inside|under|through)\s+(?:a|an|the)?\s*([\w\s'-]{3,40})", idea, re.I)
        setting = setting_m.group(1).strip() if setting_m else ""
        optimized = (f"{style}. {idea.rstrip('.')}. Tone: {tone}. Audience: {audience}. "
                     "Keep characters, colours and lighting consistent from shot to shot; one continuous action "
                     "per shot; smooth natural motion; no on-screen text or watermarks.")
        return {"logline": idea[:160], "subject": subject, "audience": audience, "tone": tone, "style": style,
                "setting": setting, "optimized_prompt": optimized, "negative_prompt": ", ".join(negative),
                "beats": beats}

    # ----- shot list -----
    def plan(self, ctx: Context) -> AgentReport:
        p = ctx.project
        brief = p.get("brief") or self.rules_brief(p)
        target = float(p["target_seconds"])
        if ctx.llm.available():
            try:
                prompt = (f"Brief: {brief}\nTarget total length: {target} seconds. Make 3 to 12 shots, each 2-10 "
                          "seconds, durations adding up to the target. description = what the camera sees, one "
                          "action. characters = names from the brief that appear in the shot.")
                data = ctx.llm_json(self.name, system=SYSTEM, prompt=prompt, schema=PLAN_SCHEMA)
                shots = self._finish(data["shots"], target)
                if shots:
                    return AgentReport(self.name, "llm", f"Planned {len(shots)} shots with Claude.",
                                       data={"shots": shots})
            except (LLMUnavailable, KeyError, TypeError) as e:
                note = f"Claude plan failed ({e}); used rules."
        else:
            note = "Rules mode."
        shots = self.rules_plan(brief, target)
        return AgentReport(self.name, "rules", f"{note} Planned {len(shots)} shots.", data={"shots": shots})

    def rules_plan(self, brief: dict, target: float) -> list[dict]:
        beats = list(brief.get("beats") or [brief.get("subject", "the scene")])
        lo = max(3, math.ceil(target / 10))
        hi = max(lo, min(12, int(target // 1.5)))
        n = max(lo, min(hi, len(beats) + 2))
        setting = brief.get("setting")
        story: list[str] = [f"Establishing wide view of {setting}: {beats[0]}" if setting
                            else f"Establishing wide view of the world: {beats[0]}"]
        story += beats
        extra = 0
        while len(story) < n - 1:
            story.append(f"Closer view: {beats[extra % len(beats)]}")
            extra += 1
        story = story[: n - 1]
        story.append(f"Closing moment: {beats[-1]}, ending on a calm final image")
        raw = [{"scene": 1 + (i * 3) // n, "description": d, "duration": target / n, "characters": []}
               for i, d in enumerate(story)]
        return self._finish(raw, target)

    @staticmethod
    def _finish(shots: list[dict], target: float) -> list[dict]:
        shots = [s for s in shots if str(s.get("description", "")).strip()][:12]
        if not shots:
            return []
        total = sum(max(0.5, float(s.get("duration") or 4)) for s in shots)
        scale = target / total if total else 1
        out = []
        for i, s in enumerate(shots):
            dur = round(max(1.5, min(12.0, float(s.get("duration") or 4) * scale)) * 2) / 2
            out.append({"shot_id": f"s{i + 1:02d}", "scene": int(s.get("scene") or 1), "idx": i,
                        "description": str(s["description"]).strip(), "duration": dur,
                        "characters": [str(c) for c in s.get("characters") or []]})
        return out

    # ----- plan review -----
    def review_plan(self, ctx: Context) -> AgentReport:
        shots, target = ctx.shots, float(ctx.project["target_seconds"])
        findings, patches = [], []
        if len(shots) < 3:
            findings.append(Finding(self.name, "story", "medium", "Fewer than 3 shots: no room for a beginning, "
                                    "middle and end."))
        if shots and not re.search(r"establish|wide|introduc", shots[0]["description"], re.I):
            findings.append(Finding(self.name, "story", "low", "First shot does not establish the setting.",
                                    shots[0]["shot_id"]))
        total = sum(s["duration"] for s in shots)
        if shots and total > 0 and abs(total - target) > 0.1 * target:
            scale = target / total
            for s in shots:
                new = round(max(1.5, min(12, s["duration"] * scale)) * 2) / 2
                if new != s["duration"]:
                    patches.append({"shot_id": s["shot_id"], "field": "duration", "value": new,
                                    "reason": f"Fit total length to the {target:.0f}s target"})
            findings.append(Finding(self.name, "duration", "low", f"Plan totals {total:.1f}s vs target {target:.0f}s;"
                                    " rescaled."))
        score = 100 - sum({"low": 5, "medium": 15}.get(f.severity, 25) for f in findings)
        return AgentReport(self.name, "rules", f"Story review: {len(findings)} notes.", score=max(0, score),
                           findings=findings, patches=patches)


def compose_prompt(project: dict, shot: dict) -> str:
    """The text a video model receives for one shot."""
    brief = project.get("brief") or {}
    chars = {c["name"].lower(): c for c in project.get("characters") or []}
    parts = [f"{shot.get('shot_size') or 'Medium shot'}, {shot.get('camera') or 'static camera'}",
             shot["description"].rstrip(".")]
    for name in shot.get("characters") or []:
        c = chars.get(name.lower())
        if c:
            parts.append(f"{c['name']}: {c['description']}")
    if shot.get("lighting"):
        parts.append(shot["lighting"])
    style = brief.get("style") or project.get("style")
    if style:
        parts.append(style)
    parts.append("single continuous shot, consistent characters and colours")
    return ". ".join(p for p in parts if p) + "."
