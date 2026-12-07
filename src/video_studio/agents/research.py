"""Research: a technique library, the studio's own track record, and (with a token) live model lists."""

from __future__ import annotations

from ..providers.base import ProviderError
from ..providers.replicate import list_text_to_video_models
from .base import Agent, AgentReport, Context, Finding, Objection, Recommendation

TECHNIQUES: dict[str, list[dict]] = {
    "black_frames": [
        {"technique": "Trim the black head or tail", "tool": "trim_shot", "how": "Cut the clip after the last black frame."},
        {"technique": "Re-generate the shot", "tool": "regenerate_shot", "how": "Ask for 'continuous action from the first frame'."}],
    "frozen_frames": [
        {"technique": "Trim the frozen part", "tool": "trim_shot", "how": "Models often stall in the last second; trim it."},
        {"technique": "Re-generate with explicit motion", "tool": "regenerate_shot",
         "how": "Name a continuous action and a camera move so the model keeps moving."}],
    "glitch_cut": [
        {"technique": "Re-generate as one continuous shot", "tool": "regenerate_shot",
         "how": "Add 'single continuous shot, no cuts, no morphing'; shorten the shot."},
        {"technique": "Trim around the jump", "tool": "trim_shot", "how": "Keep the clean half of the clip."}],
    "flicker": [
        {"technique": "ffmpeg deflicker", "tool": "deflicker_shot", "how": "deflicker=mode=pm:size=7 averages brightness."},
        {"technique": "Re-generate with stable lighting", "tool": "regenerate_shot", "how": "Add 'stable, even lighting'."}],
    "blurry": [
        {"technique": "Mild unsharp mask", "tool": "sharpen_shot", "how": "unsharp=5:5:0.7 helps soft focus, not motion blur."},
        {"technique": "Re-generate at higher resolution", "tool": "regenerate_shot", "how": "Ask for 'sharp focus, crisp detail'."}],
    "overexposed": [{"technique": "Lower exposure and gamma", "tool": "exposure_fix_shot", "how": "eq=brightness=-0.06:gamma=0.9"}],
    "underexposed": [{"technique": "Lift exposure and gamma", "tool": "exposure_fix_shot", "how": "eq=brightness=0.08:gamma=1.2"}],
    "flat_look": [{"technique": "Add contrast", "tool": "exposure_fix_shot", "how": "eq=contrast=1.15"}],
    "camera_shake": [
        {"technique": "ffmpeg deshake", "tool": "stabilize_shot", "how": "deshake crops slightly to remove jitter."},
        {"technique": "Re-generate with a locked-off camera", "tool": "regenerate_shot", "how": "Add 'tripod, steady camera'."}],
    "consistency": [
        {"technique": "Colour match to the other shots", "tool": "color_match_shot", "how": "eq brightness/saturation toward the reference."},
        {"technique": "Re-generate from the character bible", "tool": "regenerate_shot",
         "how": "Repeat the exact character description in every prompt; use a reference image with image-to-video models."}],
    "compression": [{"technique": "Re-export or re-generate at a higher bitrate", "tool": "regenerate_shot",
                     "how": "Filtering cannot restore detail lost to compression."}],
    "semantic": [{"technique": "Re-generate with a corrected prompt", "tool": "regenerate_shot",
                  "how": "State what must and must not appear; keep one action per shot."}],
    "loudness": [{"technique": "EBU R128 loudness normalisation", "tool": "normalize_audio", "how": "loudnorm=I=-14:TP=-1.5"}],
    "true_peak": [{"technique": "Brick-wall limiter", "tool": "limit_audio", "how": "alimiter at about -1 dBFS"}],
    "clipping": [{"technique": "Declip then limit", "tool": "declip_audio", "how": "adeclip rebuilds clipped peaks; then alimiter."}],
    "silence": [{"technique": "Soft background bed", "tool": "add_music_bed", "how": "Mix a quiet pad under silent gaps."}],
    "no_audio": [{"technique": "Add a background bed", "tool": "add_music_bed", "how": "Or add real music/voice-over with another tool."}],
    "audio_jump": [
        {"technique": "Crossfade the cuts", "tool": "crossfade_transitions", "how": "xfade/acrossfade 0.4s between shots."},
        {"technique": "Normalise loudness", "tool": "normalize_audio", "how": "Evens out level differences."}],
    "dc_offset": [{"technique": "High-pass filter", "tool": "highpass_audio", "how": "highpass=f=20"}],
}

PROMPT_TIPS = [
    "One clear action per shot; 4-8 seconds is the sweet spot for most text-to-video models.",
    "Repeat the full character description in every shot prompt; names alone are not remembered between shots.",
    "Put the camera move and shot size first, then the subject and action, then light and style.",
    "Use image-to-video with a reference frame when a character must look identical across shots.",
]


class Research(Agent):
    name = "research"
    role = "Finds the best known technique for each problem and checks the studio's track record"

    def advise(self, ctx: Context | None, query: str, store=None, live: bool = False) -> AgentReport:
        q = query.lower().strip()
        hits = {k: v for k, v in TECHNIQUES.items() if not q or q in k or any(q in t["technique"].lower() or
                                                                             q in t["how"].lower() for t in v)}
        st = store or (ctx.store if ctx else None)
        learned = []
        if st:
            for row in st.lessons():
                if not q or q in row["category"] or q in row["action"]:
                    n = row["successes"] + row["failures"]
                    learned.append({"category": row["category"], "action": row["action"], "trials": n,
                                    "success_rate": round(row["successes"] / n, 2) if n else None,
                                    "avg_score_gain": round(row["total_gain"] / n, 2) if n else None})
        data: dict = {"techniques": hits, "learned_results": learned, "prompt_tips": PROMPT_TIPS,
                      "recurring_mistakes": st.recurring_mistakes() if st else []}
        mode = "rules"
        if live:
            try:
                data["replicate_text_to_video_models"] = list_text_to_video_models()
                mode = "rules+live"
            except ProviderError as e:
                data["replicate_text_to_video_models"] = f"unavailable: {e}"
        return AgentReport(self.name, mode, f"{len(hits)} technique groups, {len(learned)} learned results.", data=data)

    def review_plan(self, ctx: Context) -> AgentReport:
        """Use past mistakes to harden the plan before anything is generated."""
        recurring = {r["category"]: r for r in ctx.store.recurring_mistakes(20)}
        additions = []
        if "flicker" in recurring:
            additions.append("stable even lighting")
        if "glitch_cut" in recurring or "frozen_frames" in recurring:
            additions.append("continuous motion from first to last frame")
        if "blurry" in recurring:
            additions.append("sharp focus")
        if "consistency" in recurring:
            additions.append("identical character design in every shot")
        findings = []
        if additions:
            findings.append(Finding(self.name, "lessons", "low", "Past projects had " + ", ".join(
                k for k in recurring if k in ("flicker", "glitch_cut", "frozen_frames", "blurry", "consistency"))
                + "; adding preventive prompt cues: " + ", ".join(additions) + "."))
        long_prompts = [s["shot_id"] for s in ctx.shots if len(s.get("prompt") or s["description"]) > 600]
        if long_prompts:
            findings.append(Finding(self.name, "prompt", "low", f"Prompts over 600 characters: {long_prompts}; models "
                                    "tend to drop details from very long prompts."))
        return AgentReport(self.name, "rules", f"Research review: {len(findings)} notes.", findings=findings,
                           data={"prompt_additions": additions})

    def challenge(self, rec: Recommendation, ctx: Context) -> Objection | None:
        rate, n = ctx.store.success_rate(rec.category, rec.action)
        if n >= 3 and rate < 0.3:
            options = [t["tool"] for t in TECHNIQUES.get(rec.category, []) if t["tool"] != rec.action]
            alt = None
            if options:
                tool = options[0]
                shot = ctx.shot(rec.shot_id) if rec.shot_id else None
                if tool != "regenerate_shot" or (shot and shot.get("regenerable")):
                    alt = Recommendation(tool, rec.category, f"'{rec.action}' worked only {rate:.0%} of {n} times",
                                         self.name, rec.shot_id, {}, severity=rec.severity)
            return Objection(self.name, f"Track record: '{rec.action}' fixed '{rec.category}' in only {rate:.0%} of "
                             f"{n} tries.", alt)
        return None
