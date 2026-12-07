"""Cinematography: shot sizes, camera moves and lighting; checks exposure and camera shake."""

from __future__ import annotations

import re

import numpy as np

from .base import Agent, AgentReport, Context, Finding, Objection, Recommendation

EMOTION = re.compile(r"\b(laugh|cry|smile|surpris|happy|sad|scared|shock|react|face|eyes|whisper|thinks?)", re.I)
ACTION = re.compile(r"\b(run|jump|fly|flies|chase|race|dance|swim|ride|fall|climb|zoom|rush|spin)", re.I)
SIZES = ["Medium shot", "Close-up", "Medium wide shot", "Over-the-shoulder shot", "Low-angle medium shot"]
MOVES = ["slow push-in", "gentle pan", "static camera", "slow dolly", "handheld-steady follow"]
LIGHT = {"spooky": "soft moonlight with gentle shadows", "calm": "soft diffused daylight",
         "epic": "dramatic golden-hour light", "bright": "bright even daylight", "default": "soft natural light"}


class Cinematography(Agent):
    name = "cinematography"
    role = "Camera language, lighting, exposure and stability"

    def assign(self, ctx: Context) -> AgentReport:
        tone = ((ctx.project.get("brief") or {}).get("tone") or "").lower()
        light = next((v for k, v in LIGHT.items() if k in tone), LIGHT["default"])
        patches = []
        n = len(ctx.shots)
        for i, s in enumerate(ctx.shots):
            d = s["description"]
            if i == 0:
                size, move = "Wide establishing shot", "slow push-in"
            elif EMOTION.search(d):
                size, move = "Close-up", "static camera"
            elif ACTION.search(d):
                size, move = "Wide tracking shot", "smooth tracking"
            elif i == n - 1:
                size, move = "Medium wide shot", "slow pull-back"
            else:
                size, move = SIZES[i % len(SIZES)], MOVES[i % len(MOVES)]
            for field, value in (("shot_size", size), ("camera", move), ("lighting", light)):
                if not s.get(field):
                    patches.append({"shot_id": s["shot_id"], "field": field, "value": value,
                                    "reason": "Camera plan"})
        return AgentReport(self.name, "rules", f"Camera plan for {n} shots.", patches=patches)

    def review_plan(self, ctx: Context) -> AgentReport:
        findings, patches = [], []
        sizes = [(s.get("shot_size") or "").lower() for s in ctx.shots]
        for i in range(2, len(sizes)):
            if sizes[i] and sizes[i] == sizes[i - 1] == sizes[i - 2]:
                s = ctx.shots[i]
                alt = "Close-up" if "close" not in sizes[i] else "Medium wide shot"
                findings.append(Finding(self.name, "shot_variety", "low",
                                        f"Three '{sizes[i]}' shots in a row; changed {s['shot_id']} to {alt}.",
                                        s["shot_id"]))
                patches.append({"shot_id": s["shot_id"], "field": "shot_size", "value": alt,
                                "reason": "Vary shot sizes"})
                sizes[i] = alt.lower()
        if ctx.shots and "wide" not in sizes[0]:
            findings.append(Finding(self.name, "shot_variety", "low", "Opening shot is not wide.",
                                    ctx.shots[0]["shot_id"]))
        return AgentReport(self.name, "rules", f"Camera review: {len(findings)} notes.",
                           score=max(0, 100 - 5 * len(findings)), findings=findings, patches=patches)

    def inspect(self, ctx: Context) -> AgentReport:
        A = ctx.analysis
        ex, F = A.exposure, []
        for span in A.spans:
            idx = A.frame_idx(span)
            if idx.size < 2:
                continue
            lit = [i for i in idx if ex["mean"][i] > 12]  # ignore black frames (Visual reports those)
            if len(lit) < 2:
                continue
            hi = float(np.mean(ex["highlights"][lit]))
            lo = float(np.mean(ex["shadows"][lit]))
            mean = float(np.mean(ex["mean"][lit]))
            con = float(np.mean(ex["contrast"][lit]))
            m = {"highlights": round(hi, 3), "shadows": round(lo, 3), "brightness": round(mean, 1),
                 "contrast": round(con, 1)}
            if hi > 0.20:
                F.append(Finding(self.name, "overexposed", "high" if hi > 0.4 else "medium",
                                 f"Shot {span.shot_id}: {hi:.0%} of the picture is blown out.", span.shot_id,
                                 span.start, span.end, m))
            elif lo > 0.40 and mean < 50:
                F.append(Finding(self.name, "underexposed", "high" if mean < 30 else "medium",
                                 f"Shot {span.shot_id} is too dark (brightness {mean:.0f}/255).", span.shot_id,
                                 span.start, span.end, m))
            elif con < 14:
                F.append(Finding(self.name, "flat_look", "low", f"Shot {span.shot_id} looks flat (contrast {con:.0f}).",
                                 span.shot_id, span.start, span.end, m))
            # camera shake: frame-to-frame motion that jumps around instead of flowing
            # diffs[i] compares frame i with frame i+1; skip pairs that straddle a cut or shot boundary.
            pairs = [int(i) for i in idx[:-1] if i < A.diffs.size and not A.near_boundary(A.times[i], 0.4)
                     and not A.near_boundary(A.times[i + 1], 0.4)
                     and not any(abs(A.times[i] - c) < 0.4 for c in A.cuts)]
            d = A.diffs[pairs] if pairs else np.zeros(0)
            if d.size >= 4:
                jerk = float(np.mean(np.abs(np.diff(d))))
                if jerk > 6 and float(np.mean(d)) > 6:
                    F.append(Finding(self.name, "camera_shake", "high" if jerk > 12 else "medium",
                                     f"Shot {span.shot_id}: shaky, uneven camera motion (jerk {jerk:.1f}).",
                                     span.shot_id, span.start, span.end,
                                     {"jerk": round(jerk, 2), "motion": round(float(np.mean(d)), 2)}))
        return AgentReport(self.name, "measured", f"Exposure and stability: {len(F)} issues.", findings=F)

    def challenge(self, rec: Recommendation, ctx: Context) -> Objection | None:
        if rec.action != "sharpen_shot" or not ctx.analysis or not rec.shot_id:
            return None
        span = next((s for s in ctx.analysis.spans if s.shot_id == rec.shot_id), None)
        if not span:
            return None
        idx = ctx.analysis.frame_idx(span)
        motion = float(np.mean(ctx.analysis.diffs[idx[idx < ctx.analysis.diffs.size]])) if idx.size > 1 else 0.0
        if motion > 10:
            alt = None
            shot = ctx.shot(rec.shot_id)
            if shot and shot.get("regenerable"):
                alt = Recommendation("regenerate_shot", rec.category, "Motion blur: re-shoot with a steadier, slower move",
                                     self.name, rec.shot_id, {"prompt_addition": "slow steady camera, sharp focus"},
                                     severity=rec.severity)
            return Objection(self.name, f"Blur comes from fast motion ({motion:.0f}); sharpening would add halos.",
                             alternative=alt, veto=alt is None)
        return None
