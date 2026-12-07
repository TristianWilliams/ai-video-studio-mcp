"""Character: keeps the character bible and checks that shots look consistent.

The footage check compares each shot's colour signature (hue weighted by
saturation, plus brightness) with the character's reference image, or with the
typical look of the other shots. It is a palette/look check, not face
recognition; the README says so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .. import media
from .base import Agent, AgentReport, Context, Finding, Objection, Recommendation

MEDIUM_DIST = 0.30
HIGH_DIST = 0.45


def image_signature(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img.thumbnail((320, 320))
    return media.color_signature(np.asarray(img))


def _sat_mean(rgb: np.ndarray) -> float:
    x = rgb.reshape(-1, 3).astype(np.float32)
    mx, mn = x.max(axis=1), x.min(axis=1)
    return float(np.mean((mx - mn) / (mx + 1e-6)))


class Character(Agent):
    name = "character"
    role = "Character bible and visual continuity between shots"

    def review_plan(self, ctx: Context) -> AgentReport:
        chars = ctx.project.get("characters") or []
        findings, patches = [], []
        for c in chars:
            nm = c["name"].lower()
            mentioned = [s for s in ctx.shots if nm in s["description"].lower()]
            if not mentioned and len(chars) == 1 and len(ctx.shots) > 1:
                mentioned = ctx.shots[1:]  # the only character is the hero of every shot after the opener
                findings.append(Finding(self.name, "continuity", "low",
                                        f"{c['name']} is not named in any shot; added to shots 2-{len(ctx.shots)}."))
            for s in mentioned:
                have = [x.lower() for x in s.get("characters") or []]
                if nm not in have:
                    patches.append({"shot_id": s["shot_id"], "field": "characters",
                                    "value": (s.get("characters") or []) + [c["name"]],
                                    "reason": f"{c['name']} appears; their description must be in the prompt"})
        return AgentReport(self.name, "rules", f"Character bible: {len(chars)} characters.",
                           score=100 - 5 * len(findings), findings=findings, patches=patches)

    def inspect(self, ctx: Context) -> AgentReport:
        A = ctx.analysis
        sigs = {s.shot_id: A.shot_signature(s) for s in A.spans}
        sigs = {k: v for k, v in sigs.items() if v is not None}
        chars = ctx.project.get("characters") or []
        ref_char = next((c for c in chars if c.get("reference_image") and Path(c["reference_image"]).is_file()), None)
        F: list[Finding] = []
        if len(sigs) < 2 and not ref_char:
            return AgentReport(self.name, "measured", "Not enough shots to compare.", score=None)
        ref = None
        if ref_char:
            try:
                ref = image_signature(ref_char["reference_image"])
                ref_label = f"{ref_char['name']}'s reference image"
            except (OSError, ValueError):  # unreadable reference: compare the shots with each other instead
                F.append(Finding(self.name, "consistency", "low",
                                 f"{ref_char['name']}'s reference image could not be read; compared shots instead."))
                if len(sigs) < 2:
                    return AgentReport(self.name, "measured", "Reference unreadable; not enough shots to compare.",
                                       score=None, findings=F)
        if ref is None:
            ref = np.median(np.stack(list(sigs.values())), axis=0)
            ref_label = "the typical look of the other shots"
        planned = bool(ctx.version) and bool(chars or len(ctx.shots) > 1)
        dists = {sid: round(media.signature_distance(sig, ref), 3) for sid, sig in sigs.items()}
        for span in A.spans:
            d = dists.get(span.shot_id)
            if d is None or d <= MEDIUM_DIST:
                continue
            idx = A.frame_idx(span)
            others = [s for s in A.spans if s.shot_id != span.shot_id and dists.get(s.shot_id, 1.0) <= MEDIUM_DIST]
            oidx = np.concatenate([A.frame_idx(s) for s in others]) if others else idx
            m = {"distance": d, "reference": ref_label}
            if idx.size and oidx.size:
                m["brightness_shift"] = round(float((A.exposure["mean"][oidx].mean()
                                                     - A.exposure["mean"][idx].mean()) / 255), 3)
                m["saturation_ratio"] = round(_sat_mean(A.rgb[oidx]) / max(1e-3, _sat_mean(A.rgb[idx])), 3)
            sev = "high" if d > HIGH_DIST else "medium"
            if not planned:
                sev = "low"
            F.append(Finding(self.name, "consistency", sev,
                             f"Shot {span.shot_id} looks different from {ref_label} (distance {d:.2f}).",
                             span.shot_id, span.start, span.end, m))
        score = 100 - sum({"low": 2, "medium": 10, "high": 22}[f.severity] for f in F)
        return AgentReport(self.name, "measured", f"Continuity: {len(F)} shots off-look.", score=max(0, score),
                           findings=F, data={"distances": dists})

    def challenge(self, rec: Recommendation, ctx: Context) -> Objection | None:
        if rec.action == "color_match_shot":
            f = next((f for f in ctx.findings if f.category == "consistency" and f.shot_id == rec.shot_id), None)
            if f and f.metrics.get("distance", 0) > HIGH_DIST:
                shot = ctx.shot(rec.shot_id)
                if shot and shot.get("regenerable"):
                    return Objection(self.name, "Too different for a colour fix: the shot needs the character "
                                     "re-generated from the bible.",
                                     Recommendation("regenerate_shot", "consistency", "Re-generate with the character "
                                                    "description and reference", self.name, rec.shot_id,
                                                    {"prompt_addition": "match the character design and colours "
                                                     "of the other shots exactly"}, severity=rec.severity))
        return None
