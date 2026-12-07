"""Audio: loudness, peaks, clipping, silence, level jumps, DC offset, A/V length."""

from __future__ import annotations

from ..config import LOUDNESS_TARGET_LUFS, TRUE_PEAK_MAX_DBTP
from .base import Agent, AgentReport, Context, Finding, Objection, Recommendation


class Audio(Agent):
    name = "audio"
    role = "Sound quality and loudness"

    def inspect(self, ctx: Context) -> AgentReport:
        A, F = ctx.analysis, []
        info = A.info
        if not info["has_audio"]:
            F.append(Finding(self.name, "no_audio", "high", "The video has no audio track."))
            return AgentReport(self.name, "measured", "No audio.", score=40, findings=F)
        dur = info["duration"]
        silent_total = sum(e - s for s, e in A.silence)
        if silent_total > 0.8 * dur:
            F.append(Finding(self.name, "silence", "high", f"Almost the whole video is silent ({silent_total:.1f}s).",
                             metrics={"silent_seconds": round(silent_total, 2)}))
        else:
            for s, e in A.silence:
                if e - s >= 1.5:
                    span = A.shot_for(s, e)
                    F.append(Finding(self.name, "silence", "medium", f"Silent gap of {e - s:.1f}s at {s:.1f}s.",
                                     span.shot_id, s, e))
        L = A.loudness or {}
        lufs, tp = L.get("integrated_lufs"), L.get("true_peak_dbtp")
        if lufs is not None and silent_total < 0.8 * dur and abs(lufs - LOUDNESS_TARGET_LUFS) > 2:
            F.append(Finding(self.name, "loudness", "medium",
                             f"Loudness {lufs:.1f} LUFS; target {LOUDNESS_TARGET_LUFS:.0f} LUFS for web video.",
                             metrics={"lufs": lufs}))
        if tp is not None and tp > TRUE_PEAK_MAX_DBTP:
            F.append(Finding(self.name, "true_peak", "medium", f"True peak {tp:.1f} dBTP is above "
                             f"{TRUE_PEAK_MAX_DBTP:.0f} dBTP (risk of distortion after upload).", metrics={"true_peak": tp}))
        st = A.audio
        if st["clip_ratio"] > 0.0002:
            F.append(Finding(self.name, "clipping", "high" if st["clip_ratio"] > 0.001 else "medium",
                             f"{st['clip_ratio']:.2%} of samples are clipped (distortion).",
                             metrics={"clip_ratio": st["clip_ratio"]}))
        for j in st["level_jumps"]:
            at_cut = A.near_boundary(j["t"], 0.35) and len(A.spans) > 1
            in_silence = any(s - 0.3 <= j["t"] <= e + 0.3 for s, e in A.silence)
            if in_silence:
                continue
            span = A.span_at(j["t"])
            F.append(Finding(self.name, "audio_jump", "low",
                             f"Volume jumps {j['db_change']:+.0f} dB at {j['t']:.2f}s" + (" (at a cut)." if at_cut else "."),
                             span.shot_id, j["t"], j["t"], {"at_cut": at_cut, **j}))
        if abs(st["dc_offset"]) > 0.02:
            F.append(Finding(self.name, "dc_offset", "low", f"DC offset {st['dc_offset']:.3f} in the audio."))
        if info.get("audio_duration") and abs(info["audio_duration"] - dur) > 0.25:
            F.append(Finding(self.name, "av_length", "medium", f"Audio is {info['audio_duration']:.2f}s but video is "
                             f"{dur:.2f}s."))
        score = 100 - sum({"low": 3, "medium": 10, "high": 22, "critical": 40}[f.severity] for f in F)
        return AgentReport(self.name, "measured", f"Audio check: {len(F)} issues.", score=max(0, score), findings=F,
                           data={"loudness": L, "stats": st})

    def challenge(self, rec: Recommendation, ctx: Context) -> Objection | None:
        if rec.action == "crossfade_transitions":
            jumps = [f for f in ctx.findings if f.category == "audio_jump"]
            if jumps and not any(f.metrics.get("at_cut") for f in jumps):
                return Objection(self.name, "The volume jumps are inside shots, not at cuts; crossfades won't help.",
                                 Recommendation("normalize_audio", "audio_jump", "Even out levels", self.name,
                                                params={"lufs": LOUDNESS_TARGET_LUFS}, severity=rec.severity))
        if rec.action == "normalize_audio" and any(f.category == "clipping" for f in ctx.findings):
            post = ctx.project.get("post") or {}
            if not post.get("declip"):
                # Not a replacement: the loudness problem still needs fixing. The chain repairs clipped peaks
                # before normalising, so this only insists that the declip fix runs in the same round.
                return Objection(self.name, "Normalising clipped audio makes the distortion louder: only do it "
                                 "together with declip_audio (the chain repairs peaks first).", None, veto=False)
        return None
