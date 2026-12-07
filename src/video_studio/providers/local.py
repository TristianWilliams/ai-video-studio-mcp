"""Free local animatic renderer.

This is NOT an AI video model. It renders a clean storyboard clip for each shot
(a coloured card with the shot description, the camera note and a slow camera
move, plus a soft tone) so the whole pipeline - planning, assembly, inspection,
scoring and repair - can run end to end with no account and no cost. Use it for
pre-visualisation and testing; use fal, Replicate or your own clips for footage.
"""

from __future__ import annotations

import hashlib
import textwrap
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..config import AUDIO_RATE, FPS
from ..media import _font, run
from .base import GenerationResult, Provider, ShotRequest

PALETTES = [
    ((36, 59, 85), (20, 30, 48)), ((67, 40, 97), (30, 20, 50)), ((20, 83, 74), (10, 40, 38)),
    ((94, 52, 30), (45, 25, 15)), ((44, 62, 110), (18, 28, 60)), ((88, 30, 60), (40, 14, 30)),
]


def _tone(path: Path, seconds: float, seed: int) -> None:
    t = np.arange(int(seconds * AUDIO_RATE)) / AUDIO_RATE
    base = 196.0 * (1 + (seed % 5) / 8)
    sig = sum(np.sin(2 * np.pi * base * k * t) / (k * 1.5) for k in (1, 1.5, 2))
    env = np.minimum(1, t / 0.4) * np.minimum(1, (seconds - t) / 0.4)
    sig = 0.12 * sig * env * (0.8 + 0.2 * np.sin(2 * np.pi * 0.5 * t))
    pcm = (np.clip(sig, -1, 1) * 32767).astype(np.int16)
    stereo = np.repeat(pcm[:, None], 2, axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(AUDIO_RATE)
        w.writeframes(stereo.tobytes())


class LocalAnimatic(Provider):
    name = "local"
    paid = False

    def available(self) -> tuple[bool, str]:
        return True, "Free local animatic (storyboard clips, not AI footage)."

    def generate(self, req: ShotRequest, out_path: Path) -> GenerationResult:
        seed = int(hashlib.sha1(req.shot_id.encode() + req.prompt.encode()).hexdigest(), 16)
        # One palette per project (seed), so shots of the same project match.
        top, bottom = PALETTES[(req.seed if req.seed is not None else seed) % len(PALETTES)]
        W, H = req.width, req.height
        # Render a still 12% larger than the frame so the camera move has room.
        bw, bh = int(W * 1.12) // 2 * 2, int(H * 1.12) // 2 * 2
        y = np.linspace(0, 1, bh)[:, None, None]
        grad = (np.array(top) * (1 - y) + np.array(bottom) * y).astype(np.uint8)
        img = Image.fromarray(np.repeat(grad, bw, axis=1))
        d = ImageDraw.Draw(img)
        big = _font(max(18, W // 26))
        small = _font(max(14, W // 48))
        margin = int(bw * 0.12)
        chars = max(16, int((bw - 2 * margin) / (W / 26 * 0.55)))
        text = req.title or req.prompt.split(". ")[0]
        lines = textwrap.wrap(text[:220], width=chars)[:5]
        yy = int(bh * 0.30)
        d.text((margin, int(bh * 0.18)), f"SHOT {req.shot_id.upper()}  {req.camera_note}".strip(),
               fill=(255, 210, 90), font=small)
        for line in lines:
            d.text((margin, yy), line, fill=(245, 245, 250), font=big)
            yy += int(W / 22)
        d.text((margin, int(bh * 0.80)), "storyboard animatic - not final footage", fill=(190, 190, 205), font=small)
        work = out_path.parent
        still = work / f"{out_path.stem}_still.png"
        tone = work / f"{out_path.stem}_tone.wav"
        img.save(still)
        _tone(tone, req.duration, seed)
        frames = max(1, int(round(req.duration * FPS)))
        zoom = "min(zoom+0.0009,1.10)" if seed % 2 else "if(eq(on,0),1.10,max(zoom-0.0009,1.0))"
        run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-i", str(still), "-i", str(tone),
             "-filter_complex",
             f"[0:v]zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={W}x{H}:fps={FPS},"
             f"format=yuv420p[v]",
             "-map", "[v]", "-map", "1:a", "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "20", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_path)], timeout=600)
        still.unlink(missing_ok=True)
        tone.unlink(missing_ok=True)
        return GenerationResult(path=str(out_path), cost_usd=0.0, estimated_cost=False,
                                meta={"provider": "local", "kind": "animatic"})
