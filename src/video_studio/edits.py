"""Non-destructive editing with ffmpeg.

Every operation writes a NEW file. Source clips, takes and versions are never
overwritten, so the full history can always be compared or restored.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .config import AUDIO_RATE, FPS
from .media import MediaError, probe, run

ENC_V = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
ENC_A = ["-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), "-ac", "2"]


def _safe_new(dst: Path) -> None:
    if dst.exists():
        raise MediaError(f"Refusing to overwrite existing file {dst.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)


def conform(src: Path, dst: Path, width: int, height: int) -> Path:
    """Scale/pad to the project frame, 30 fps, stereo 48 kHz audio (silent if missing), equal A/V length."""
    _safe_new(dst)
    info = probe(src)
    dur = info["duration"]
    vf = (f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={FPS},format=yuv420p[v]")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    if info["has_audio"]:
        af = f"[0:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo,apad[a]"
    else:
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo"]
        af = f"[1:a]aformat=channel_layouts=stereo[a]"
    cmd += ["-filter_complex", f"{vf};{af}", "-map", "[v]", "-map", "[a]", "-t", f"{dur:.3f}", *ENC_V, *ENC_A,
            str(dst)]
    run(cmd)
    return dst


def concat(clips: list[Path], dst: Path, transition: str = "cut", fade: float = 0.4) -> tuple[Path, list[tuple[float, float]]]:
    """Join conformed clips. Returns the file and each clip's (start, end) in the result."""
    _safe_new(dst)
    durs = [probe(c)["duration"] for c in clips]
    spans: list[tuple[float, float]] = []
    if transition == "fade" and len(clips) > 1 and min(durs) > fade * 2.5:
        inputs: list[str] = []
        for c in clips:
            inputs += ["-i", str(c)]
        parts, offset, vlast, alast = [], 0.0, "[0:v]", "[0:a]"
        for i in range(1, len(clips)):
            offset += durs[i - 1] - fade
            parts.append(f"{vlast}[{i}:v]xfade=transition=fade:duration={fade}:offset={offset:.3f}[v{i}]")
            parts.append(f"{alast}[{i}:a]acrossfade=d={fade}[a{i}]")
            vlast, alast = f"[v{i}]", f"[a{i}]"
        for i, d in enumerate(durs):
            # Each clip starts `fade` seconds before the previous one ends; give the overlap to the earlier clip.
            start = sum(durs[:i]) - i * fade + (fade / 2 if i else 0)
            end = sum(durs[: i + 1]) - (i + 1) * fade + fade / 2 if i < len(durs) - 1 else sum(durs) - i * fade
            spans.append((round(start, 3), round(end, 3)))
        run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex", ";".join(parts),
             "-map", vlast, "-map", alast, *ENC_V, *ENC_A, str(dst)])
    else:
        lst = dst.with_suffix(".txt")
        quoted = (c.resolve().as_posix().replace("'", "'\\''") for c in clips)  # ffmpeg concat quoting
        lst.write_text("".join(f"file '{q}'\n" for q in quoted))
        run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c", "copy", "-movflags", "+faststart", str(dst)])
        lst.unlink(missing_ok=True)
        t = 0.0
        for d in durs:
            spans.append((round(t, 3), round(t + d, 3)))
            t += d
    return dst, spans


def pad_tone(path: Path, seconds: float, level_db: float = -28.0) -> Path:
    """A soft generated pad (not music) used to fill silence under a video."""
    t = np.arange(int(seconds * AUDIO_RATE)) / AUDIO_RATE
    sig = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate((130.81, 164.81, 196.0, 261.63)))
    sig *= (0.85 + 0.15 * np.sin(2 * np.pi * 0.2 * t))
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * (10 ** (level_db / 20))
    fade = np.minimum(1, np.minimum(t, seconds - t) / 1.0)
    pcm = (sig * fade * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(AUDIO_RATE)
        w.writeframes(np.repeat(pcm[:, None], 2, axis=1).tobytes())
    return path


def audio_post_chain(post: dict) -> str | None:
    """Build the audio filter chain from project post settings, in a safe order."""
    chain = []
    if post.get("highpass"):
        chain.append("highpass=f=20")
    if post.get("declip"):
        chain.append("adeclip")
    if post.get("normalize_lufs") is not None:
        chain.append(f"loudnorm=I={float(post['normalize_lufs'])}:TP=-1.5:LRA=11")
        chain.append(f"aresample={AUDIO_RATE}")
    if post.get("limiter") or post.get("declip"):
        chain.append("alimiter=limit=0.89:level=false")
    return ",".join(chain) if chain else None


def apply_post(src: Path, dst: Path, post: dict, work: Path) -> Path:
    """Apply version-level audio fixes. Video is stream-copied (untouched)."""
    _safe_new(dst)
    chain = audio_post_chain(post)
    bed_db = post.get("music_bed_db")
    if not chain and bed_db is None:
        run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-c", "copy", str(dst)])
        return dst
    dur = probe(src)["duration"]
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    main = f"[0:a]{chain}[m]" if chain else "[0:a]anull[m]"
    if bed_db is not None:
        bed = pad_tone(work / f"{dst.stem}_bed.wav", dur, float(bed_db))
        cmd += ["-i", str(bed)]
        fc = f"{main};[m][1:a]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]"
    else:
        fc = main.replace("[m]", "[a]")
    cmd += ["-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "copy", *ENC_A, "-t", f"{dur:.3f}", str(dst)]
    run(cmd)
    if bed_db is not None:
        (work / f"{dst.stem}_bed.wav").unlink(missing_ok=True)
    return dst


SHOT_OPS = {"trim_shot", "deflicker_shot", "stabilize_shot", "sharpen_shot", "exposure_fix_shot", "color_match_shot"}


def shot_op(src: Path, dst: Path, op: str, params: dict) -> Path:
    """Apply one repair to a single shot's clip and write it as a new take."""
    _safe_new(dst)
    base = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    has_audio = probe(src)["has_audio"]
    a_copy = ["-c:a", "copy"] if has_audio else []
    if op == "trim_shot":
        start, end = float(params.get("start", 0)), params.get("end")
        cmd = base + ["-ss", f"{start:.3f}", "-i", str(src)]
        if end is not None:
            cmd += ["-t", f"{max(0.1, float(end) - start):.3f}"]
        run(cmd + [*ENC_V, *(ENC_A if has_audio else []), str(dst)])
        return dst
    if op == "deflicker_shot":
        vf = "deflicker=mode=pm:size=7"
    elif op == "stabilize_shot":
        vf = "deshake=rx=32:ry=32"
    elif op == "sharpen_shot":
        vf = "unsharp=5:5:0.7:5:5:0.0"
    elif op in ("exposure_fix_shot", "color_match_shot"):
        b = max(-0.3, min(0.3, float(params.get("brightness", 0.0))))
        c = max(0.6, min(1.6, float(params.get("contrast", 1.0))))
        s = max(0.5, min(1.8, float(params.get("saturation", 1.0))))
        g = max(0.6, min(1.6, float(params.get("gamma", 1.0))))
        vf = f"eq=brightness={b:.3f}:contrast={c:.3f}:saturation={s:.3f}:gamma={g:.3f}"
    else:
        raise MediaError(f"Unknown shot operation {op}")
    run(base + ["-i", str(src), "-vf", vf, *ENC_V, *a_copy, str(dst)])
    return dst
