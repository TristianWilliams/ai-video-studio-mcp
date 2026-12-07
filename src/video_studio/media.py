"""Measurements on real media with ffmpeg, ffprobe and numpy.

Every number here is measured from the file. Nothing is guessed.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import redact


class MediaError(Exception):
    pass


def ffmpeg_version() -> str | None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return None
    out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
    return out.splitlines()[0] if out else None


def run(cmd: list[str], timeout: float = 900, binary: bool = False) -> subprocess.CompletedProcess:
    try:
        p = subprocess.run(cmd, capture_output=True, text=not binary, timeout=timeout)
    except FileNotFoundError as e:
        raise MediaError(f"{cmd[0]} is not installed. Install ffmpeg (it includes ffprobe).") from e
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"{cmd[0]} timed out after {timeout:.0f}s") from e
    if p.returncode != 0:
        err = p.stderr.decode(errors="replace") if binary else p.stderr
        tail = "\n".join(err.strip().splitlines()[-6:])
        raise MediaError(redact(f"{cmd[0]} failed: {tail}"))
    return p


def _need_file(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_file():
        raise MediaError(f"File not found: {p}")
    return p


def probe(path: str | Path) -> dict:
    p = _need_file(path)
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(p)]).stdout
    data = json.loads(out)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v is None:
        raise MediaError(f"No video stream in {p.name}")
    fps = 0.0
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1"
    try:
        num, den = rate.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except (ValueError, ZeroDivisionError):
        pass
    duration = float(data.get("format", {}).get("duration") or v.get("duration") or 0)
    return {
        "path": str(p),
        "duration": round(duration, 3),
        "width": int(v.get("width", 0)),
        "height": int(v.get("height", 0)),
        "fps": round(fps, 3),
        "video_codec": v.get("codec_name"),
        "pix_fmt": v.get("pix_fmt"),
        "has_audio": a is not None,
        "audio_codec": a.get("codec_name") if a else None,
        "sample_rate": int(a.get("sample_rate", 0)) if a else None,
        "channels": int(a.get("channels", 0)) if a else None,
        "audio_duration": float(a.get("duration") or duration) if a else None,
        "size_bytes": int(data.get("format", {}).get("size") or p.stat().st_size),
    }


def _filter_log(path: Path, *, vf: str | None = None, af: str | None = None, timeout: float = 900) -> str:
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path)]
    if vf:
        cmd += ["-map", "0:v:0", "-vf", vf]
    if af:
        cmd += ["-map", "0:a:0", "-af", af]
    cmd += ["-f", "null", "-"]
    return run(cmd, timeout=timeout).stderr


def black_segments(path: str | Path, min_duration: float = 0.25, pix_th: float = 0.10) -> list[tuple[float, float]]:
    p = _need_file(path)
    log = _filter_log(p, vf=f"blackdetect=d={min_duration}:pix_th={pix_th}:pic_th=0.98")
    return [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", log)]


def freeze_segments(path: str | Path, min_duration: float = 1.0, noise: float = 0.002) -> list[tuple[float, float]]:
    p = _need_file(path)
    dur = probe(p)["duration"]
    log = _filter_log(p, vf=f"freezedetect=n={noise}:d={min_duration}")
    starts = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"freeze_end: ([\d.]+)", log)]
    out = []
    for i, s in enumerate(starts):
        out.append((s, ends[i] if i < len(ends) else dur))
    return out


def scene_cuts(path: str | Path, threshold: float = 0.35) -> list[float]:
    p = _need_file(path)
    log = _filter_log(p, vf=f"select='gt(scene,{threshold})',showinfo")
    return sorted({round(float(t), 3) for t in re.findall(r"pts_time:([\d.]+)", log)})


def silence_segments(path: str | Path, noise_db: float = -45, min_duration: float = 0.7) -> list[tuple[float, float]]:
    p = _need_file(path)
    info = probe(p)
    if not info["has_audio"]:
        return []
    log = _filter_log(p, af=f"silencedetect=noise={noise_db}dB:d={min_duration}")
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    return [(max(0.0, s), ends[i] if i < len(ends) else info["duration"]) for i, s in enumerate(starts)]


def loudness(path: str | Path) -> dict | None:
    p = _need_file(path)
    if not probe(p)["has_audio"]:
        return None
    log = _filter_log(p, af="ebur128=peak=true")
    summary = log[log.rfind("Summary:"):] if "Summary:" in log else log
    def grab(pattern: str) -> float | None:
        m = re.search(pattern, summary)
        if not m:
            return None
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return {
        "integrated_lufs": grab(r"I:\s+(-?[\d.]+|-inf) LUFS"),
        "lra_lu": grab(r"LRA:\s+(-?[\d.]+) LU"),
        "true_peak_dbtp": grab(r"Peak:\s+(-?[\d.]+|-inf) dBFS"),
    }


def audio_samples(path: str | Path, rate: int = 24000) -> np.ndarray | None:
    """Decoded audio as float32 [frames, 2] (left, right; a mono file gives two equal channels).

    Kept as separate channels on purpose: a mono mixdown adds left and right together and shows
    "clipping" on audio whose real channels never reach full scale.
    """
    p = _need_file(path)
    if not probe(p)["has_audio"]:
        return None
    out = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(p), "-vn", "-ac", "2", "-ar", str(rate),
               "-f", "f32le", "-"], binary=True).stdout
    x = np.frombuffer(out, dtype=np.float32)
    return x[: x.size - x.size % 2].reshape(-1, 2).copy()


def audio_stats(samples: np.ndarray, rate: int = 24000) -> dict:
    """Clipping, peak, DC and level jumps, measured per channel ([frames, channels] or mono [frames])."""
    if samples is None or samples.size == 0:
        return {"clip_ratio": 0.0, "dc_offset": 0.0, "peak": 0.0, "rms_db": -120.0, "level_jumps": []}
    ch = samples if samples.ndim == 2 else samples[:, None]
    mag = np.abs(ch)
    peak = float(mag.max())
    clip_ratio = float(np.mean((mag >= 0.98).any(axis=1)))  # share of moments where any channel hits the ceiling
    power = np.mean(ch.astype(np.float64) ** 2, axis=1)  # per frame, averaged over channels
    rms = float(np.sqrt(np.mean(power)))
    means = ch.mean(axis=0)
    dc = float(means[np.argmax(np.abs(means))])
    win = max(1, rate // 4)  # 250 ms windows
    n = power.size // win
    jumps: list[dict] = []
    if n >= 3:
        env = np.sqrt(np.mean(power[: n * win].reshape(n, win), axis=1)) + 1e-6
        env_db = 20 * np.log10(env)
        d = np.diff(env_db)
        for i in np.where(np.abs(d) > 18)[0]:
            if env_db[i] > -50 or env_db[i + 1] > -50:  # ignore jumps between near-silent windows
                jumps.append({"t": round(float((i + 1) * win / rate), 2), "db_change": round(float(d[i]), 1)})
    return {
        "clip_ratio": round(clip_ratio, 5),
        "dc_offset": round(dc, 5),
        "peak": round(peak, 4),
        "rms_db": round(float(20 * np.log10(rms + 1e-9)), 1),
        "level_jumps": jumps[:20],
    }


def _scaled_size(info: dict, width: int) -> tuple[int, int]:
    w = min(width, info["width"]) or width
    h = int(round(w * info["height"] / max(1, info["width"]) / 2) * 2) or 2
    return w - (w % 2), max(2, h)


def frames(path: str | Path, fps: float = 2.0, width: int = 320, max_frames: int = 240) -> tuple[np.ndarray, list[float]]:
    """Decode frames as RGB uint8 [N, H, W, 3] at a fixed rate, with their times."""
    p = _need_file(path)
    info = probe(p)
    if info["duration"] > 0 and info["duration"] * fps > max_frames:
        fps = max_frames / info["duration"]
    w, h = _scaled_size(info, width)
    out = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(p), "-map", "0:v:0",
               "-vf", f"fps={fps:.5f},scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
              binary=True).stdout
    n = len(out) // (w * h * 3)
    if n == 0:
        raise MediaError(f"Could not decode frames from {p.name}")
    arr = np.frombuffer(out[: n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3)
    return arr, [round(i / fps, 3) for i in range(n)]


def frame_at(path: str | Path, t: float, width: int | None = None) -> np.ndarray:
    p = _need_file(path)
    info = probe(p)
    w, h = _scaled_size(info, width or info["width"])
    t = max(0.0, min(t, max(0.0, info["duration"] - 0.05)))
    out = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(p), "-frames:v", "1",
               "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], binary=True).stdout
    if len(out) < w * h * 3:
        raise MediaError(f"Could not decode a frame at {t:.2f}s from {p.name}")
    return np.frombuffer(out[: w * h * 3], dtype=np.uint8).reshape(h, w, 3)


# ----- per-frame metrics -----

def luma(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def sharpness(gray: np.ndarray) -> np.ndarray:
    """Variance of the Laplacian for each frame (higher is sharper)."""
    g = gray if gray.ndim == 3 else gray[None]
    lap = (-4 * g[:, 1:-1, 1:-1] + g[:, :-2, 1:-1] + g[:, 2:, 1:-1] + g[:, 1:-1, :-2] + g[:, 1:-1, 2:])
    return lap.reshape(lap.shape[0], -1).var(axis=1)


def exposure(gray: np.ndarray) -> dict:
    g = gray if gray.ndim == 3 else gray[None]
    flat = g.reshape(g.shape[0], -1)
    return {
        "mean": flat.mean(axis=1),
        "highlights": (flat >= 250).mean(axis=1),
        "shadows": (flat <= 6).mean(axis=1),
        "contrast": flat.std(axis=1),
    }


def frame_diffs(gray: np.ndarray) -> np.ndarray:
    if gray.shape[0] < 2:
        return np.zeros(0)
    return np.abs(np.diff(gray, axis=0)).reshape(gray.shape[0] - 1, -1).mean(axis=1)


def bits_per_pixel(info: dict) -> float | None:
    """Video bits per pixel per frame from the file size; very low values mean heavy compression."""
    if not info.get("duration") or not info.get("width") or not info.get("fps"):
        return None
    audio_bits = 128_000 * info["duration"] if info.get("has_audio") else 0
    video_bits = max(0.0, info["size_bytes"] * 8 - audio_bits)
    return round(video_bits / (info["width"] * info["height"] * info["fps"] * info["duration"]), 4)


def color_signature(rgb: np.ndarray, hue_bins: int = 18, val_bins: int = 8) -> np.ndarray:
    """Hue histogram weighted by saturation plus a brightness histogram, normalised.

    A cheap proxy for "same palette / same look": it is NOT face or identity recognition.
    """
    x = rgb.reshape(-1, 3).astype(np.float32) / 255.0
    mx, mn = x.max(axis=1), x.min(axis=1)
    delta = mx - mn + 1e-6
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    hue = np.where(mx == r, ((g - b) / delta) % 6, np.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4)) / 6.0
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
    hh, _ = np.histogram(hue, bins=hue_bins, range=(0, 1), weights=sat)
    vh, _ = np.histogram(mx, bins=val_bins, range=(0, 1))
    hh = hh / (hh.sum() + 1e-9)
    vh = vh / (vh.sum() + 1e-9)
    return np.concatenate([hh * 0.6, vh * 0.4]).astype(np.float32)


def signature_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Total variation distance between two signatures, 0 (same) to 1 (nothing shared)."""
    return float(0.5 * np.abs(a - b).sum())


def dhash(rgb: np.ndarray, size: int = 8) -> int:
    img = Image.fromarray(rgb).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def contact_sheet(path: str | Path, count: int = 12, cols: int = 4, width: int = 320,
                  marks: dict[float, str] | None = None) -> tuple[bytes, list[float]]:
    """A PNG grid of evenly spaced frames, each labelled with its time."""
    p = _need_file(path)
    info = probe(p)
    count = max(1, min(count, 48))
    dur = max(info["duration"], 0.1)
    times = [round(dur * (i + 0.5) / count, 2) for i in range(count)]
    tiles = [frame_at(p, t, width) for t in times]
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + 22)), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    for i, (t, tile) in enumerate(zip(times, tiles)):
        x, y = (i % cols) * w, (i // cols) * (h + 22)
        sheet.paste(Image.fromarray(tile), (x, y + 22))
        label = f"{t:.2f}s"
        if marks:
            near = [m for mt, m in marks.items() if abs(mt - t) <= dur / count / 2]
            if near:
                label += "  " + near[0]
        draw.text((x + 6, y + 4), label, fill=(240, 240, 240), font=font)
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue(), times


def file_sha256(path: str | Path) -> str:
    """Fingerprint of a file, used to prove originals and versions were never changed."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
