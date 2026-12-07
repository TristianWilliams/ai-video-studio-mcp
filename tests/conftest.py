"""Shared fixtures: an isolated studio home and synthetic media with known defects."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from video_studio import llm as llm_mod
from video_studio import providers as prov_mod
from video_studio.log import reset_logging
from video_studio.providers.base import GenerationResult, Provider, ShotRequest

FF = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    h = tmp_path / "studio"
    monkeypatch.setenv("VIDEO_STUDIO_HOME", str(h))
    monkeypatch.setenv("VIDEO_STUDIO_LLM", "off")
    for var in ("FAL_KEY", "REPLICATE_API_TOKEN", "REPLICATE_VIDEO_MODEL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    reset_logging()
    llm_mod.set_llm(None)
    prov_mod._REGISTRY.clear()
    yield h
    reset_logging()
    llm_mod.set_llm(None)
    prov_mod._REGISTRY.clear()


def make_clip(path: Path, kind: str = "clean", dur: float = 3.0, w: int = 640, h: int = 360) -> Path:
    """Render a synthetic test clip. kinds: clean, black_head, freeze_mid, flicker, clipped, silent, noaudio, blur."""
    path = Path(path)
    src = f"testsrc2=s={w}x{h}:r=30:d={dur}"
    tone = f"sine=f=330:d={dur}:sample_rate=48000"
    if kind == "clean":
        cmd = FF + ["-f", "lavfi", "-i", src, "-f", "lavfi", "-i", tone]
        vf = None
    elif kind == "black_head":
        cmd = FF + ["-f", "lavfi", "-i", src, "-f", "lavfi", "-i", tone]
        vf = "drawbox=c=black:t=fill:enable='lt(t,0.8)'"
    elif kind == "freeze_mid":
        # 1s moving, then the frame at 1s held for 2s, then moving again
        cmd = FF + ["-f", "lavfi", "-i", src, "-f", "lavfi", "-i", tone, "-filter_complex",
                    "[0:v]split=3[a][b][c];[a]trim=0:1,setpts=PTS-STARTPTS[a1];"
                    "[b]trim=start_frame=30:end_frame=31,setpts=PTS-STARTPTS,loop=loop=59:size=1:start=0,"
                    "setpts=N/30/TB[b1];[c]trim=start=3,setpts=PTS-STARTPTS[c1];[a1][b1][c1]concat=n=3:v=1:a=0,"
                    "format=yuv420p[v]", "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-c:a", "aac", "-shortest",
                    str(path)]
        subprocess.run(cmd, check=True)
        return path
    elif kind == "flicker":
        cmd = FF + ["-f", "lavfi", "-i", src, "-f", "lavfi", "-i", tone]
        vf = "eq=brightness='0.28*mod(floor(t*4),2)':eval=frame"
    elif kind == "clipped":
        cmd = FF + ["-f", "lavfi", "-i", src, "-f", "lavfi", "-i", f"aevalsrc=1.7*sin(2*PI*220*t):d={dur}:s=48000"]
        vf = None
    elif kind == "silent":
        cmd = FF + ["-f", "lavfi", "-i", src, "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=mono:d={dur}"]
        vf = None
    elif kind == "noaudio":
        subprocess.run(FF + ["-f", "lavfi", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
        return path
    elif kind == "blur":
        cmd = FF + ["-f", "lavfi", "-i", src, "-f", "lavfi", "-i", tone]
        vf = "gblur=sigma=12"
    else:
        raise ValueError(kind)
    if vf:
        cmd += ["-vf", vf + ",format=yuv420p"]
    else:
        cmd += ["-pix_fmt", "yuv420p"]
    cmd += ["-c:v", "libx264", "-c:a", "aac", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


class FlakyProvider(Provider):
    """Free test provider: the first take of each listed shot has a defect, later takes are clean."""

    name = "flaky"
    paid = False

    def __init__(self, defects: dict[str, str] | None = None, cost: float = 0.0):
        self.defects = defects or {}
        self.cost = cost
        self.calls: list[str] = []

    def available(self):
        return True, "test provider"

    def estimate_cost(self, duration: float) -> float:
        return self.cost

    def generate(self, req: ShotRequest, out_path: Path) -> GenerationResult:
        self.calls.append(req.shot_id)
        first = out_path.stem.endswith("_t1")
        kind = self.defects.get(req.shot_id, "clean") if first else "clean"
        make_clip(out_path, kind, dur=max(2.0, req.duration), w=req.width, h=req.height)
        return GenerationResult(str(out_path), self.cost, estimated_cost=True, meta={"kind": kind})


@pytest.fixture
def clip(tmp_path):
    def _make(kind="clean", dur=3.0, name=None):
        return make_clip(tmp_path / (name or f"{kind}_{dur}.mp4"), kind, dur)
    return _make
