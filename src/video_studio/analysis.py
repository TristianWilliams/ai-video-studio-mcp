"""Measurements for one video, computed once and shared by the inspection agents.

Final Approval builds its own fresh Analysis so it never trusts earlier numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from . import media


@dataclass
class ShotSpan:
    shot_id: str
    start: float
    end: float
    take: int | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


class Analysis:
    def __init__(self, path: str | Path, spans: list[ShotSpan] | None = None, fps: float = 4.0):
        self.path = Path(path)
        self.sample_fps = fps
        self.info = media.probe(self.path)
        self.spans = spans or [ShotSpan("all", 0.0, self.info["duration"])]

    # ----- raw measurements (lazy, cached) -----
    @cached_property
    def _frames(self) -> tuple[np.ndarray, list[float]]:
        return media.frames(self.path, fps=self.sample_fps, width=320, max_frames=480)

    @property
    def rgb(self) -> np.ndarray:
        return self._frames[0]

    @property
    def times(self) -> np.ndarray:
        return np.array(self._frames[1])

    @cached_property
    def gray(self) -> np.ndarray:
        return media.luma(self.rgb)

    @cached_property
    def sharpness(self) -> np.ndarray:
        return media.sharpness(self.gray)

    @cached_property
    def exposure(self) -> dict:
        return media.exposure(self.gray)

    @cached_property
    def diffs(self) -> np.ndarray:
        return media.frame_diffs(self.gray)

    @cached_property
    def black(self) -> list[tuple[float, float]]:
        return media.black_segments(self.path)

    @cached_property
    def freeze(self) -> list[tuple[float, float]]:
        return media.freeze_segments(self.path)

    @cached_property
    def cuts(self) -> list[float]:
        return media.scene_cuts(self.path)

    @cached_property
    def silence(self) -> list[tuple[float, float]]:
        return media.silence_segments(self.path)

    @cached_property
    def loudness(self) -> dict | None:
        return media.loudness(self.path)

    @cached_property
    def audio(self) -> dict:
        return media.audio_stats(media.audio_samples(self.path))

    @cached_property
    def bpp(self) -> float | None:
        return media.bits_per_pixel(self.info)

    # ----- helpers -----
    def span_at(self, t: float) -> ShotSpan:
        for s in self.spans:
            if s.start - 1e-3 <= t < s.end + 1e-3:
                return s
        return self.spans[-1]

    def shot_for(self, start: float, end: float) -> ShotSpan:
        return self.span_at((start + end) / 2)

    def frame_idx(self, span: ShotSpan) -> np.ndarray:
        t = self.times
        return np.where((t >= span.start) & (t < span.end))[0]

    def near_boundary(self, t: float, tol: float = 0.3) -> bool:
        return any(abs(t - s.start) <= tol or abs(t - s.end) <= tol for s in self.spans)

    def shot_signature(self, span: ShotSpan) -> np.ndarray | None:
        idx = self.frame_idx(span)
        if idx.size == 0:
            return None
        # Skip near-black frames so fades do not skew the palette.
        keep = [i for i in idx if self.exposure["mean"][i] > 12]
        if not keep:
            return None
        return np.mean([media.color_signature(self.rgb[i]) for i in keep], axis=0)

    def summary(self) -> dict:
        return {
            "duration": self.info["duration"], "resolution": f"{self.info['width']}x{self.info['height']}",
            "fps": self.info["fps"], "has_audio": self.info["has_audio"], "bits_per_pixel": self.bpp,
            "black_segments": self.black, "freeze_segments": self.freeze, "scene_cuts": self.cuts,
            "silence_segments": self.silence, "loudness": self.loudness, "audio": self.audio,
            "sharpness_median": round(float(np.median(self.sharpness)), 1) if self.sharpness.size else None,
            "brightness_mean": round(float(np.mean(self.exposure["mean"])), 1),
        }
