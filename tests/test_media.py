import numpy as np
import pytest

from video_studio import media


def test_probe_reports_streams(clip):
    info = media.probe(clip("clean", 2))
    assert info["width"] == 640 and info["height"] == 360
    assert abs(info["duration"] - 2) < 0.15
    assert info["has_audio"] and info["fps"] == 30


def test_probe_missing_file_raises(tmp_path):
    with pytest.raises(media.MediaError):
        media.probe(tmp_path / "nope.mp4")


def test_black_head_detected(clip):
    segs = media.black_segments(clip("black_head", 3))
    assert segs and segs[0][0] < 0.05 and 0.6 < segs[0][1] < 1.0


def test_clean_clip_has_no_black_or_freeze(clip):
    p = clip("clean", 3)
    assert media.black_segments(p) == []
    assert media.freeze_segments(p) == []


def test_freeze_detected(clip):
    segs = media.freeze_segments(clip("freeze_mid", 4))
    assert any(e - s >= 1.5 for s, e in segs)


def test_silence_and_loudness(clip):
    silent = clip("silent", 3)
    assert media.silence_segments(silent)
    loud = media.loudness(clip("clean", 3))
    assert loud["integrated_lufs"] is not None and loud["integrated_lufs"] < 0


def test_clipping_measured(clip):
    st = media.audio_stats(media.audio_samples(clip("clipped", 2)))
    assert st["clip_ratio"] > 0.001
    clean = media.audio_stats(media.audio_samples(clip("clean", 2)))
    assert clean["clip_ratio"] < 0.0002


def test_no_audio_returns_none(clip):
    p = clip("noaudio", 2)
    assert media.audio_samples(p) is None and media.loudness(p) is None


def test_blur_lowers_sharpness(clip):
    sharp_frames, _ = media.frames(clip("clean", 2), fps=2)
    blur_frames, _ = media.frames(clip("blur", 2), fps=2)
    assert np.median(media.sharpness(media.luma(blur_frames))) < np.median(media.sharpness(media.luma(sharp_frames))) / 4


def test_contact_sheet_is_png(clip):
    png, times = media.contact_sheet(clip("clean", 3), count=6, cols=3)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(times) == 6


def test_signature_distance_bounds():
    a = media.color_signature(np.full((10, 10, 3), (200, 30, 30), np.uint8))
    b = media.color_signature(np.full((10, 10, 3), (30, 30, 200), np.uint8))
    assert media.signature_distance(a, a) == pytest.approx(0, abs=1e-6)
    assert 0.3 < media.signature_distance(a, b) <= 1.0


def test_bits_per_pixel():
    info = {"duration": 10, "width": 1280, "height": 720, "fps": 30, "size_bytes": 50_000, "has_audio": False}
    assert media.bits_per_pixel(info) == pytest.approx(0.0014, abs=1e-4)  # 400k bits / 276M pixel-frames


def test_loud_stereo_is_not_mistaken_for_clipping(tmp_path):
    # Both channels peak at 0.85 (no clipping). A mono mixdown would add them and pass 1.0.
    p = tmp_path / "loud_stereo.mp4"
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=2",
                    "-f", "lavfi", "-i", "aevalsrc=0.85*sin(2*PI*220*t):d=2:s=48000",
                    "-af", "pan=stereo|c0=c0|c1=c0", "-c:v", "libx264", "-c:a", "aac", "-b:a", "256k",
                    "-shortest", str(p)], check=True)
    st = media.audio_stats(media.audio_samples(p))
    assert st["peak"] < 0.98 and st["clip_ratio"] == 0
