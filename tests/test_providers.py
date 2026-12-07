"""fal and Replicate against mocked HTTP servers that follow the documented APIs."""

import json

import httpx
import pytest

from conftest import make_clip
from video_studio.providers import ProviderError, ShotRequest
from video_studio.providers.fal import FalProvider
from video_studio.providers.replicate import ReplicateProvider, list_text_to_video_models


@pytest.fixture
def video_bytes(tmp_path):
    return make_clip(tmp_path / "v.mp4", "clean", 2).read_bytes()


def req():
    return ShotRequest("s01", "a red kite over a beach", 5, 1280, 720, "16:9", negative_prompt="blurry")


def test_fal_not_ready_without_key():
    ok, why = FalProvider().available()
    assert not ok and "FAL_KEY" in why


def test_fal_queue_flow(monkeypatch, tmp_path, video_bytes):
    monkeypatch.setenv("FAL_KEY", "fal-test-key-123456")
    seen = {"status": 0}

    def handler(request: httpx.Request):
        if request.url.host == "queue.fal.run" and request.method == "POST":
            assert request.headers["authorization"] == "Key fal-test-key-123456"
            body = json.loads(request.content)
            assert body["prompt"] and body["aspect_ratio"] == "16:9" and body["duration"] == "5"
            return httpx.Response(200, json={"request_id": "r1",
                                             "status_url": "https://queue.fal.run/fal-ai/kling-video/requests/r1/status",
                                             "response_url": "https://queue.fal.run/fal-ai/kling-video/requests/r1"})
        if request.url.path.endswith("/status"):
            seen["status"] += 1
            return httpx.Response(200, json={"status": "COMPLETED" if seen["status"] > 1 else "IN_PROGRESS"})
        if request.url.path.endswith("/requests/r1"):
            return httpx.Response(200, json={"video": {"url": "https://cdn.example.com/out.mp4"}})
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, content=video_bytes)
        return httpx.Response(404)

    p = FalProvider(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    res = p.generate(req(), tmp_path / "out.mp4")
    assert (tmp_path / "out.mp4").read_bytes() == video_bytes
    assert res.estimated_cost and res.cost_usd > 0 and seen["status"] == 2


def test_fal_error_hides_key(monkeypatch, tmp_path):
    monkeypatch.setenv("FAL_KEY", "fal-secret-abcdef123456")

    def handler(request):
        return httpx.Response(401, text="bad key fal-secret-abcdef123456")

    with pytest.raises(ProviderError) as e:
        FalProvider(transport=httpx.MockTransport(handler)).generate(req(), tmp_path / "o.mp4")
    assert "fal-secret-abcdef123456" not in str(e.value) and "401" in str(e.value)


def test_replicate_needs_model(monkeypatch):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8_testtoken123456")
    ok, why = ReplicateProvider().available()
    assert not ok and "REPLICATE_VIDEO_MODEL" in why


def test_replicate_prediction_flow(monkeypatch, tmp_path, video_bytes):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8_testtoken123456")
    monkeypatch.setenv("REPLICATE_VIDEO_MODEL", "acme/video-model")
    monkeypatch.setenv("REPLICATE_EXTRA_INPUT", '{"duration": 5}')
    polls = {"n": 0}

    def handler(request: httpx.Request):
        if request.method == "POST":
            assert request.url.path == "/v1/models/acme/video-model/predictions"
            assert request.headers["authorization"] == "Bearer r8_testtoken123456"
            assert request.headers["prefer"] == "wait=60"
            assert json.loads(request.content)["input"] == {"prompt": "a red kite over a beach", "duration": 5}
            return httpx.Response(201, json={"id": "p1", "status": "processing"})
        if request.url.path == "/v1/predictions/p1":
            polls["n"] += 1
            return httpx.Response(200, json={"id": "p1", "status": "succeeded",
                                             "output": "https://replicate.delivery/x/out.mp4"})
        if request.url.host == "replicate.delivery":
            return httpx.Response(200, content=video_bytes)
        return httpx.Response(404)

    res = ReplicateProvider(transport=httpx.MockTransport(handler), sleep=lambda s: None).generate(
        req(), tmp_path / "o.mp4")
    assert polls["n"] == 1 and (tmp_path / "o.mp4").stat().st_size == len(video_bytes)
    assert res.meta["prediction_id"] == "p1"


def test_replicate_failure_is_reported(monkeypatch, tmp_path):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8_testtoken123456")
    monkeypatch.setenv("REPLICATE_VIDEO_MODEL", "acme/video-model")

    def handler(request):
        return httpx.Response(201, json={"id": "p1", "status": "failed", "error": "NSFW filter"})

    with pytest.raises(ProviderError, match="failed"):
        ReplicateProvider(transport=httpx.MockTransport(handler), sleep=lambda s: None).generate(req(), tmp_path / "o.mp4")


def test_download_refuses_plain_http(tmp_path):
    from video_studio.providers.base import download
    with pytest.raises(ProviderError, match="non-https"):
        download("http://example.com/a.mp4", tmp_path / "a.mp4")


def test_replicate_collection_listing(monkeypatch):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8_testtoken123456")

    def handler(request):
        assert request.url.path == "/v1/collections/text-to-video"
        return httpx.Response(200, json={"models": [{"owner": "acme", "name": "vid", "description": "d", "run_count": 5}]})

    assert list_text_to_video_models(httpx.MockTransport(handler)) == [
        {"model": "acme/vid", "description": "d", "runs": 5}]


def test_fal_failure_after_start_reports_the_charge(monkeypatch, tmp_path):
    monkeypatch.setenv("FAL_KEY", "fal-test-key-123456")

    def handler(request: httpx.Request):
        if request.method == "POST":
            return httpx.Response(200, json={"request_id": "r1", "status_url": "https://queue.fal.run/x/status",
                                             "response_url": "https://queue.fal.run/x/res"})
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "COMPLETED"})
        return httpx.Response(200, json={"video": {"url": "https://cdn.example.com/gone.mp4"}}) \
            if request.url.path.endswith("/res") else httpx.Response(500)

    p = FalProvider(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    with pytest.raises(ProviderError) as e:
        p.generate(req(), tmp_path / "out.mp4")  # the download fails after the job ran
    assert e.value.billed_usd == pytest.approx(p.estimate_cost(5))


def test_fal_rejected_submit_is_not_charged(monkeypatch, tmp_path):
    monkeypatch.setenv("FAL_KEY", "fal-test-key-123456")
    p = FalProvider(transport=httpx.MockTransport(lambda r: httpx.Response(422, text="bad input")),
                    sleep=lambda s: None)
    with pytest.raises(ProviderError) as e:
        p.generate(req(), tmp_path / "out.mp4")
    assert e.value.billed_usd is None
