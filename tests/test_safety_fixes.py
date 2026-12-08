"""Regression tests for the code review: rollback, overwrites, budget, errors, history checks."""

import os
import stat
from pathlib import Path

import pytest
from PIL import Image

from conftest import FlakyProvider, make_clip
from video_studio.agents.base import Recommendation
from video_studio.master import Studio, StudioError
from video_studio.media import MediaError
from video_studio.providers import GenerationResult, Provider, register_provider
from video_studio.providers.fal import FalProvider


def _fresh_project(s, defects=None, seconds=12):
    register_provider(FlakyProvider(defects or {}))
    pid = s.create_project("A fox runs through snow. The fox finds a red ball. The fox naps.",
                           target_seconds=seconds, max_revisions=3)["id"]
    s.generate_shots(pid, "flaky")
    s.assemble(pid, note="First cut")
    return pid


def _approve(s, pid, action, category, shot_id, params=None):
    rec = Recommendation(action, category, "test", "test", shot_id, params or {})
    return s.store.add_correction(pid, s.store.project(pid)["current_version"], {**rec.to_dict(), "status": "approved"})


def test_failed_fix_moves_the_working_video_back():
    s = Studio()
    pid = _fresh_project(s, {"s02": "black_head"})
    s.inspect(pid, 1)
    _approve(s, pid, "sharpen_shot", "black_frames", "s02")  # cannot remove black frames
    ap = s.apply(pid)
    assert ap["new_version"] == 2
    ev = s.evaluate(pid, 1, 2)
    assert ev["outcomes"][0]["outcome"] == "failed"
    assert s.store.shot(pid, "s02")["current_take"] == 1
    assert s.store.project(pid)["current_version"] == 1  # not left on the file with the rejected fix
    assert Path(s.store.version(pid, 2)["path"]).is_file()  # history kept


def test_mixed_round_keeps_only_the_fixes_that_worked():
    s = Studio()
    pid = _fresh_project(s, {"s02": "black_head", "s03": "freeze_mid"})
    s.inspect(pid, 1)
    rec = s.recommend(pid, "flaky")
    trims = [c for c in rec["approved"] if c["shot_id"] == "s02" and c["action"] == "trim_shot"]
    assert trims, rec
    for c in s.store.corrections(pid, "approved"):
        if c["id"] != trims[0]["id"]:
            s.store.update_correction(c["id"], status="superseded")
    _approve(s, pid, "sharpen_shot", "frozen_frames", "s03")  # sharpening cannot unfreeze a picture
    ap = s.apply(pid)
    ev = s.evaluate(pid, 1, ap["new_version"])
    res = {o["shot_id"]: o["outcome"] for o in ev["outcomes"]}
    assert res == {"s02": "success", "s03": "failed"}, ev
    cur = s.store.project(pid)["current_version"]
    assert cur == ap["new_version"] + 1 == ev["current_version"]  # re-assembled with only the trim
    order = {o["shot_id"]: o["take"] for o in s.store.version(pid, cur)["takes"]["order"]}
    assert order["s02"] == 2 and order["s03"] == 1


def test_assembly_failure_inside_apply_undoes_the_fix(monkeypatch):
    s = Studio()
    pid = _fresh_project(s)
    _approve(s, pid, "normalize_audio", "loudness", None, {"lufs": -14})

    def boom(*a, **k):
        raise MediaError("ffmpeg exploded")
    monkeypatch.setattr(s, "assemble", boom)
    ap = s.apply(pid)
    assert ap["new_version"] is None and ap["errors"]
    assert "normalize_lufs" not in (s.store.project(pid).get("post") or {})
    assert [c["status"] for c in s.store.corrections(pid)] == ["failed_to_apply"]


def test_character_reference_cannot_escape_or_overwrite(tmp_path):
    s = Studio()
    pid = _fresh_project(s)
    take = Path(s.store.take(pid, "s01", 1)["path"])
    before = take.read_bytes()
    img = tmp_path / "ref.png"
    Image.new("RGB", (64, 64), (200, 50, 50)).save(img)
    r1 = s.set_character(pid, "../takes/s01_t1", "A red fox", str(img))
    r2 = s.set_character(pid, "../takes/s01_t1", "A red fox", str(img))
    paths = [Path(c["reference_image"]) for c in r1["characters"] + r2["characters"]]
    refs = s.store.project_dir(pid) / "refs"
    assert all(p.parent == refs for p in paths) and paths[0] != paths[1]
    assert take.read_bytes() == before
    not_image = tmp_path / "notes.txt"
    not_image.write_text("hello")
    with pytest.raises(StudioError, match="not a readable image"):
        s.set_character(pid, "Fox", "A red fox", str(not_image))


def test_takes_are_never_written_over():
    s = Studio()
    pid = _fresh_project(s)
    stray = s.store.project_dir(pid) / "takes" / "s01_t2.mp4"
    stray.write_bytes(b"someone else's file")
    _approve(s, pid, "sharpen_shot", "blurry", "s01")
    s.apply(pid)
    assert stray.read_bytes() == b"someone else's file"
    t2 = s.store.take(pid, "s01", 2)
    assert Path(t2["path"]) != stray and Path(t2["path"]).is_file()


def test_one_bad_response_does_not_stop_the_batch():
    class Glitchy(Provider):
        name, paid = "glitchy", False

        def available(self):
            return True, "test"

        def generate(self, req, out_path):
            if req.shot_id == "s02":
                raise ValueError("Expecting value: line 1 column 1 (char 0)")  # a non-JSON reply
            make_clip(out_path, "clean", max(2.0, req.duration), req.width, req.height)
            return GenerationResult(str(out_path), 0.0, estimated_cost=False)

    register_provider(Glitchy())
    s = Studio()
    pid = s.create_project("Three boats sail. A gull lands. The sun sets.", target_seconds=9)["id"]
    out = s.generate_shots(pid, "glitchy")
    assert [f["shot_id"] for f in out["failed"]] == ["s02"]
    assert len(out["generated"]) == len(s.store.shots(pid)) - 1
    assert s.store.project(pid)["status"] == "generated"


def test_fal_budget_check_uses_billed_seconds(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "fal-test")
    fal = FalProvider()
    assert fal.estimate_cost(3) == fal.estimate_cost(5) == pytest.approx(0.07 * 5)
    assert fal.estimate_cost(8) == pytest.approx(0.07 * 10)


def test_changed_original_is_caught_by_final_approval(tmp_path):
    src = make_clip(tmp_path / "mine.mp4", "clean", 3)
    s = Studio()
    out = s.import_video(str(src), title="mine")
    pid, orig = out["project"]["id"], Path(out["original"])
    assert s.final_approval(pid)["originals_preserved"] == {orig.name: "unchanged"}
    os.chmod(orig, stat.S_IWUSR | stat.S_IRUSR)
    with open(orig, "ab") as f:
        f.write(b"tampered")
    res = s.final_approval(pid)
    assert res["verdict"] == "rejected" and res["originals_preserved"][orig.name] != "unchanged"


def test_unexpected_errors_become_safe_tool_errors(monkeypatch):
    from mcp.server.mcpserver.exceptions import ToolError
    from video_studio.server import safe
    monkeypatch.setenv("FAL_KEY", "fal-very-secret-123456")

    @safe
    def broken():
        raise KeyError("lookup failed for fal-very-secret-123456")
    with pytest.raises(ToolError) as e:
        broken()
    assert "fal-very-secret-123456" not in str(e.value) and "KeyError" in str(e.value)


def test_dashboard_server_only_serves_the_page_and_videos(tmp_path):
    import functools
    import http.server
    import threading
    import urllib.error
    import urllib.request

    from video_studio.dashboard import _Handler
    pid = "20261207-abc123"
    for rel, body in {"dashboard.html": b"<html>ok</html>", "studio.db": b"SECRET-DB", "logs/x.mp4": b"LOG",
                      f"projects/{pid}/versions/v1.mp4": b"VIDEO", "projects/_incoming/a.mp4": b"TMP",
                      f"projects/{pid}/reports/final_report.md": b"REPORT"}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(body)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Handler, directory=str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(path):
        try:
            return urllib.request.urlopen(base + path, timeout=5).read()
        except urllib.error.HTTPError as e:
            return e.code
    try:
        assert get("/dashboard.html") == b"<html>ok</html>"
        assert get(f"/projects/{pid}/versions/v1.mp4") == b"VIDEO"
        for bad in ("/studio.db", "/logs/x.mp4", "/", f"/projects/{pid}/reports/final_report.md",
                    "/projects/_incoming/a.mp4", f"/projects/{pid}/versions/..%2f..%2f..%2fstudio.db",
                    f"/projects/{pid}/versions/..%2f..%2f..%2flogs%2fx.mp4", "/projects/../studio.db"):
            assert get(bad) == 404, bad
    finally:
        srv.shutdown()


def test_a_fix_that_causes_a_new_problem_counts_as_failed(monkeypatch):
    s = Studio()
    pid = _fresh_project(s)
    s.inspect(pid, 1)
    _approve(s, pid, "normalize_audio", "loudness", None, {"lufs": -14})
    real = s.inspect

    def inspect_with_new_clipping(pid_, version=None, **k):
        res = real(pid_, version, **k)
        if version == 2:  # pretend the louder audio now clips
            s.store.add_findings(pid_, 2, [{"agent": "audio", "category": "clipping", "severity": "medium",
                                            "message": "clipped after normalising", "shot_id": None}])
        return res
    monkeypatch.setattr(s, "inspect", inspect_with_new_clipping)
    ap = s.apply(pid)
    ev = s.evaluate(pid, 1, ap["new_version"])
    assert ev["outcomes"][0]["outcome"] == "failed"
    c = s.store.corrections(pid)[0]
    assert "caused new problem: clipping" in c["reason"]
    assert "normalize_lufs" not in (s.store.project(pid).get("post") or {})  # rolled back


def test_paid_failure_is_counted_in_spend():
    from video_studio.providers import ProviderError

    class Charged(Provider):
        name, paid = "charged", True

        def available(self):
            return True, "test"

        def estimate_cost(self, duration):
            return 0.5

        def generate(self, req, out_path):
            raise ProviderError("download failed after the clip was made", billed_usd=0.5)

    register_provider(Charged())
    s = Studio()
    pid = s.create_project("A kite flies over a beach", target_seconds=6, budget_usd=10)["id"]
    s.plan_shots(pid)
    n = len(s.store.shots(pid))
    out = s.generate_shots(pid, "charged")
    assert len(out["failed"]) == n and s.store.spent(pid) == pytest.approx(0.5 * n)


def test_assembly_failure_undoes_a_shot_edit_too(monkeypatch):
    s = Studio()
    pid = _fresh_project(s)
    _approve(s, pid, "sharpen_shot", "blurry", "s02")

    def boom(*a, **k):
        raise MediaError("ffmpeg exploded")
    monkeypatch.setattr(s, "assemble", boom)
    ap = s.apply(pid)
    assert ap["new_version"] is None and ap["errors"]
    assert s.store.shot(pid, "s02")["current_take"] == 1  # back on the original take, not the edit
    assert len(s.store.takes(pid, "s02")) == 2  # the edited take file is kept in history


def test_normalising_clipped_audio_always_comes_with_declip(tmp_path, monkeypatch):
    from video_studio.agents.base import AgentReport
    src = make_clip(tmp_path / "c.mp4", "clipped", 3)
    s = Studio()
    pid = s.import_video(str(src))["project"]["id"]
    assert any(f["category"] == "clipping" for f in s.inspect(pid)["findings"])
    only_normalize = AgentReport("improvement", "rules", "x", recommendations=[
        Recommendation("normalize_audio", "loudness", "too quiet", "improvement", params={"lufs": -14})])
    monkeypatch.setattr(s.agents["improvement"], "recommend", lambda ctx, findings: only_normalize)
    out = s.recommend(pid)
    assert {a["action"] for a in out["approved"]} == {"normalize_audio", "declip_audio"}


def test_loudness_fix_held_back_when_declip_already_failed(tmp_path, monkeypatch):
    from video_studio.agents.base import AgentReport
    src = make_clip(tmp_path / "c.mp4", "clipped", 3)
    s = Studio()
    pid = s.import_video(str(src))["project"]["id"]
    s.inspect(pid)
    old = s.store.add_correction(pid, 1, {"category": "clipping", "action": "declip_audio", "reason": "earlier try",
                                          "proposed_by": "audio", "status": "applied"})
    s.store.update_correction(old, outcome="failed")
    only_normalize = AgentReport("improvement", "rules", "x", recommendations=[
        Recommendation("normalize_audio", "loudness", "too quiet", "improvement", params={"lufs": -14})])
    monkeypatch.setattr(s.agents["improvement"], "recommend", lambda ctx, findings: only_normalize)
    out = s.recommend(pid)
    assert out["approved"] == []
    assert [r["action"] for r in out["rejected"]] == ["normalize_audio"]
    assert "declip_audio failed earlier" in out["rejected"][0]["rejected_because"]
    assert not s.store.corrections(pid, "approved")
