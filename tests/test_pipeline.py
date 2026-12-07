"""End-to-end: the full loop on clips with known defects."""

import hashlib
import os
from pathlib import Path

import pytest

from conftest import FlakyProvider, make_clip
from video_studio.edits import shot_op
from video_studio.master import BudgetExceeded, Studio, StudioError
from video_studio.media import MediaError
from video_studio.providers import register_provider


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_loop_repairs_only_the_problem_shots():
    fp = FlakyProvider({"s02": "black_head", "s04": "freeze_mid"})
    register_provider(fp)
    s = Studio()
    pid = s.create_project("A fox runs through snow. The fox finds a red ball. The fox plays with the ball.",
                           target_seconds=16, quality_target=80, max_revisions=3)["id"]
    r = s.run_production(pid, provider="flaky")

    assert r["status"] in ("approved", "approved_with_warnings"), r
    assert r["score"] >= 80
    assert r["history"][0]["score"] < r["score"], "the first cut must have scored lower than the delivery"
    # only the broken shots were touched; good shots were generated exactly once
    for good in ("s01", "s03", "s05"):
        assert fp.calls.count(good) == 1
    assert fp.calls.count("s04") == 2  # a mid-shot freeze cannot be trimmed: regenerated
    corr = s.store.corrections(pid)
    trim = [c for c in corr if c["shot_id"] == "s02" and c["action"] == "trim_shot"]
    assert trim and trim[0]["outcome"] == "success", "black head should be trimmed, not regenerated"
    # history is preserved: v1 still exists next to the delivered version
    versions = s.store.versions(pid)
    assert len(versions) >= 2 and all(Path(v["path"]).is_file() for v in versions)
    # agents argued about at least one fix, and the studio learned from the outcomes
    kinds = {m["kind"] for m in s.store.messages(pid)}
    assert {"proposal", "challenge", "decision", "verdict"} <= kinds
    assert any(row["successes"] for row in s.store.lessons())
    report = Path(r["report"]).read_text()
    assert "Quality report" in report and "Corrections" in report
    cmp = s.compare_versions(pid, 1, r["delivered_version"])
    assert cmp["better"] and cmp["fixed"]


def test_flicker_is_fixed_or_escalated_and_failed_fixes_roll_back():
    fp = FlakyProvider({"s02": "flicker"})
    register_provider(fp)
    s = Studio()
    pid = s.create_project("A lighthouse at night. Waves crash. The light turns.", target_seconds=9,
                           quality_target=80, max_revisions=3)["id"]
    r = s.run_production(pid, provider="flaky")
    final_findings = s.store.findings(pid, r["delivered_version"])
    assert not [f for f in final_findings if f["shot_id"] == "s02" and f["category"] == "flicker"]
    for c in s.store.corrections(pid):
        if c["outcome"] == "failed" and c["shot_id"]:
            take_after = s.store.version(pid, c["version_to"])["takes"]["order"]
            failing = next(o["take"] for o in take_after if o["shot_id"] == c["shot_id"])
            assert s.store.shot(pid, c["shot_id"])["current_take"] != failing or c["action"] == "regenerate_shot"


def test_budget_stops_before_spending():
    fp = FlakyProvider(cost=1.0)
    fp.name, fp.paid = "paidfake", True
    register_provider(fp)
    s = Studio()
    pid = s.create_project("Five shots of a city at dawn", target_seconds=15, budget_usd=2.0)["id"]
    with pytest.raises(BudgetExceeded):
        s.run_production(pid, provider="paidfake")
    assert fp.calls == [] and s.store.spent(pid) == 0


def test_external_clips_round_trip(tmp_path):
    s = Studio()
    pid = s.create_project("A paper boat floats down a stream", target_seconds=9, max_revisions=1)["id"]
    r = s.run_production(pid, provider="external")
    assert r["status"] == "waiting_for_clips"
    briefs = r["waiting_for_clips"]
    assert briefs and all(b["prompt"] and b["width"] == 1280 for b in briefs)
    for b in briefs:
        src = make_clip(tmp_path / f"{b['shot_id']}.mp4", "clean", b["duration_seconds"])
        before = sha(src)
        s.register_clip(pid, b["shot_id"], str(src))
        assert sha(src) == before  # the caller's file is untouched
    r = s.run_production(pid, provider="external")
    assert r["status"] in ("approved", "approved_with_warnings"), r


def test_import_keeps_original_read_only(tmp_path):
    src = make_clip(tmp_path / "mine.mp4", "clipped", 4)
    before = sha(src)
    s = Studio()
    out = s.import_video(str(src), title="mine")
    pid = out["project"]["id"]
    orig = Path(out["original"])
    assert sha(orig) == before and not os.access(orig, os.W_OK) or os.geteuid() == 0
    res = s.inspect(pid)
    cats = {f["category"] for f in res["findings"]}
    assert "clipping" in cats
    r = s.run_production(pid)
    assert sha(orig) == before and sha(src) == before
    assert r["delivered_version"] != 1  # audio repaired in a new version
    from video_studio.media import probe
    assert (probe(r["path"])["width"], probe(r["path"])["height"]) == (640, 360)  # native size kept
    assert not [f for f in s.store.findings(pid, r["delivered_version"]) if f["category"] == "clipping"
                and f["severity"] == "high"]


def test_edits_never_overwrite(tmp_path):
    a = make_clip(tmp_path / "a.mp4", "clean", 2)
    b = tmp_path / "b.mp4"
    shot_op(a, b, "sharpen_shot", {})
    with pytest.raises(MediaError):
        shot_op(a, b, "sharpen_shot", {})


def test_assemble_requires_all_clips():
    s = Studio()
    pid = s.create_project("Two cats nap in the sun", target_seconds=6)["id"]
    s.plan_shots(pid)
    with pytest.raises(StudioError, match="no clip"):
        s.assemble(pid)
