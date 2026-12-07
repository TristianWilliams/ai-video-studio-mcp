from video_studio.store import NotFound, Store

import pytest


def _project(store):
    return store.create_project(title="t", idea="a test idea", style=None, aspect="16:9", target_seconds=10,
                                quality_target=80, max_revisions=2, budget_usd=1.0)


def test_project_roundtrip_and_folders():
    s = Store()
    p = _project(s)
    assert s.project(p["id"])["title"] == "t"
    for sub in ("takes", "versions", "originals", "reports"):
        assert (s.project_dir(p["id"]) / sub).is_dir()
    with pytest.raises(NotFound):
        s.project("missing")


def test_takes_number_up_and_never_replace():
    s = Store()
    pid = _project(s)["id"]
    s.replace_shots(pid, [{"shot_id": "s01", "description": "d", "prompt": "p", "duration": 3}])
    t1 = s.add_take(pid, "s01", path="/a.mp4", source="local")
    t2 = s.add_take(pid, "s01", path="/b.mp4", source="edit", derived_from=1, operation="trim_shot")
    assert (t1["take"], t2["take"]) == (1, 2)
    assert s.shot(pid, "s01")["current_take"] == 2
    assert len(s.takes(pid, "s01")) == 2
    # re-planning keeps the selected take while the shot is the same ...
    s.replace_shots(pid, [{"shot_id": "s01", "description": "d", "prompt": "p2", "duration": 4}])
    assert s.shot(pid, "s01")["current_take"] == 2
    # ... but a shot that now shows something else needs a new clip (old takes stay in the DB)
    s.replace_shots(pid, [{"shot_id": "s01", "description": "d2", "prompt": "p", "duration": 3}])
    assert s.shot(pid, "s01")["current_take"] is None and len(s.takes(pid, "s01")) == 2


def test_lessons_success_rate_is_smoothed():
    s = Store()
    assert s.success_rate("flicker", "deflicker_shot") == (0.5, 0)
    s.record_lesson("flicker", "deflicker_shot", True, 5)
    s.record_lesson("flicker", "deflicker_shot", False, -1)
    s.record_lesson("flicker", "deflicker_shot", False, 0)
    rate, n = s.success_rate("flicker", "deflicker_shot")
    assert n == 3 and rate == pytest.approx(2 / 5)


def test_budget_tracking():
    s = Store()
    pid = _project(s)["id"]
    s.add_cost(pid, "fal", "generate s01", 0.35)
    s.add_cost(pid, "anthropic", "director", 0.01, estimated=False)
    assert s.spent(pid) == pytest.approx(0.36)
