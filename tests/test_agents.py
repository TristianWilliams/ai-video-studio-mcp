from video_studio.agents import (Audio, Character, Cinematography, Context, Director, Finding, Improvement,
                                 QualityControl, Recommendation, Research)
from video_studio.agents.director import split_beats
from video_studio.agents.editing import trim_params
from video_studio.llm import get_llm
from video_studio.store import Store


def _ctx(idea="A fox runs through snow. Then the fox laughs.", target=12, **kw):
    s = Store()
    p = s.create_project(title="t", idea=idea, style=None, aspect="16:9", target_seconds=target, quality_target=80,
                         max_revisions=3, budget_usd=kw.get("budget", 1.0))
    return Context(store=s, project=p, shots=[], llm=get_llm())


def test_split_beats_strips_connectives():
    assert split_beats("A fox runs. Then the fox laughs; and then sleeps") == ["A fox runs", "The fox laughs", "Sleeps"]


def test_director_rules_brief_detects_kids_audience():
    ctx = _ctx("A silly cartoon for kids about a dancing banana")
    rep = Director().optimize(ctx)
    assert rep.mode == "rules"
    b = rep.data["brief"]
    assert b["audience"] == "kids and families"
    assert "violence" in b["negative_prompt"]
    assert "silly" in b["tone"]


def test_director_plan_fits_target():
    ctx = _ctx(target=20)
    ctx.project["brief"] = Director().rules_brief(ctx.project)
    shots = Director().plan(ctx).data["shots"]
    assert 3 <= len(shots) <= 12
    assert abs(sum(s["duration"] for s in shots) - 20) <= 1.5
    assert shots[0]["description"].startswith("Establishing")
    assert [s["shot_id"] for s in shots] == [f"s{i + 1:02d}" for i in range(len(shots))]


def test_cinematography_assigns_sizes():
    ctx = _ctx()
    ctx.shots = [{"shot_id": "s01", "description": "a forest"}, {"shot_id": "s02", "description": "the fox laughs"},
                 {"shot_id": "s03", "description": "the fox runs away"}]
    patches = {(p["shot_id"], p["field"]): p["value"] for p in Cinematography().assign(ctx).patches}
    assert patches[("s01", "shot_size")].startswith("Wide establishing")
    assert patches[("s02", "shot_size")] == "Close-up"
    assert "tracking" in patches[("s03", "shot_size")].lower()


def test_trim_params_head_tail_and_middle():
    assert trim_params(0, 4, 0, 0.8) == {"start": 0.85, "end": None}
    assert trim_params(0, 4, 3.6, 4.0) == {"start": 0.0, "end": 3.55}
    assert trim_params(0, 4, 1.5, 2.5) is None


def test_quality_never_perfect_without_vision_review():
    ctx = _ctx()
    rep = QualityControl().score(ctx, [])
    assert rep.score == 90 and rep.data["unverified"]
    rep = QualityControl().score(ctx, [Finding("audio", "clipping", "high", "x")])
    assert rep.score <= 79
    rep = QualityControl().score(ctx, [Finding("editing", "missing_shot", "critical", "x")])
    assert rep.score <= 49


def test_quality_cap_lifts_with_semantic_review():
    ctx = _ctx()
    ctx.semantic_checked, ctx.brief_match = True, 100
    assert QualityControl().score(ctx, []).score == 100


def test_improvement_escalates_after_failure():
    ctx = _ctx()
    ctx.provider = "local"
    ctx.shots = [{"shot_id": "s01", "description": "d", "duration": 3, "regenerable": 1, "prompt": "p"}]
    f = Finding("visual_inspection", "flicker", "medium", "flicker", "s01", 0, 3)
    first = Improvement().recommend(ctx, [f]).recommendations
    assert first[0].action == "deflicker_shot"
    ctx.store.replace_shots(ctx.project["id"], ctx.shots)
    cid = ctx.store.add_correction(ctx.project["id"], 1, {"category": "flicker", "action": "deflicker_shot",
                                                          "shot_id": "s01"})
    ctx.store.update_correction(cid, outcome="failed")
    second = Improvement().recommend(ctx, [f]).recommendations
    assert second[0].action == "regenerate_shot"
    assert "flicker" in second[0].params["prompt_addition"]


def test_improvement_skips_post_fix_already_on():
    ctx = _ctx()
    ctx.project["post"] = {"normalize_lufs": -14}
    recs = Improvement().recommend(ctx, [Finding("audio", "loudness", "medium", "quiet")]).recommendations
    assert recs == []


def test_research_objects_to_a_fix_that_keeps_failing():
    ctx = _ctx()
    for _ in range(4):
        ctx.store.record_lesson("flicker", "deflicker_shot", False, -2)
    ctx.shots = [{"shot_id": "s01", "regenerable": 1}]
    o = Research().challenge(Recommendation("deflicker_shot", "flicker", "r", "improvement", "s01"), ctx)
    assert o and o.alternative and o.alternative.action == "regenerate_shot"


def test_audio_objects_to_normalising_clipped_audio():
    ctx = _ctx()
    ctx.findings = [Finding("audio", "clipping", "high", "clipped")]
    o = Audio().challenge(Recommendation("normalize_audio", "loudness", "r", "improvement"), ctx)
    # It objects, but must not swap the loudness fix for a declip: both are needed, and the chain declips first.
    assert o and "declip_audio" in o.reason and o.alternative is None and not o.veto


def test_character_review_adds_character_to_shots():
    ctx = _ctx()
    ctx.project["characters"] = [{"name": "Fox", "description": "orange fox with a white tail"}]
    ctx.shots = [{"shot_id": "s01", "description": "a snowy forest", "characters": []},
                 {"shot_id": "s02", "description": "the fox laughs", "characters": []}]
    rep = Character().review_plan(ctx)
    assert {"shot_id": "s02", "field": "characters", "value": ["Fox"]} in [
        {k: p[k] for k in ("shot_id", "field", "value")} for p in rep.patches]
