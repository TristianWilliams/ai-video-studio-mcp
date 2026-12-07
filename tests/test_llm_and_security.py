"""Claude backend (with a fake model), cost tracking, and secret handling."""

import logging

from conftest import FlakyProvider
from video_studio import llm as llm_mod
from video_studio.config import redact
from video_studio.log import get_logger
from video_studio.master import Studio
from video_studio.providers import register_provider


class FakeLLM(llm_mod.LLM):
    """Stands in for Claude: returns schema-shaped JSON and usage, no network."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def available(self):
        return True

    def json(self, *, system, prompt, schema, images=None, max_tokens=16000, effort="medium"):
        self.calls.append({"schema": list(schema["properties"]), "images": len(images or [])})
        usage = {"model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 200}
        usage["usd"], usage["estimated_price"] = self.cost(usage)
        props = schema["properties"]
        if "optimized_prompt" in props:
            return {"logline": "l", "subject": "a whale", "audience": "kids and families", "tone": "calm",
                    "style": "soft watercolor", "setting": "the ocean", "optimized_prompt": "Soft watercolor whale.",
                    "negative_prompt": "blurry", "beats": ["The whale sings", "Stars dance"]}, usage
        if "shots" in props:
            return {"shots": [{"scene": 1, "description": "Wide view of a moonlit ocean", "duration": 3,
                               "characters": []},
                              {"scene": 1, "description": "The whale sings", "duration": 3, "characters": []},
                              {"scene": 2, "description": "Stars dance above", "duration": 3, "characters": []}]}, usage
        if "brief_match" in props:
            return {"brief_match": 92, "issues": []}, usage
        if "prompts" in props:
            return {"prompts": []}, usage
        raise AssertionError(props)


def test_claude_mode_plans_reviews_and_costs_are_tracked():
    fake = FakeLLM()
    llm_mod.set_llm(fake)
    register_provider(FlakyProvider())
    s = Studio(llm=fake)
    pid = s.create_project("A whale sings to the moon", target_seconds=9, max_revisions=1)["id"]
    out = s.optimize_prompt(pid)
    assert out["mode"] == "llm" and out["brief"]["style"] == "soft watercolor"
    plan = s.plan_shots(pid)
    assert plan["mode"] == "llm" and len(plan["shots"]) == 3
    r = s.run_production(pid, provider="flaky")
    # the vision review ran on a contact sheet image, so the semantic cap is lifted
    assert any(c["images"] == 1 for c in fake.calls)
    res = s.inspect(pid, r["delivered_version"])
    assert not any(c["reason"].startswith("semantic") for c in res["caps"])
    costs = s.store.costs(pid)
    assert costs and all(c["service"] == "anthropic" and not c["estimated"] for c in costs)
    assert abs(costs[0]["usd"] - (1000 * 4 + 200 * 20) / 1e6) < 1e-9


def test_claude_calls_respect_the_budget():
    fake = FakeLLM()
    s = Studio(llm=fake)
    pid = s.create_project("A whale sings to the moon", target_seconds=9, budget_usd=0)["id"]
    out = s.optimize_prompt(pid)
    assert out["mode"] == "rules" and "budget" in out["note"]  # no money left: rules, no call
    assert fake.calls == [] and s.store.spent(pid) == 0


def test_unknown_model_is_never_priced_as_free():
    usd, guessed = llm_mod.LLM().cost({"model": "claude-future-9", "input_tokens": 10**6, "output_tokens": 0})
    assert usd > 0 and guessed


def test_llm_disabled_reports_how_to_enable(monkeypatch):
    monkeypatch.setenv("VIDEO_STUDIO_LLM", "auto")
    st = llm_mod.LLM().status()
    assert st["enabled"] is False and "ANTHROPIC_API_KEY" in st["how_to_enable"]


def test_llm_unavailable_falls_back_to_rules(monkeypatch):
    monkeypatch.setenv("VIDEO_STUDIO_LLM", "on")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real-0000000000")

    class Broken(llm_mod.LLM):
        def json(self, **kw):
            self.last_error = "API error 401: invalid x-api-key"
            raise llm_mod.LLMUnavailable(self.last_error)

    s = Studio(llm=Broken())
    pid = s.create_project("A snail races a leaf", target_seconds=6)["id"]
    out = s.optimize_prompt(pid)
    assert out["mode"] == "rules" and "unavailable" in out["note"]


def test_redact_removes_secret_values_and_patterns(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "fal-super-secret-777777")
    text = ("key fal-super-secret-777777 Authorization: Bearer r8_abcdefghijklmnop "
            "token=abcdefghijklmnopqrstuvwxyz sk-ant-api03-ABCDEFGHIJKLMNOP")
    out = redact(text)
    for secret in ("fal-super-secret-777777", "r8_abcdefghijklmnop", "abcdefghijklmnopqrstuvwxyz", "sk-ant-api03"):
        assert secret not in out


def test_logs_are_redacted(monkeypatch, home):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8_loggedsecret12345")
    get_logger("test").warning("calling with r8_loggedsecret12345")
    for h in logging.getLogger("video_studio").handlers:
        h.flush()
    text = (home / "logs" / "studio.log").read_text()
    assert "r8_loggedsecret12345" not in text and "hidden" in text


def test_status_never_contains_secrets(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "fal-status-secret-999999")
    from video_studio.server import studio_status
    assert "fal-status-secret-999999" not in str(studio_status())
