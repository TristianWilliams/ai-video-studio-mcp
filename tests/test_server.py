"""The MCP server over the official SDK's in-process client."""

import json

import anyio
import pytest
from mcp import Client

from video_studio import server
from video_studio.master import Studio

EXPECTED_TOOLS = {
    "studio_status", "create_project", "optimize_prompt", "plan_shots", "review_plan", "set_character",
    "generate_shots", "register_clip", "import_video", "assemble_version", "inspect_video", "inspect_frames",
    "analyze_audio", "check_character_consistency", "score_quality", "recommend_corrections", "apply_corrections",
    "compare_versions", "final_approval", "run_production", "project_memory", "research_methods", "cost_report",
    "open_dashboard",
}


@pytest.fixture(autouse=True)
def fresh_studio():
    server.set_studio(Studio())
    yield
    server.set_studio(None)


def data(result):
    assert not result.is_error, result.content
    if result.structured_content is not None:
        return result.structured_content.get("result", result.structured_content)
    return json.loads(result.content[0].text)


def test_tools_listed_with_schemas():
    async def go():
        async with Client(server.mcp) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert EXPECTED_TOOLS <= set(tools)
            assert "idea" in tools["create_project"].input_schema["required"]
            assert tools["studio_status"].annotations.read_only_hint is True
    anyio.run(go)


def test_full_production_through_mcp():
    async def go():
        async with Client(server.mcp) as c:
            st = data(await c.call_tool("studio_status", {}))
            assert st["providers"]["local"]["available"] and not st["providers"]["fal"]["available"]
            pid = data(await c.call_tool("create_project", {
                "idea": "A friendly whale sings to the moon. Stars dance.", "target_seconds": 8,
                "max_revisions": 1}))["project_id"]
            r = data(await c.call_tool("run_production", {"project_id": pid, "provider": "local"}))
            assert r["status"] in ("approved", "approved_with_warnings") and r["score"] >= 1
            frames = await c.call_tool("inspect_frames", {"project_id": pid, "count": 4})
            assert frames.content[0].type == "image" and frames.content[0].mime_type == "image/png"
            q = data(await c.call_tool("score_quality", {"project_id": pid}))
            assert q["weakest_areas"] and q["unverified"]
            mem = data(await c.call_tool("project_memory", {"project_id": pid}))
            assert mem["versions"] and mem["shots"]
            dash = data(await c.call_tool("open_dashboard", {}))
            assert dash["path"].endswith("dashboard.html")
            cost = data(await c.call_tool("cost_report", {"project_id": pid}))
            assert cost["total_usd"] == 0 and cost["remaining_usd"] == cost["budget_usd"]
    anyio.run(go)


def test_errors_are_readable_and_not_crashes():
    async def go():
        async with Client(server.mcp) as c:
            r = await c.call_tool("plan_shots", {"project_id": "does-not-exist"})
            assert r.is_error and "No project with id" in r.content[0].text
            r = await c.call_tool("generate_shots", {"project_id": "x", "provider": "fal"})
            assert r.is_error
            r = await c.call_tool("create_project", {"idea": "hi"})
            assert r.is_error
    anyio.run(go)


def test_research_tool():
    async def go():
        async with Client(server.mcp) as c:
            r = data(await c.call_tool("research_methods", {"problem": "flicker"}))
            assert "flicker" in r["techniques"] and r["prompt_tips"]
    anyio.run(go)
