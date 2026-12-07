"""AI Video Studio MCP server (official MCP Python SDK, MCPServer)."""

from __future__ import annotations

import functools
import inspect
import json
import os
from typing import Annotated, Literal

import anyio
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from . import __version__
from .config import ASPECTS, LIMITS, redact, studio_home
from .dashboard import write_dashboard
from .llm import get_llm
from .log import get_logger
from .master import StudioError, Studio
from .media import MediaError, contact_sheet, ffmpeg_version
from .providers import ProviderError, provider_status
from .store import NotFound

log = get_logger("server")

INSTRUCTIONS = """AI Video Studio: a Master Agent coordinating ten agents (Director, Cinematography, Character,
Editing, Visual Inspection, Audio, Quality Control, Improvement, Research, Final Approval).

Fast path: create_project -> run_production (plans, generates, inspects, fixes only the problem shots, repeats
until the quality target or the revision limit, then Final Approval delivers a report).
Existing video: import_video (or inspect_video with source=...) -> run_production to repair it.
Step by step: optimize_prompt, plan_shots, review_plan, generate_shots, assemble_version, inspect_video,
recommend_corrections, apply_corrections, compare_versions, final_approval.

Providers: 'local' is a free storyboard animatic (not AI footage). 'fal' and 'replicate' need API keys in the
server environment. 'external' returns shot briefs: make each clip with any other tool (another MCP server, an app),
then call register_clip. Call studio_status first to see what is configured. Scores are never 100 by default:
without a vision review the score is capped and the report lists what was not verified."""

mcp = MCPServer("AI Video Studio", instructions=INSTRUCTIONS, version=__version__)
_studio: Studio | None = None

RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
PAID = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True)

ProjectId = Annotated[str, Field(description="Project id from create_project, import_video or project_memory")]
Version = Annotated[int | None, Field(description="Version number; default is the current version", ge=1)]
Provider = Literal["local", "fal", "replicate", "external"]


def studio() -> Studio:
    global _studio
    if _studio is None:
        _studio = Studio()
    return _studio


def set_studio(s: Studio | None) -> None:
    global _studio
    _studio = s


EXPECTED = (StudioError, NotFound, MediaError, ProviderError, ValueError, FileNotFoundError, PermissionError)


def _tool_error(fn, e: Exception) -> ToolError:
    if isinstance(e, ToolError):
        return e
    if isinstance(e, EXPECTED):
        return ToolError(redact(e))
    # Anything else is a bug: log it (the log is redacted) and still give the caller a readable, safe message.
    log.exception("tool %s crashed", fn.__name__)
    return ToolError(redact(f"Internal error in {fn.__name__} ({type(e).__name__}): {e}. Details are in the log."))


def safe(fn):
    """Turn every failure into a readable tool error with secrets removed."""
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def awrap(*a, **k):
            try:
                return await fn(*a, **k)
            except Exception as e:
                raise _tool_error(fn, e) from e
        return awrap

    @functools.wraps(fn)
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:
            raise _tool_error(fn, e) from e
    return wrap


def _progress(ctx: Context | None):
    if ctx is None:
        return None

    step = {"n": 0}

    def say(msg: str) -> None:
        step["n"] += 1
        try:
            anyio.from_thread.run(functools.partial(ctx.report_progress, step["n"], None, msg))
        except Exception:  # progress is best-effort; never fail a run over it
            pass
    return say


# ---------------------------------------------------------------- status
@mcp.tool(annotations=RO)
@safe
def studio_status() -> dict:
    """What is configured: ffmpeg, which agents use Claude vs rules, which video providers are ready, limits."""
    llm = get_llm()
    llm_on = llm.available()
    claude = (" + claude" + ("" if llm.last_ok else " (configured, not yet confirmed by a real call)")) if llm_on else ""
    replicate_ok = bool(os.environ.get("REPLICATE_API_TOKEN"))
    return {
        "version": __version__, "studio_home": str(studio_home()), "ffmpeg": ffmpeg_version() or "MISSING - install ffmpeg",
        "agents": {
            "director": ("claude" + claude[len(" + claude"):]) if llm_on else "rules", "cinematography": "rules",
            "character": "measured (colour signature) + rules", "editing": "measured + rules",
            "visual_inspection": "measured" + claude.replace("claude", "claude vision", 1),
            "audio": "measured", "quality_control": "measured", "improvement": "rules" + claude,
            "research": "technique library + learned results" + (" + live Replicate model list" if replicate_ok else ""),
            "final_approval": "independent re-measure" + claude.replace("claude", "claude vision", 1),
        },
        "llm": llm.status(), "providers": provider_status(),
        "limits": {"max_revisions": LIMITS.max_revisions_cap, "max_budget_usd": LIMITS.max_budget_usd_cap,
                   "max_shots": LIMITS.max_shots, "max_video_seconds": LIMITS.max_video_seconds},
        "aspects": list(ASPECTS),
    }


# ---------------------------------------------------------- plan
@mcp.tool(annotations=WRITE)
@safe
def create_project(
    idea: Annotated[str, Field(description="The video idea in plain words")],
    title: str | None = None,
    style: Annotated[str | None, Field(description="Visual style, e.g. 'bright 3D cartoon'")] = None,
    aspect: Literal["16:9", "9:16", "1:1"] = "16:9",
    target_seconds: Annotated[float, Field(ge=3, le=600)] = 30,
    quality_target: Annotated[int, Field(ge=1, le=100, description="Score to reach before stopping")] = 80,
    max_revisions: Annotated[int, Field(ge=0, le=10, description="Most improvement rounds")] = 3,
    budget_usd: Annotated[float, Field(ge=0, le=200, description="Spending cap for paid providers")] = 5.0,
) -> dict:
    """Step 1: start a project from an idea, with its quality target, revision limit and budget."""
    p = studio().create_project(idea, title, style, aspect, target_seconds, quality_target, max_revisions, budget_usd)
    return {"project_id": p["id"], "title": p["title"], "folder": str(studio().store.project_dir(p["id"])),
            "next": "run_production, or optimize_prompt -> plan_shots -> review_plan -> generate_shots"}


@mcp.tool(annotations=WRITE)
@safe
def optimize_prompt(project_id: ProjectId) -> dict:
    """Step 2: the Director turns the idea into a production brief and an optimized prompt."""
    return studio().optimize_prompt(project_id)


@mcp.tool(annotations=WRITE)
@safe
def plan_shots(project_id: ProjectId) -> dict:
    """Step 3: the Director breaks the story into scenes and shots; Cinematography adds camera and light."""
    return studio().plan_shots(project_id)


@mcp.tool(annotations=WRITE)
@safe
def review_plan(project_id: ProjectId) -> dict:
    """Step 4: Director, Cinematography, Character, Editing and Research review the shot list and fix it."""
    return studio().review_plan(project_id)


@mcp.tool(annotations=WRITE)
@safe
def set_character(
    project_id: ProjectId,
    name: str,
    description: Annotated[str, Field(description="Exact look: shape, colours, clothes, features")],
    reference_image: Annotated[str | None, Field(description="Optional local image path of the character")] = None,
) -> dict:
    """Add a character to the bible. Their description goes into every shot they appear in."""
    return studio().set_character(project_id, name, description, reference_image)


# ------------------------------------------------------ generate
@mcp.tool(annotations=PAID)
@safe
async def generate_shots(
    project_id: ProjectId,
    provider: Provider = "local",
    shot_ids: list[str] | None = None,
    only_missing: bool = True,
    ctx: Context | None = None,
) -> dict:
    """Step 5: generate clips for the shots. 'local' is free (animatic); fal/replicate cost money and stop at the
    budget; 'external' returns briefs to generate elsewhere and hand back with register_clip."""
    return await anyio.to_thread.run_sync(functools.partial(
        studio().generate_shots, project_id, provider, shot_ids, only_missing, _progress(ctx)))


@mcp.tool(annotations=WRITE)
@safe
def register_clip(
    project_id: ProjectId,
    shot_id: str,
    source: Annotated[str, Field(description="Local file path or https URL of the clip")],
) -> dict:
    """Hand the studio a clip made anywhere else (another MCP server, an app, a camera) as a new take of a shot."""
    return studio().register_clip(project_id, shot_id, source)


@mcp.tool(annotations=WRITE)
@safe
def import_video(
    source: Annotated[str, Field(description="Local video path or https URL")],
    title: str | None = None,
    quality_target: Annotated[int, Field(ge=1, le=100)] = 80,
    max_revisions: Annotated[int, Field(ge=0, le=10)] = 3,
    budget_usd: Annotated[float, Field(ge=0, le=200, description="Spending cap (only Claude review costs money "
                                       "here; repairs are free)")] = 1.0,
) -> dict:
    """Bring in an existing video to inspect and repair. The original is kept read-only and never changed."""
    r = studio().import_video(source, title, quality_target, max_revisions, budget_usd)
    return {"project_id": r["project"]["id"], "shots_detected": r["shots"], "original": r["original"],
            "probe": r["probe"], "next": "inspect_video or run_production"}


@mcp.tool(annotations=WRITE)
@safe
async def assemble_version(project_id: ProjectId, transition: Literal["cut", "fade"] | None = None) -> dict:
    """Join the current take of every shot into a new numbered version (older versions are kept)."""
    s = studio()
    if transition:
        post = dict(s.store.project(project_id).get("post") or {})
        post["transition"] = transition
        s.store.update_project(project_id, post=post)
    return await anyio.to_thread.run_sync(functools.partial(s.assemble, project_id, "Manual assembly"))


# ------------------------------------------------------- inspect
@mcp.tool(annotations=WRITE)
@safe
async def inspect_video(
    project_id: ProjectId | None = None,
    source: Annotated[str | None, Field(description="Inspect any video file/URL (imports it as a project)")] = None,
    version: Version = None,
    semantic: Annotated[bool, Field(description="Also run the Claude vision review if configured")] = True,
) -> dict:
    """Steps 6-7: Visual, Audio, Editing, Cinematography and Character agents inspect a version and list
    every mistake with times and shots; Quality Control scores it 1-100."""
    s = studio()
    if source:
        project_id = (await anyio.to_thread.run_sync(s.import_video, source))["project"]["id"]
    if not project_id:
        raise ToolError("Give project_id or source.")
    res = await anyio.to_thread.run_sync(functools.partial(s.inspect, project_id, version, semantic))
    return {"project_id": project_id, **res}


@mcp.tool(annotations=RO)
@safe
async def inspect_frames(project_id: ProjectId, version: Version = None,
                         count: Annotated[int, Field(ge=4, le=36)] = 12) -> list:
    """A contact sheet of frames (labelled with times) so you can look at the video yourself."""
    s = studio()
    v = s.store.version(project_id, version)
    png, times = await anyio.to_thread.run_sync(functools.partial(contact_sheet, v["path"], count, 4))
    order = (v.get("takes") or {}).get("order", [])
    text = json.dumps({"version": v["number"], "frame_times": times,
                       "shots": [{"shot_id": o["shot_id"], "start": o["start"], "end": o["end"]} for o in order]})
    return [Image(data=png, format="png"), text]


def _agent_view(project_id: str, version: int | None, agent: str) -> dict:
    s = studio()
    res = s.inspect(project_id, version)
    return {"version": res["version"],
            "findings": [f for f in res["findings"] if f["agent"] == agent],
            "agent": next((a for a in res["agents"] if a["agent"] == agent), None),
            "measurements": {k: res["analysis"].get(k) for k in ("loudness", "audio", "silence_segments", "has_audio")}
            if agent == "audio" else None}


@mcp.tool(annotations=RO)
@safe
async def analyze_audio(project_id: ProjectId, version: Version = None) -> dict:
    """Audio agent: loudness (LUFS), true peak, clipping, silence gaps, level jumps, DC offset, A/V length."""
    return await anyio.to_thread.run_sync(_agent_view, project_id, version, "audio")


@mcp.tool(annotations=RO)
@safe
async def check_character_consistency(project_id: ProjectId, version: Version = None) -> dict:
    """Character agent: how far each shot's look drifts from the reference image or the other shots."""
    return await anyio.to_thread.run_sync(_agent_view, project_id, version, "character")


@mcp.tool(annotations=RO)
@safe
async def score_quality(project_id: ProjectId, version: Version = None) -> dict:
    """Quality Control: the 1-100 score, sub-scores, weakest areas, caps and what was not verified."""
    res = await anyio.to_thread.run_sync(studio().inspect, project_id, version)
    return {k: res[k] for k in ("version", "score", "subscores", "weakest_areas", "caps", "unverified", "open_issues")}


# ------------------------------------------------------- improve
@mcp.tool(annotations=WRITE)
@safe
async def recommend_corrections(project_id: ProjectId, provider: Provider | None = None) -> dict:
    """Step 8: Improvement proposes fixes; the other agents challenge them; the Master decides. Returns approved and
    rejected corrections with the debate."""
    return await anyio.to_thread.run_sync(studio().recommend, project_id, provider)


@mcp.tool(annotations=PAID)
@safe
async def apply_corrections(project_id: ProjectId, correction_ids: list[int] | None = None,
                            ctx: Context | None = None) -> dict:
    """Step 9: apply approved corrections to ONLY the affected shots or the audio, then assemble a new version and
    evaluate it (fixes that made things worse are rolled back and remembered)."""
    s = studio()
    res = await anyio.to_thread.run_sync(functools.partial(s.apply, project_id, correction_ids, _progress(ctx)))
    if res.get("new_version"):
        res["evaluation"] = await anyio.to_thread.run_sync(s.evaluate, project_id, res["from_version"],
                                                           res["new_version"])
    return res


@mcp.tool(annotations=RO)
@safe
async def compare_versions(project_id: ProjectId, version_a: Annotated[int, Field(ge=1)],
                           version_b: Annotated[int, Field(ge=1)]) -> dict:
    """What got fixed, what got worse and which shots changed between two versions."""
    return await anyio.to_thread.run_sync(studio().compare_versions, project_id, version_a, version_b)


@mcp.tool(annotations=WRITE)
@safe
async def final_approval(project_id: ProjectId, version: Version = None) -> dict:
    """Step 12: an independent re-inspection and verdict (approved / approved_with_warnings / rejected) with a
    Markdown quality report."""
    return await anyio.to_thread.run_sync(studio().final_approval, project_id, version)


@mcp.tool(annotations=PAID)
@safe
async def run_production(
    project_id: ProjectId,
    provider: Provider | None = None,
    quality_target: Annotated[int | None, Field(ge=1, le=100)] = None,
    max_revisions: Annotated[int | None, Field(ge=0, le=10)] = None,
    budget_usd: Annotated[float | None, Field(ge=0, le=200)] = None,
    ctx: Context | None = None,
) -> dict:
    """The whole loop: brief, plan, plan review, generate, inspect, fix only problem sections, re-inspect, repeat
    until the quality target / revision limit / budget, then final approval and a report."""
    return await anyio.to_thread.run_sync(functools.partial(
        studio().run_production, project_id, provider, quality_target, max_revisions, budget_usd, _progress(ctx)))


# ------------------------------------------------------- memory
@mcp.tool(annotations=RO)
@safe
def project_memory(project_id: ProjectId | None = None) -> dict:
    """Shared project memory: brief, shots, every take, versions, corrections and outcomes, history. Without a
    project id: all projects, recurring mistakes and what the studio has learned."""
    return studio().memory(project_id)


@mcp.tool(annotations=RO)
@safe
def research_methods(
    problem: Annotated[str, Field(description="A problem such as 'flicker', or empty for everything")] = "",
    live: Annotated[bool, Field(description="Also list current Replicate text-to-video models (needs token)")] = False,
) -> dict:
    """Research agent: known techniques for a problem, the studio's own success rates, prompt tips."""
    s = studio()
    rep = s.agents["research"].advise(None, problem, store=s.store, live=live)
    return {"mode": rep.mode, **rep.data}


@mcp.tool(annotations=RO)
@safe
def cost_report(project_id: ProjectId | None = None) -> dict:
    """Money spent per project and service, against the budget. Provider costs are estimates unless marked."""
    s = studio()
    rows = s.store.costs(project_id)
    by: dict[str, float] = {}
    for r in rows:
        by[r["service"]] = round(by.get(r["service"], 0) + r["usd"], 6)
    out = {"total_usd": round(sum(r["usd"] for r in rows), 6), "by_service": by,
           "estimated_entries": sum(1 for r in rows if r["estimated"]), "entries": rows[-50:]}
    if project_id:
        p = s.store.project(project_id)
        out.update(budget_usd=p["budget_usd"], remaining_usd=round(p["budget_usd"] - s.store.spent(project_id), 6))
    return out


@mcp.tool(annotations=WRITE)
@safe
def open_dashboard() -> dict:
    """Write the production dashboard HTML and return its path. Serve it with: python -m video_studio dashboard --serve"""
    path = write_dashboard(studio().store)
    return {"path": str(path), "serve": "python -m video_studio dashboard --serve  (then open http://127.0.0.1:8765/dashboard.html)"}


def main() -> None:
    mcp.run()
