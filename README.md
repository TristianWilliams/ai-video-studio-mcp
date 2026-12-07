# AI Video Studio MCP

A working multi-agent video production server for the Model Context Protocol, built on the
official MCP Python SDK. A **Master Agent** runs ten independent agents through an automatic
improvement loop: plan, generate, inspect, find mistakes, fix only the broken parts, re-inspect,
repeat until the quality target, revision limit or budget, then deliver with a quality report.

```
idea → Director (brief, prompt) → Director + Cinematography (scenes, shots) → plan review by 5 agents
     → generate shots (local / fal / Replicate / any external tool)
     → assemble v1 → Visual, Audio, Editing, Cinematography, Character inspect → Quality Control scores 1-100
     → Improvement proposes fixes → other agents challenge them → Master decides
     → apply to ONLY the affected shots or the audio → new version → re-inspect → learn → repeat
     → Final Approval re-measures independently → verdict + report
```

## What is real, and what needs a key

Nothing here pretends. `studio_status` reports what is actually configured.

| Part | Status |
|---|---|
| Visual, Audio, Editing, Cinematography, Character inspection | **Measured** on the real file with ffmpeg + numpy (black/frozen frames, flicker, blur, glitch cuts, exposure, shake, bitrate, loudness LUFS, true peak, clipping, silence, level jumps, colour drift). Works offline, no keys. |
| Quality Control, Improvement, debate, rollback, learning | Works offline. Rules + the studio's own success statistics. |
| Director, Improvement prompt rewrites, vision review | Use **Claude** (Anthropic API) when `ANTHROPIC_API_KEY` is set; otherwise built-in rules. Status shows which. |
| `local` provider | Free storyboard **animatic** (cards with the shot text and a camera move). Not AI footage; for previz and testing. |
| `fal` provider | fal.ai queue API. Written to the documented API and tested against a mocked server. Needs `FAL_KEY`; not yet run live from this repo. |
| `replicate` provider | Replicate predictions API. Same status. Needs `REPLICATE_API_TOKEN` and `REPLICATE_VIDEO_MODEL`. |
| `external` provider | Returns shot briefs. Make the clips with any tool (another MCP server, an app, a camera), then `register_clip`. |
| Character consistency | A colour/palette signature compared with the reference image or the other shots. It is **not** face recognition. |
| Not measured | Lip sync, voice quality, music taste. Without a vision review nobody checks the picture shows the right things, so the score is capped at 90 and the report says so. |

## Install

Needs Python 3.11+ and ffmpeg (with ffprobe) on the PATH.

```bash
git clone https://github.com/TristianWilliams/ai-video-studio-mcp
cd ai-video-studio-mcp
uv venv && uv pip install -e ".[dev]"      # or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m video_studio status    # shows ffmpeg, agents, providers
.venv/bin/python -m pytest                 # 72 tests, about 3 minutes
```

### Connect it

Claude Code:

```bash
claude mcp add video-studio -- /path/to/ai-video-studio-mcp/.venv/bin/python -m video_studio
# with keys (only the ones you have):
claude mcp add video-studio -e FAL_KEY=... -e ANTHROPIC_API_KEY=... -- /path/.venv/bin/python -m video_studio
```

Claude Desktop (`claude_desktop_config.json`):

```json
{"mcpServers": {"video-studio": {
  "command": "/path/to/ai-video-studio-mcp/.venv/bin/python", "args": ["-m", "video_studio"],
  "env": {"FAL_KEY": "...", "ANTHROPIC_API_KEY": "..."}}}}
```

Or with uv and no install: `uvx --from git+https://github.com/TristianWilliams/ai-video-studio-mcp video-studio-mcp`.

## Required connections (all optional)

| Variable | For | Where to get it |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude for Director, prompt rewrites and the vision review | console.anthropic.com (or `ant auth login` and set `VIDEO_STUDIO_LLM=on`) |
| `FAL_KEY` | fal.ai video generation | fal.ai dashboard → API keys |
| `FAL_VIDEO_MODEL` | fal model id (default `fal-ai/kling-video/v2.5-turbo/pro/text-to-video`) | fal.ai/models |
| `REPLICATE_API_TOKEN` | Replicate generation and the live model list | replicate.com → API tokens |
| `REPLICATE_VIDEO_MODEL` | `owner/name` of a text-to-video model | replicate.com/collections/text-to-video (`research_methods(live=true)` lists them) |
| `REPLICATE_EXTRA_INPUT` | Extra model inputs as JSON, e.g. `{"duration": 5}` | the model's API page |
| `VIDEO_STUDIO_HOME` | Where projects live (default `~/.video-studio`) | |
| `VIDEO_STUDIO_LLM` | `auto` (default), `on`, `off` | |
| `VIDEO_STUDIO_LLM_MODEL` | default `claude-opus-5-5` | |

Keys are read only from the server's environment. They are never stored in the database, the
logs, reports or tool output; every message that leaves the server passes through `redact()`.
Claude calls use server-side refusal fallbacks (`fallbacks: "default"`) and retry without them if
the API rejects the option.

## Tools

| Step | Tool | What it does |
|---|---|---|
| | `studio_status` | ffmpeg, agent modes, provider readiness, limits |
| 1 | `create_project` | idea, aspect, length, **quality_target**, **max_revisions**, **budget_usd** |
| 2 | `optimize_prompt` | Director writes the brief and optimized prompt |
| 3 | `plan_shots` | scenes and shots; camera, size and light per shot |
| 4 | `review_plan` | Director, Cinematography, Character, Editing, Research fix the plan |
| | `set_character` | character bible entry (+ optional reference image) |
| 5 | `generate_shots` | local / fal / replicate / external (budget-checked before spending) |
| | `register_clip`, `import_video` | bring in clips or a whole existing video |
| | `assemble_version` | join current takes into a new numbered version (cut or fade) |
| 6-7 | `inspect_video` | all inspection agents + score; can inspect any file via `source` |
| | `inspect_frames` | contact-sheet image with timestamps so the model can look |
| | `analyze_audio`, `check_character_consistency`, `score_quality` | single-agent views |
| 8 | `recommend_corrections` | Improvement proposes, others challenge, Master decides |
| 9-11 | `apply_corrections` | fixes only affected shots/audio, re-inspects, records outcome, rolls back failures |
| | `compare_versions` | fixed / new / unchanged problems and changed shots |
| 12 | `final_approval` | independent re-measure, verdict, Markdown report |
| all | `run_production` | the whole loop in one call |
| | `project_memory`, `research_methods`, `cost_report`, `open_dashboard` | memory, techniques, spend, dashboard |

## The agents

| Agent | Job | Challenges others when |
|---|---|---|
| Director | brief, optimized prompt, shot list, story review | |
| Cinematography | shot size, camera, light; exposure and shake checks | sharpening a shot whose blur is motion blur |
| Character | character bible; colour-drift check per shot | a colour fix for a shot that is too far off |
| Editing | coverage, length, pacing, trims | regenerating a shot whose defect could be trimmed off |
| Visual Inspection | black, frozen, flicker, blur, glitch cuts, bitrate, fps, size; Claude vision review | a trim that would throw away most of a shot |
| Audio | LUFS, true peak, clipping, silence, jumps, DC, A/V length | normalising clipped audio; crossfades for jumps that are not at cuts |
| Quality Control | 1-100 score, sub-scores, weakest areas, caps, unverified list | |
| Improvement | cheapest fix likely to work, from learned success rates | |
| Research | technique library, the studio's track record, live model lists | a fix that keeps failing (smoothed success rate under 30% after 3 tries) |
| Final Approval | fresh re-measure, budget and history checks, verdict | |

The Master also vetoes any fix that would go over budget. Every proposal, challenge and decision
is stored and shown on the dashboard.

## Safety rails

- **Revision limit** per project (hard cap 10) and **quality target** (default 80).
- **Budget**: every paid call (video generation or Claude) is estimated and checked against the
  budget *before* it runs; if it does not fit, the step is skipped (Claude) or the run stops (video).
  `budget_usd=0` means nothing may be spent. Provider prices are estimates (fal bills 5 s or 10 s
  clips, and the check uses that; override prices in `$VIDEO_STUDIO_HOME/prices.json`). Claude costs
  come from real token usage, including calls that failed but were billed. `cost_report` shows both.
- **Never destructive**: imported originals are copied, made read-only and fingerprinted (sha256);
  every edit or regeneration is a new take file and every assembly a new version file, and no
  existing take, version or original is ever written over. Final Approval re-checks the originals
  and every version byte for byte. A failed fix is rolled back: the shot returns to its previous
  take and the working video goes back to the last good version (or is re-assembled with only the
  fixes that worked). The best-scoring version is delivered.
- **Learning**: each fix is judged by whether its problem is gone and the score did not drop;
  results feed the next choice in every project (`project_memory`, dashboard).
- Logs go to `$VIDEO_STUDIO_HOME/logs/studio.log` and stderr, never stdout (stdio transport).

## Dashboard

![Dashboard: projects, delivered video, open issues, corrections and the score per version](docs/dashboard.png)

`open_dashboard` writes `$VIDEO_STUDIO_HOME/dashboard.html`. To play the videos in it (the local
server only serves the page and the project videos, never the database, logs or settings):

```bash
.venv/bin/python -m video_studio dashboard --serve     # http://127.0.0.1:8765/dashboard.html
```

## Data layout

```
$VIDEO_STUDIO_HOME/
  studio.db                      projects, shots, takes, versions, findings, corrections, costs, debate, lessons
  dashboard.html
  projects/<id>/originals/       imported source, read-only
  projects/<id>/takes/           s01_t1.mp4, s01_t2.mp4 ...  (every take kept)
  projects/<id>/versions/        v1.mp4, v2.mp4 ...           (every version kept)
  projects/<id>/reports/         v1_report.json ..., final_report_v2.md ..., final_report.md (latest)
```

## Checked on real videos

Two finished kids' videos were imported and run through the loop without keys. Both were quieter than the
-14 LUFS web reference (-17.2 and -18.0 LUFS); the studio normalised them to about -14.5 LUFS with no
clipping, kept the originals byte for byte, and on one video tried a colour fix on the title shot, measured
that it did not help, and rolled it back while keeping the loudness fix. An early version reported false
clipping on these files: it mixed stereo to mono before measuring, and left + right added up past full
scale. Audio is now measured per channel, and a test covers it.

## Tests

`pytest` runs 72 tests with no network and no keys: synthetic clips with known defects (black
heads, frozen middles, strobing, blur, clipped and silent audio) go through the real loop with a
test provider; fal and Replicate run against mocked servers that follow their documented APIs;
the MCP server is exercised through the SDK's in-process client.

## License

MIT
