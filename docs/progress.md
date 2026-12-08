# Progress

## Done
- MCP server (official SDK 2.3, MCPServer) with 24 tools over stdio.
- Ten agents + Master loop: plan, plan review, generate, assemble, inspect, score, recommend, debate, apply, evaluate, roll back, learn, final approval.
- Measured inspection with ffmpeg/numpy; optional Claude for Director, prompt rewrites and vision review.
- Providers: local animatic, fal (queue API), Replicate (predictions API), external clips.
- SQLite project memory, budget guard, cost report, static dashboard, Markdown reports.
- 73 tests (synthetic defect clips, mocked provider APIs, in-process MCP client, review regressions).
- Code review (15 findings) fixed: file-level rollback, budget check on Claude calls, no overwrites,
  hash-checked originals and versions, safe errors, locked-down dashboard server.
- Checked end to end over real stdio by the tester worker (24 tools, run, frames, dashboard, error path).
- Checked on real channel videos: -17.2 and -18.0 LUFS brought to about -14.5 LUFS; no real clipping
  (the earlier clipping reading was a mono-mixdown measuring bug, now fixed).

## Next
- Live-test fal and Replicate once keys are added.
- Image-to-video with character reference images for fal models that support it.
- Optional voice-over and music providers.
