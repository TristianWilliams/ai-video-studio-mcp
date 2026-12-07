# Decisions

- **Official MCP SDK 2.x (MCPServer)** as asked; tools return dicts, anticipated failures raise ToolError with redacted text.
- **No MCP sampling**: Claude Code does not document sampling support and the SDK marks it deprecated; Claude is used through the Anthropic SDK only when a key is set, otherwise rules. Status says which.
- **Measure, don't guess**: every inspection number comes from the file. The compression check uses bits per pixel because a block-grid metric could not tell clean from blocky clips.
- **Score cap without vision review (90)** and **cap 79 while a high issue is open**: the studio never calls a video perfect.
- **One shot-level change per shot per round** so each fix's outcome can be measured; failed fixes are rolled back and recorded.
- **Cheapest effective fix first** (trim, filter) before regeneration; never full-video regeneration.
- **Imported videos keep native resolution**; originals copied read-only.
- **Budget 0 means nothing may be spent** (video or Claude). Imports default to $1 so the Claude review can run.
- **History is verified, not assumed**: sha256 of originals and every version; Final Approval rejects a changed
  original or delivered file.
- **Re-planning drops a shot's clip only when the shot now shows something else** (description changed).
