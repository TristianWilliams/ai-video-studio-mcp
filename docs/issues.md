# Issues and fixes

- Blockiness metric false positives on synthetic/graphic frames: replaced with bits-per-pixel check.
- Strobing showed up as many "glitch cuts": 3+ jumps in one shot now count as flicker.
- Tie scores delivered the older version: best version now prefers fewer open issues, then newer.
- Imported 1080x1920 video would have been downscaled on repair: native size kept.
- MCP logging notifications deprecated (2026-07-28): progress uses report_progress.
- Review: rollback reset only the database; the loop kept building on the file with the rejected fix. Now the
  working version goes back (or is re-assembled with only the fixes that worked).
- Review: Claude calls were not budget-checked and an unknown model was priced at $0. Now estimated and checked
  before each call; failed-but-billed calls are recorded; unknown models are priced like the default.
- Review: a character name like `../takes/s01_t1` could overwrite a take. Names are slugged, the image verified,
  and every take/version/original/reference path is new (`_fresh`).
- Review: a failed assembly inside apply left the project broken; now the fix is undone and marked failed.
- Review: one non-JSON provider reply stopped a paid batch; now per-shot errors, stop only on budget.
- Review: the dashboard server exposed the whole studio folder; now only the page and project videos.
- Review: fal bills 5 s or 10 s clips; the budget check used the shot length. Fixed.
- Real videos: "clipping" was a measurement error. A mono mixdown adds left and right, so loud but clean stereo
  read as clipped (39% on a clean test tone, 0.02-0.06% on channel videos). Now measured per channel.
- Real videos: the Audio agent replaced the loudness fix with a second declip, so a quiet video stayed quiet. Its
  objection no longer replaces the fix; duplicate fixes in one round are dropped.
- A fix that creates a new problem (e.g. clipping after normalising) now counts as failed and is rolled back.
- Re-review: dashboard path check now uses the decoded, resolved path (%2f traversal); tracebacks in logs are
  redacted; paid jobs that fail after starting are counted in spend; rollback re-assembly errors undo the round.
- Final review: the apply() undo snapshot was taken after the edits had already become current; now taken before.
  Normalising is only approved together with declip while clipping is open. evaluate() inspects the baseline first.
  Budget stops use a structured flag, not a word match.
- Last check: if declip had already failed, the declip rule offered it again. Now the loudness fix is held back
  instead (normalising clipped audio would make the distortion louder), and the debate log says why.
