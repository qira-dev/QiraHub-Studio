---
name: qhs
description: Offline Pure-Rust subtitle generation, multi-language translation, and quality audit via qhs MCP tools.
---

# QiraHub-Studio (`qhs`) Subtitle Workflow

1. **Inspect first:** Call `sub_probe` on the target video to verify audio tracks, duration, and model readiness.
2. **Ensure models:** If any required model is missing, call `sub_models` with `action: "pull"` (or verify with `action: "verify"`).
3. **Start asynchronously:** Call `sub_generate` with `video_path`, `langs`, `formats`, and `profile` (`precision` default, `fast` for quick drafts). It returns `job_id` immediately.
4. **Poll cleanly:** Poll `sub_status` with `job_id` until `status == "completed"` and `audit_passed == true`. Never read full `.srt`/`.vtt`/`.ass` files into context; use `sample_offset` and `sample_limit` on `sub_status` to spot-check cues.
5. **Non-destructive:** Never pass `overwrite: true` unless the user explicitly asks to replace existing subtitle files.
