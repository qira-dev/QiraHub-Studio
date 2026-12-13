---
description: Generate stacked bilingual subtitles for a video file
argument-hint: "<video_path> --langs <codes> [--formats srt,vtt,ass]"
---

Primary skill: `qhs-subtitles`
MCP tools: `sub_probe`, `sub_generate`, `sub_status`
CLI equivalent: `qhs sub-dual <video_path> --langs <codes>`

Probe the video with `sub_probe`, call `sub_generate` with `dual: true` (`overwrite: false` by default), and poll `sub_status` until `audit_passed` is `true`. Never dump full subtitle files into context.
