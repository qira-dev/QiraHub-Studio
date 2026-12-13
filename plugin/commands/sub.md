---
description: Generate subtitles for a video file using qhs
argument-hint: "<video_path> --langs <codes> [--formats srt,vtt,ass] [--profile fast|precision]"
---

Primary skill: `qhs-subtitles`
MCP tools: `sub_probe`, `sub_models`, `sub_generate`, `sub_status`
CLI equivalent: `qhs sub <video_path> --langs <codes> [--formats srt,vtt,ass]`

Probe the video with `sub_probe`, verify models via `sub_models`, enqueue subtitle generation via `sub_generate` (`overwrite: false` by default), and poll `sub_status` until `audit_passed` is `true`. Fail closed on `ERR_OUTPUT_EXISTS` or `ERR_QUEUE_FULL`.
