---
description: Check status, quality metrics, and spot-check cues of a running or completed qhs job
argument-hint: "<job_id> [--sample-offset <n>] [--sample-limit <1..100>]"
---

Primary skill: `qhs-subtitles`
MCP tools: `sub_status`
CLI equivalent: `qhs status <job_id> --json`

Call `sub_status` with `job_id` (and optional bounded `sample_offset` / `sample_limit` in `1..=100`). Never read full subtitle files into context.
