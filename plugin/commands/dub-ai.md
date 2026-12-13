---
description: Dub a 0-audio AI-generated video from an external script or subtitle file
argument-hint: "<input_path> --output <output_path> --lang <code> (--script <path> | --subtitle <path>)"
---

Primary skill: `qhs-dubbing`
MCP tools: `media_probe`, `dub_generate`, `sub_status`
CLI equivalent: `qhs dub-ai <input_path> --output <output_path> --lang <code> --script <path>`

For `0`-audio videos, call `dub_generate` with **exactly one** of `script_path` OR `subtitle_path` (`<= 16 MiB`). Fail closed on `ERR_NO_AUDIO_NEEDS_SCRIPT` or `ERR_AMBIGUOUS_TIMING_SOURCE`.
