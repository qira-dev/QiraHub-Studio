---
description: Inspect container, video HDR/Dolby Vision metadata, rational FPS, and audio tracks
argument-hint: "<input_path>"
---

Primary skill: `qhs-probe`
MCP tools: `media_probe`
CLI equivalent: `qhs probe <input_path> --json`

Call `media_probe` with `input_path` to perform an O(1) bounded head+tail probe without decoding video frames or invoking external tools. Fail closed on `ERR_FILE_NOT_FOUND` or `ERR_NOT_REGULAR_FILE`.
