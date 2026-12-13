---
description: Re-translate an existing subtitle file while preserving inline formatting tags
argument-hint: "<subtitle_path> --langs <codes> [--source-lang <code>] [--formats srt,vtt,ass]"
---

Primary skill: `qhs-subtitles`
MCP tools: `sub_translate_srt`
CLI equivalent: `qhs translate <subtitle_path> --langs <codes>`

Call `sub_translate_srt` with `subtitle_path` (`.srt`, `.vtt`, or `.ass`) and target `langs` (`overwrite: false` by default). Preserve all inline tags (`<i>`, `<b>`, `<u>`, `{\an8}`) and fail closed on `ERR_OUTPUT_EXISTS`.
