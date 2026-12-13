---
description: Generate an EBU R128 mastered AI dub for a video with 0 temp WAVs
argument-hint: "<input_path> --output <output_path> --lang <code> [--lufs -16] [--codec opus|aac]"
---

Primary skill: `qhs-dubbing`
MCP tools: `media_probe`, `dub_generate`, `sub_status`
CLI equivalent: `qhs dub <input_path> --output <output_path> --lang <code>`

Probe with `media_probe` first, then enqueue `dub_generate` (`lufs` in `[-16, -14]`, `wsola_min`/`wsola_max` in `[0.85, 1.25]`, `overwrite: false`), and poll `sub_status` until `audit_passed == true` and `temp_wav_files_created == 0`.
