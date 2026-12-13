---
name: qhs-probe
description: Fast O(1) pure-Rust media container, HDR/Dolby Vision, rational FPS, and audio-track inspection for QiraHub-Studio v2.0.0.
---

# `qhs-probe` — Pure-Rust Media Inspection

## Use when
- Inspecting a video or audio file's container, video codec, HDR/Dolby Vision metadata, rational FPS, duration, or audio tracks.
- Checking whether a media file has `0` audio tracks (AI-generated silent video) before dubbing or subtitling.
- Decoding or inspecting an audio track's sample rate, channel layout, or Atmos JOC core-bed fallback.

## Do NOT trigger when
- Generating or translating subtitles (use `qhs-subtitles`).
- Generating an AI dub track (use `qhs-dubbing`).
- Losslessly remuxing containers (use `qhs-remux-hdr`).

## Allowed Tools

| Tool | Purpose | CLI Equivalent |
| :--- | :--- | :--- |
| `media_probe` | O(1) bounded head+tail container, HDR/DV, and audio layout probe | `qhs probe <input> --json` |
| `sub_probe` | Media probe + GGUF model readiness check | `qhs probe <input> --json` |
| `audio_decode` | Native-rate pure-Rust audio decode with JOC/core-bed reporting | `qhs probe <input> --json` |

## Workflow
1. Call `media_probe` with `input_path` (or `sub_probe` when model readiness is also needed).
2. Report container, video codec, `hdr_format`, `dolby_vision`, `duration_ms`, and `audio_tracks` (`has_audio`, `is_silent_track`).
3. If `has_audio` is `false`, route `dub` requests to `dub-ai` with `--script` or `--subtitle`.

## Prohibited Actions
- Never invoke external `ffprobe`, `ffmpeg`, `mediainfo`, or shell subprocesses.
- Never load full media files into context.
- Never silently overwrite existing output files.

## Failure & Recovery
- `ERR_FILE_NOT_FOUND`: Verify the exact input path and report missing file.
- `ERR_NOT_REGULAR_FILE`: Reject directories, FIFOs, and device nodes; ask for a regular media file.
- `ERR_UNSUPPORTED_CODEC` / `ERR_INCOMPATIBLE_CONTAINER`: Report the unsupported codec/container directly without falling back to external tools.
- `ERR_INPUT_TOO_LARGE`: Reject oversized metadata payloads cleanly without buffering unbounded files.
- `ERR_INVALID_ARGS`: Verify `source_track_index >= 0`, `joc_mode`, and `channels_out` enum values.
