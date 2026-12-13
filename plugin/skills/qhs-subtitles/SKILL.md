---
name: qhs-subtitles
description: Pure-Rust offline subtitle transcription, 202-language NLLB-200 translation, dual-subtitle rendering, and WAL-backed job polling.
---

# `qhs-subtitles` — Pure-Rust Subtitle & Translation Pipeline

## Use when
- Generating `.srt`, `.vtt`, `.ass`, or `.qhs.json` subtitles from a video or audio file.
- Generating stacked bilingual (`--dual`) subtitles.
- Re-translating an existing `.srt`, `.vtt`, or `.ass` file while preserving inline tags (`<i>`, `<b>`, `{\an8}`).
- Checking job progress, cancelling a running job, or verifying/pulling GGUF models.

## Do NOT trigger when
- Only inspecting media metadata (use `qhs-probe`).
- Generating AI dubbed audio tracks (use `qhs-dubbing`).
- Losslessly remuxing video/HDR containers (use `qhs-remux-hdr`).

## Allowed Tools

| Tool | Purpose | CLI Equivalent |
| :--- | :--- | :--- |
| `sub_probe` | Inspect media tracks and GGUF model readiness | `qhs probe <video> --json` |
| `sub_models` | List, SHA-256 verify, or pull offline GGUF models | `qhs models [list\|verify\|pull]` |
| `sub_generate` | Enqueue async subtitle job (`1..=200` langs) | `qhs sub <video> --langs ...` |
| `sub_translate_srt` | Translate existing `.srt`/`.vtt`/`.ass` preserving tags | `qhs translate <sub.srt> --langs ...` |
| `sub_status` | Poll stage, progress, `audit_passed`, and bounded cue slices | `qhs status <job_id> --json` |
| `sub_cancel` | Cancel active job, clean `.part`, preserve WAL | `qhs status <job_id> --json` |

## Workflow
1. Run `sub_probe` on the input video and `sub_models` (`action: "list"`) if model presence is unverified.
2. Enqueue `sub_generate` (default `overwrite: false`, `resume: true`).
3. Poll `sub_status` until `audit_passed` is `true` and `stage` is `completed`.
4. Spot-check cues via `sample_offset` and `sample_limit` (`<= 100`).

## Prohibited Actions
- Never dump full `.srt`, `.vtt`, or `.ass` files into context.
- Never invoke external `ffmpeg`, `whisper`, or shell scripts.
- Never set `overwrite: true` unless the user explicitly requested overwriting.

## Failure & Recovery
- `ERR_OUTPUT_EXISTS` / `ERR_OUTPUT_BUSY`: Report conflicting path; wait for active job or ask before `overwrite: true`.
- `ERR_QUEUE_FULL`: Wait for an active job to finish and retry.
- `ERR_MODEL_ERROR`: Run `sub_models` with `action: "pull"` or ask for `--model-dir`.
