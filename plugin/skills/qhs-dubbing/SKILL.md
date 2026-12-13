---
name: qhs-dubbing
description: Pure-Rust emotion-preserving AI dubbing with EBU R128 mastering (-16 LUFS / -1.0 dBTP), WSOLA sync, 0 temp WAVs, and 0-audio script/subtitle support.
---

# `qhs-dubbing` — Pure-Rust AI Dubbing Engine

## Use when
- Generating a dubbed audio/video output with EBU R128 loudness mastering (`-16` to `-14 LUFS`, `-1.0 dBTP` ceiling) and `opus` or `aac` encoding.
- Dubbing a `0`-audio AI-generated video using an external `--script` or `--subtitle` timing source.

## Do NOT trigger when
- Only generating text subtitles (use `qhs-subtitles`).
- Only remuxing existing streams without dubbing (use `qhs-remux-hdr`).
- Only inspecting media metadata (use `qhs-probe`).

## Allowed Tools

| Tool | Purpose | CLI Equivalent |
| :--- | :--- | :--- |
| `media_probe` | Verify `has_audio`, duration, and container before dubbing | `qhs probe <input> --json` |
| `dub_generate` | Enqueue async pure-Rust dubbing job (`0` temp WAVs) | `qhs dub <input> -o <out> --lang <c>` |
| `sub_status` | Poll `lufs_integrated`, `true_peak_dbtp`, `timeline_drift_ms`, `audit_passed` | `qhs status <job_id> --json` |
| `sub_cancel` | Cancel active dubbing job and clean up `.part` | `qhs status <job_id> --json` |

## Workflow
1. Call `media_probe` first to check `has_audio` and `duration_ms`.
2. For `0`-audio videos, supply **exactly one** of `script_path` OR `subtitle_path` (never both).
3. Keep `lufs` in `[-16.0, -14.0]` (default `-16.0`), `wsola_min`/`wsola_max` in `[0.85, 1.25]`, and `overwrite: false`.
4. Poll `sub_status` and verify `temp_wav_files_created == 0`, `timeline_drift_ms < 0.1`, and `audit_passed == true`.

## Prohibited Actions
- Never create temporary `.wav` files or call external `ffmpeg` / `sox`.
- Never pass both `script_path` and `subtitle_path` in the same call.
- Never silently overwrite existing output files.

## Failure & Recovery
- `ERR_NO_AUDIO_NEEDS_SCRIPT`: Input has `0` audio tracks; ask user for `script_path` or `subtitle_path`.
- `ERR_AMBIGUOUS_TIMING_SOURCE`: Both `script_path` and `subtitle_path` were supplied; ask user to pick one.
- `ERR_INPUT_TOO_LARGE`: Script/subtitle exceeds `16 MiB` limit.
- `ERR_INCOMPATIBLE_CONTAINER`: `--codec aac` cannot target `.webm`; switch to `opus` or `.mkv`/`.mp4`.
- `ERR_DRIFT_LIMIT`: Sync drift exceeded `0.1 ms`; tighten WSOLA bounds or inspect source timestamps.
