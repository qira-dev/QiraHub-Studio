---
name: qhs-remux-hdr
description: Zero-video-decode lossless passthrough remuxing preserving Dolby Vision, HDR10+, HLG, chapters, co64 (>4 GiB MP4), and MKV 100,000 ns TimecodeScale.
---

# `qhs-remux-hdr` — Zero-Decode Lossless HDR/DV Remuxing

## Use when
- Remuxing `.mkv` or `.mp4` containers without decoding or re-encoding video frames.
- Preserving Dolby Vision (`dvcC`/`dvvC`/RPU NAL 62/EL NAL 63), HDR10+ (`T.35` SEI), HLG, chapters, and BCP-47 language tags.
- Muxing `> 4 GiB` MP4 files with automatic `co64` 64-bit chunk offsets.

## Do NOT trigger when
- Transcoding video codecs (QiraHub-Studio never decodes/re-encodes video).
- Generating subtitles (use `qhs-subtitles`) or AI dubs (use `qhs-dubbing`).

## Allowed Tools

| Tool | Purpose | CLI Equivalent |
| :--- | :--- | :--- |
| `media_probe` | Inspect source container, HDR/DV flags, and audio/subtitle tracks | `qhs probe <input> --json` |
| `mux_passthrough` | Enqueue zero-video-decode lossless remux job | `qhs remux <in> <out> --json` |
| `sub_status` | Verify `video_sha256_match`, `dv_preserved`, `hdr10_plus_preserved`, `co64_used` | `qhs status <job_id> --json` |
| `sub_cancel` | Cancel active remux job and remove `.part` | `qhs status <job_id> --json` |

## Workflow
1. Call `media_probe` on `input_path` to inspect container and HDR/DV metadata.
2. Call `mux_passthrough` with distinct `input_path` and `output_path` (`overwrite: false`).
3. Poll `sub_status` and confirm `video_sha256_match == true`, `audit_passed == true`, and MKV `mkv_timecode_scale_ns == 100000`.

## Prohibited Actions
- Never decode or re-encode video frames or invoke external `ffmpeg` / `mkvmerge`.
- Never target `.mov` with VP9 streams (use `.mkv`).
- Never silently overwrite existing output files or target `input == output`.

## Failure & Recovery
- `ERR_INCOMPATIBLE_CONTAINER`: Reject `MOV+VP9` or unsupported container extensions; recommend `.mkv`.
- `ERR_OUTPUT_EXISTS` / `ERR_OUTPUT_BUSY`: Target exists or is locked by an active job.
- `ERR_NOT_REGULAR_FILE` / `ERR_FILE_NOT_FOUND`: Verify regular source file path.
- `ERR_INTERNAL`: Worker panic caught cleanly and `.part` removed; inspect logs and retry.
