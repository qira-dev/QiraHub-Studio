---
description: Lossless zero-video-decode HDR/Dolby Vision container remux
argument-hint: "<input_path> <output_path> [--keep-audio 0,1]"
---

Primary skill: `qhs-remux-hdr`
MCP tools: `media_probe`, `mux_passthrough`, `sub_status`
CLI equivalent: `qhs remux <input_path> <output_path> --json`

Probe with `media_probe`, enqueue `mux_passthrough` (`overwrite: false`, distinct `input_path != output_path`), and poll `sub_status` to confirm `video_sha256_match == true` and MKV `mkv_timecode_scale_ns == 100000`. Reject `MOV+VP9` with `ERR_INCOMPATIBLE_CONTAINER`.
