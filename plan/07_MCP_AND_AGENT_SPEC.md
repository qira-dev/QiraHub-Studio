# 07 — MCP Server, Agent Skill, Plugin, Commands & Hooks Specification

All 22 MCP/Agent decisions below were verified via `decision-make-mcp` (`d1.3-ultra`, 2 rounds, `97.1%–99.92%` confidence). **MCP + CLI are first-class before any Web/Desktop UI.**

## 1. Transport & Security
- **Primary Transport:** `qhsub mcp` (`stdio`, JSON-RPC 2.0) — default for Claude Code, OpenCode, and AntiGravity.
- **Optional Local HTTP Transport:** `qhsub mcp --http 127.0.0.1:<port>` (Streamable HTTP/SSE).
  - MUST bind strictly to `127.0.0.1` (never `0.0.0.0`).
  - MUST enforce auto-generated CSPRNG `Authorization: Bearer <token>` + strict `Origin` header validation (DNS rebinding protection).
- **Control-Plane Latency Guarantee:** `sub_probe`, `sub_status`, `sub_cancel`, and `sub_models` run on an isolated async control-plane thread guaranteed to respond in **`<= 50 ms`** even while 4 worker cores are at 100% load.

## 2. Focused 6-Tool Surface (Strict JSON Schema, `additionalProperties: false`)
1. **`sub_probe`**: Fast `<200ms` container/audio-track/duration/codec inspection + disk & model readiness check.
2. **`sub_generate`**: Synchronous `<200ms` pre-flight validation -> pushes job to **disk-backed FIFO queue (`max_concurrent_jobs = 1` default)** -> returns `job_id` immediately (never blocks 60s+ MCP timeouts).
   - Params: `video_path`, `langs` (array, max 200), `formats` (`["srt"|"vtt"|"ass"|"json"]`), `profile` (`"fast"|"precision"`), `force_lang`, `audio_track`, `dual` (`bool`), `overwrite` (`bool`, default `false`), `resume` (`bool`, default `true`), `ffmpeg_fallback` (`bool`, default `false`).
3. **`sub_translate_srt`**: Direct `.srt`/`.vtt`/`.ass` re-translation into N target languages without ASR, protecting inline formatting tags (`<i>`, `<b>`, `{\an8}`) around NLLB-200 calls.
4. **`sub_status`**: Instant status (`queued | running | completed | failed | cancelled`), stage (`demux | vad | asr | translate | audit`), `progress_pct`, `eta_secs`, `audit_passed`, generated file paths, cue counts, `detected_langs`, `rtf`, first 3 sample cues, plus optional `sample_offset` / `sample_limit` for token-safe spot checking. **NEVER dumps full `.srt` bodies into LLM context.**
5. **`sub_cancel`**: Gracefully cancels a queued/running job and preserves completed WAL chunks for future resume.
6. **`sub_models`**: Lists installed GGUF models, verifies SHA256 integrity, or triggers verified download/update.

## 3. Disk-Backed Job Registry & Post-Generation Audit
- **Persistence:** Job metadata (`job.json`) + `wal.jsonl` live in `~/.cache/qhsub/jobs/<job_id>/` so MCP server restarts never lose running/completed job state.
- **Automated Post-Gen Precision Audit:** Before `sub_status` transitions to `completed`, `qhsub` runs a `<50ms` integrity audit: monotonic timestamps, zero negative/overlapping cue durations, 100% valid UTF-8 NFC, cue-count parity across all target languages, and non-empty file verification (`audit_passed: true`).

## 4. MCP Resources & Progress Notifications
- **Resources:**
  - `sub://languages` — Full 200 FLORES-200 / ISO-639 language table.
  - `sub://capabilities` — Active CPUID SIMD path (`AVX-512` / `AVX2+FMA` / `NEON`), physical cores, available RAM, installed models.
  - `sub://jobs/{id}/summary` — Compact JSON telemetry summary for any job.
- **Progress:** Emit `notifications/progress` with stage name + `%` + ETA for streaming MCP clients.

## 5. Agent Skill, Plugin Bundle, Slash Commands & Native Hooks
- **Agent Skill (`plugin/skills/qhsub/SKILL.md`):** Teaches agents exact workflow: `sub_probe` -> `sub_models` (if missing) -> `sub_generate` -> async `sub_status` polling -> spot-check via `sample_offset` -> never overwrite without user intent.
- **Slash Commands / MCP Prompts (`plugin/commands/`):** 4 concise workflows: `/sub`, `/sub-dual`, `/sub-translate`, `/sub-status`.
- **Native Rust Guard Hooks (`qhsub hook pre|post` via `plugin/hooks/hooks.json`):**
  - Zero Python/Node runtime required; executes inside the `qhsub` binary itself.
  - `pre`: verifies target video path exists, disk headroom, and model availability.
  - `post`: verifies generated subtitle files are non-empty, valid NFC UTF-8, and `audit_passed: true`.
- **Plugin Packaging (`.claude-plugin/plugin.json`):** Drop-in manifest + `mcp_config.json` snippet for Claude Code, OpenCode, and AntiGravity.
- **Phase 11 Extension (Zero Overlap):** `qh mcp` (with `qhsub mcp` compatibility alias) preserves all 6 `sub_*` tools and `sub://` resources untouched while adding `dub_generate`, `dub_status`, and `mux_probe` tools for `QiraHub-Studio` dubbing/muxing workflows.
