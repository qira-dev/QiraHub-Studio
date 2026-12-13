# QiraHub-Studio v2.0.0 — Phase 9 Agent Control Layer Roadmap & Blueprint

**Decision Authority:**
- [`AUDIT/DECISION_PHASE9_AGENT_CONTROL.json`](./AUDIT/DECISION_PHASE9_AGENT_CONTROL.json) (`240` decisions: `160` YES, `0` NO, `48` choice, `32` score)
- [`AUDIT/DECISION_PHASE9B_GAP_CLOSURE.json`](./AUDIT/DECISION_PHASE9B_GAP_CLOSURE.json) (`160` decisions: `120` YES, `0` NO, `24` choice, `16` score)
- **Total Phase 9 Authority:** `400` zero-duplicate `d1.3-ultra` decisions (Project Grand Total: `2,950` decisions).
- **Engine Base:** `v2.0.0` (`63e31ad`, Zero FFmpeg, `#![forbid(unsafe_code)]` in `qhs-core` & `qhs-cli`).

---

## 0. Agent Resume Protocol (Mandatory on Every Context Window / Session)

1. **Read First:** Read `ROADMAP_PHASE9_AGENT_CONTROL.md`, `AUDIT/DECISION_PHASE9_AGENT_CONTROL.json`, and `AUDIT/DECISION_PHASE9B_GAP_CLOSURE.json` before editing any file.
2. **One Batch at a Time:** Execute **Batch 9.1 -> 9.2 -> 9.3 -> 9.4** strictly sequentially. Never skip ahead or bundle multiple batches into one commit.
3. **Inspect Before Edit:** Read target files (`crates/qhs-core/src/job.rs`, `crates/qhs-cli/Cargo.toml`, `crates/qhs-cli/src/{cli.rs, mcp.rs, hooks.rs, runner.rs, error.rs}`, `plugin/`) before modifying them.
4. **Safety Boundary:** `crates/qhs-core` and `crates/qhs-cli` MUST keep `#![forbid(unsafe_code)]`. Zero external shell/subprocess calls (`ffmpeg`, `ffprobe`, `df`, `powershell`, `bash`).
5. **Verify & Commit:** Run every gate listed at the end of the active batch (`0` errors, `0` warnings), mark completed items `- [x]`, and make one clean atomic git commit per batch.

---

## 1. Locked Architecture Summary (`10` MCP Tools · `4` Skills · `8` Commands · `4` Hooks)

| Layer | Exact Components | Key Anti-Hallucination & Safety Locks |
| :--- | :--- | :--- |
| **MCP Tools (`10`)** | `sub_probe`, `sub_generate`, `sub_translate_srt`, `sub_status`, `sub_cancel`, `sub_models`, `media_probe`, `dub_generate`, `mux_passthrough`, `audio_decode` | `additionalProperties: false`, explicit `required` arrays, `-32602` vs `ERR_*`, `overwrite: false` default, `1 MiB` HTTP/stdio cap, `256`-job bounded ring |
| **Skills (`4`)** | `qhs-probe`, `qhs-subtitles`, `qhs-dubbing`, `qhs-remux-hdr` *(delete legacy `plugin/skills/qhs/SKILL.md`)* | `40–100` crisp lines each, `Use when` / `Do NOT trigger when`, 1-to-1 Allowed Tools table, `Prohibited Actions` (zero ffmpeg, zero full-file dumps) |
| **Commands (`8`)** | `/sub`, `/sub-dual`, `/sub-translate`, `/sub-status`, `/probe`, `/dub`, `/dub-ai`, `/remux` | YAML frontmatter (`description`, `argument-hint`), 1-to-1 `mcp.rs` `prompts/list` parity, deterministic CLI exit codes (`0/2/3/4/5`) |
| **Hooks (`4`)** | `pre-write`, `pre-decode`, `post-quality`, `post-passthrough` | `1 MiB` bounded stdin, `< 25 ms` pure-Rust (`fs4` disk check), symlink-canonicalized `input != output`, parent-dir disk space check, `PreToolUse` (`deny`) / `PostToolUse` (`block`) |

---

## 2. Sequential Batch Execution Checklist (`9.1` -> `9.2` -> `9.3` -> `9.4`)

### Batch 9.1 — Concurrency, `JobKey` Isolation, Path Canonicalization & `JobRegistry`
**Status:** `- [x]` Complete

- [x] **Typed `JobKind` & `JobKey` Isolation (`crates/qhs-core/src/job.rs`):**
  - Add `JobKind { Sub, Dub, Remux, AudioDecode }` and include `job_kind` + canonicalized dub/remux parameters (`target_lufs`, `dub_codec`, `wsola_bounds`, `script_head_tail_sha256`, `keep_audio_tracks`, `target_container`) inside the `blake3` `JobKey` hash so different operations or changed parameters on the same media never collide on WAL files.
  - Keep `JobSpec` backward-compatible with existing tests.
- [x] **Deterministic Error Codes & Path Canonicalizer (`crates/qhs-cli/src/error.rs`, `crates/qhs-cli/src/runner.rs`):**
  - Extend existing `CliError` enum (preserving `InvalidArgs`, `MissingInput`, `OutputExists`, `Core`, `Media`, `Vad`, `Asr`, `Translate`, `Subtitle`, etc.) with `NotRegularFile`, `OutputBusy`, `QueueFull`, `JobNotFound`, `IncompatibleContainer`, `NoAudioNeedsScript`, `AmbiguousTimingSource`, `DriftLimit`, `InputTooLarge`, `Internal`.
  - Implement `CliError::error_code(&self) -> &'static str` (`ERR_FILE_NOT_FOUND`, `ERR_NOT_REGULAR_FILE`, `ERR_OUTPUT_EXISTS`, `ERR_OUTPUT_BUSY`, `ERR_QUEUE_FULL`, `ERR_JOB_NOT_FOUND`, `ERR_UNSUPPORTED_CODEC`, `ERR_INCOMPATIBLE_CONTAINER`, `ERR_NO_AUDIO_NEEDS_SCRIPT`, `ERR_AMBIGUOUS_TIMING_SOURCE`, `ERR_DRIFT_LIMIT`, `ERR_INPUT_TOO_LARGE`, `ERR_INTERNAL`) and `CliError::exit_code(&self) -> i32` (`0=ok`, `2=usage/validation`, `3=missing_model`, `4=io/format_error`, `5=audit/gate_failed`).
  - Implement `canonicalize_io_paths(input, output)` that canonicalizes `input` (verifying `metadata().is_file()` — rejecting dirs/FIFOs/devices) and canonicalizes `(output_parent.canonicalize()?.join(output_file_name))` plus symlink target existence checks so symlinks or `./foo` vs `foo` cannot bypass `input == output` or `overwrite == false`.
- [x] **Thread-Safe `JobRegistry` & Job-Scoped `.part` (`crates/qhs-cli/src/runner.rs`):**
  - Implement shared `Arc<JobRegistry>` (used identically by stdio & HTTP MCP + CLI) with:
    - Per-output canonicalized path lock returning `ERR_OUTPUT_BUSY` if two concurrent jobs target the same output path.
    - Bounded active concurrency (`max_concurrent_jobs = num_physical_cores`, returning `ERR_QUEUE_FULL` when full) and bounded `256`-entry ring for completed/failed/cancelled summaries.
    - Job-scoped temp artifacts (`<output>.<job_id>.part`), `AtomicBool` cancellation token checked at packet/frame boundaries, `std::panic::catch_unwind` -> `status="failed"` + `ERR_INTERNAL`, immediate handle drop on terminal state (Windows lock safety), and `.part` cleanup on `sub_cancel` or graceful shutdown (`SIGINT`/`SIGTERM`).
    - Exact stage enum (`queued`, `probing`, `decoding`, `vad`, `asr`, `translating`, `tts`, `mastering`, `muxing`, `verifying`, `completed`, `failed`, `cancelled`) + ISO-8601 UTC `started_at`/`updated_at`/`finished_at`.
- [x] **Unit Tests (`crates/qhs-core/src/job.rs`, `crates/qhs-cli/tests/stress_resume_test.rs`):**
  - Verify `JobKey` differs across `Sub`/`Dub`/`Remux` and script edits; verify `ERR_OUTPUT_BUSY` on concurrent same-output jobs, symlink `input == output` rejection, and `catch_unwind` recovery.

**Batch 9.1 Gate:**
```bash
CARGO_BUILD_JOBS=4 cargo check --workspace
CARGO_BUILD_JOBS=4 cargo test -p qhs-core -p qhs-cli
CARGO_BUILD_JOBS=4 cargo clippy -p qhs-core -p qhs-cli --all-targets -- -D warnings
```

---

### Batch 9.2 — `mcp.rs` (10 Typed Tools + 8 Prompts) & `cli.rs` Subcommands
**Status:** `- [x]` Complete

- [x] **10 Typed MCP Tools (`crates/qhs-cli/src/mcp.rs`):**
  - Keep existing 6 tools (`sub_probe`, `sub_generate`, `sub_translate_srt`, `sub_status`, `sub_cancel`, `sub_models`) and add `media_probe`, `dub_generate`, `mux_passthrough`, `audio_decode`.
  - Enforce `additionalProperties: false` and explicit `required` arrays on all 10 schemas.
  - Distinguish JSON-RPC `-32602` (invalid schema/params) / `-32700` (malformed JSON) from runtime domain errors (`isError: true` + `ERR_*`).
  - Enforce `1 MiB` HTTP request body cap (`HTTP 413 Payload Too Large`), bearer-token + `Origin` guard, and `serverInfo.version = env!("CARGO_PKG_VERSION")` (`2.0.0`).
  - **Tool Contracts:**
    - `media_probe` (and `sub_probe` delegating to shared probe core): $O(1)$ bounded head+tail probe; returns video codec, `HdrFormat`, `DolbyVisionMeta`, `MaxCLL`/`MaxFALL`, `fps_num`/`fps_den`, `is_vfr`, `duration_ms`, `duration_rational`, `audio_tracks` (with `dialnorm_db`, `dynrng_db`, `speaker_mask`, layout string e.g. `"7.1.4 Atmos JOC"`), `has_audio`, `is_silent_track`.
    - `dub_generate`: async `job_id`; `lufs in [-14, -16]` (`-16` default), `codec in ["opus", "aac"]` (`opus` 96–128 kbps VBR default), `wsola` clamped `[0.85, 1.25]`, `keep_original_audio: bool`, `ducking_db` `[-30.0, -3.0]`, `source_track_index`; for `0`-audio AI videos require **exactly one** of `script_path` OR `subtitle_path` (`ERR_NO_AUDIO_NEEDS_SCRIPT` if neither, `ERR_AMBIGUOUS_TIMING_SOURCE` if both, `16 MiB` text cap -> `ERR_INPUT_TOO_LARGE`), prepend silence to `video_pts_0`, pad trailing silence to exact `RationalTime` video duration, **0** temp WAVs.
    - `mux_passthrough`: async `job_id`; zero video decode; Annex B <-> AVCC start-code rewrite only; preserve Dolby Vision `dvcC`/`dvvC`/RPU NAL 62/EL NAL 63/Profile 7 `BL+EL`, HDR10+ `T.35` SEI, HLG, chapters & language tags; auto `co64` for `> 4 GiB` MP4; MKV `TimecodeScale = 100_000 ns`; enforce `MOV+VP9` -> MKV (`ERR_INCOMPATIBLE_CONTAINER`); verify `input_video_sha256 == output_video_sha256` (or normalized NAL payload SHA256 with `startcode_normalized: true` across Annex B <-> AVCC).
    - `audio_decode`: native sample rate default (`44.1/48/96/192 kHz`), `joc_mode in ["core_bed_only", "full_atmos_joc"]`, `channels_out in ["native", "stereo", "5.1"]`, reports `fallback_to_core_bed`, `total_samples`, `peak_dbfs`, `clipping_samples == 0`.
    - `sub_status` (alias `job_status`): supports all `job_kind`s; bounded `sample_offset >= 0`, `1 <= sample_limit <= 100`; returns `stage`, `audit_passed`, `lufs_integrated`, `true_peak_dbtp`, `timeline_drift_ms`, `video_sha256_match`, `dv_preserved`, `hdr10_plus_preserved`, `co64_used`, `mkv_timecode_scale_ns`, `temp_wav_files_created`.
  - **MCP `prompts/list`:** Expose all **8** commands (`sub`, `sub-dual`, `sub-translate`, `sub-status`, `probe`, `dub`, `dub-ai`, `remux`) matching `plugin/commands/*.md` 1-to-1.
- [x] **CLI Subcommands (`crates/qhs-cli/src/cli.rs`):**
  - Add `probe`, `dub`, `dub-ai`, `remux` alongside `sub`, `sub-dual`, `sub-translate`, `status` (plus `sub-status` alias), `hook`, `mcp` sharing the exact same validation/runner functions as `mcp.rs`.
  - Add `--json` output mode on `probe`, `status`, `remux`, and `--print-caps` (`zero-FFmpeg=true`, active `SimdPath`).
  - Reject incompatible flags at parse time (e.g., `--codec aac` with `.webm` -> exit code `2`).
- [x] **Tests (`crates/qhs-cli/tests/mcp_test.rs`):**
  - Schema completeness test (`additionalProperties: false`, `required` arrays) for all 10 tools, `prompts/list` 8-command check, `-32602` vs `ERR_*` check, and `1 MiB` HTTP 413 test.

**Batch 9.2 Gate:**
```bash
CARGO_BUILD_JOBS=4 cargo check --workspace
CARGO_BUILD_JOBS=4 cargo test -p qhs-cli
CARGO_BUILD_JOBS=4 cargo clippy -p qhs-cli --all-targets -- -D warnings
```

---

### Batch 9.3 — 4 Lifecycle Hooks (`crates/qhs-cli/src/hooks.rs` & `plugin/hooks/hooks.json`)
**Status:** `- [x]` Complete

- [x] **Cross-OS Safe Disk-Space Dependency (`crates/qhs-cli/Cargo.toml`):**
  - Add `fs4 = "0.13"` (pure-Rust safe `available_space` across Linux/macOS/Windows, preserving `#![forbid(unsafe_code)]` in `qhs-cli` with zero `df`/`powershell` subprocesses).
- [x] **Pure-Rust 4-Hook Engine (`crates/qhs-cli/src/hooks.rs`):**
  - Extend `HookMode` to `{ PreWrite, PreDecode, PostQuality, PostPassthrough }` (and keep `Pre`/`Post` aliases mapping `Pre -> PreWrite`, `Post -> PostQuality` for backward compatibility).
  - Enforce `1 MiB` bounded stdin read (`io::stdin().take(1_048_576 + 1)`), ignoring unknown host JSON fields cleanly, zero unsafe (`#![forbid(unsafe_code)]`), zero external shell/subprocesses, and `< 25 ms` execution.
  - **1. `PreWrite` (`PreToolUse` on `sub_generate`, `dub_generate`, `mux_passthrough`):**
    - Verify input file exists & is a regular file; reject `input == output` via `canonicalize_io_paths`; deny if output (or symlink target) exists and `overwrite != true`; check nearest existing parent directory is writable and has sufficient free disk space via `fs4::available_space` (`>= input_size * 1.1` for remux, `>= 128 MiB` for dub/sub); enforce `dub_generate` `0`-audio script/sub check and WSOLA `[0.85, 1.25]` bounds; enforce `MOV+VP9` != `.mov`.
    - Emit `hookSpecificOutput: { hookEventName: "PreToolUse", permissionDecision: "allow" | "deny", permissionDecisionReason }`.
  - **2. `PreDecode` (`PreToolUse` on `audio_decode`, `sub_translate_srt`):**
    - Verify input file exists & is regular; validate `source_track_index >= 0`, valid `joc_mode`/`channels_out`, and `.srt`/`.vtt`/`.ass` extension on `sub_translate_srt`.
  - **3. `PostQuality` (`PostToolUse` on `sub_status`, `dub_generate`):**
    - Allow `status == "queued" | "running"` cleanly.
    - Block (`decision: "block"`) if `status == "failed"`, `audit_passed == false`, `temp_wav_files_created > 0`, `timeline_drift_ms >= 0.1`, or (on dubbing) `|lufs_integrated - target_lufs| > 0.5` or `true_peak_dbtp > -1.0`.
  - **4. `PostPassthrough` (`PostToolUse` on `mux_passthrough`):**
    - Block (`decision: "block"`) if `video_sha256_match == false`, `dv_preserved == false` (when DV input), `hdr10_plus_preserved == false` (when HDR10+ input), `output_bytes > 4_294_967_295 && !co64_used`, or MKV `mkv_timecode_scale_ns != 100_000`.
- [x] **Hook Manifest (`plugin/hooks/hooks.json`):**
  - Register all 4 matchers pointing to `qhs hook pre-write`, `qhs hook pre-decode`, `qhs hook post-quality`, and `qhs hook post-passthrough` for exact `mcp__qhs__*` tool names.
- [x] **Hook Unit Tests (`crates/qhs-cli/src/hooks.rs`):**
  - Test allow, deny, block, malformed JSON, `> 1 MiB` stdin cap, symlink `input == output` bypass, and `status == "running"` polling across all 4 hooks.

**Batch 9.3 Gate:**
```bash
CARGO_BUILD_JOBS=4 cargo check --workspace
CARGO_BUILD_JOBS=4 cargo test -p qhs-cli
CARGO_BUILD_JOBS=4 cargo clippy -p qhs-cli --all-targets -- -D warnings
```

---

### Batch 9.4 — 4 Skills, 8 Commands, Manifests, `AGENTS.md` & `plugin_parity_test.rs`
**Status:** `- [x]` Complete

- [x] **4 Domain-Isolated Skills (`plugin/skills/`):**
  - **Delete** legacy `plugin/skills/qhs/SKILL.md` so old subtitle-only rules cannot shadow `v2.0.0`.
  - Create 4 focused skills (`40–100` crisp lines each, valid YAML frontmatter `name` + `description`, explicit `Use when` / `Do NOT trigger when`, 1-to-1 `Allowed Tools` table, `Prohibited Actions` forbidding external `ffmpeg`/full-file dumps/silent overwrites, and `Failure & Recovery` mapping `ERR_*` codes):
    1. `plugin/skills/qhs-probe/SKILL.md`
    2. `plugin/skills/qhs-subtitles/SKILL.md`
    3. `plugin/skills/qhs-dubbing/SKILL.md`
    4. `plugin/skills/qhs-remux-hdr/SKILL.md`
- [x] **8 Single-Purpose Commands (`plugin/commands/`):**
  - Update existing 4 (`sub.md`, `sub-dual.md`, `sub-translate.md`, `sub-status.md`) and create 4 new (`probe.md`, `dub.md`, `dub-ai.md`, `remux.md`) with YAML frontmatter (`description`, `argument-hint`), exact primary skill + MCP tool + CLI mapping, and fail-closed rules.
- [x] **Manifest & Docs (`plugin/.claude-plugin/plugin.json`, `plugin/mcp_config.json`, `AGENTS.md`):**
  - Update `plugin/.claude-plugin/plugin.json` (`version: "2.0.0"` synced with `Cargo.toml`, keeping `"mcpServers": "./mcp_config.json"`, `"skills": "./skills"`, `"commands": "./commands"`, `"hooks": "./hooks/hooks.json"`).
  - Update `AGENTS.md` in repo root to accurately document `v2.0.0`, 10 MCP tools, 4 skills, 8 commands, and 4 hooks with zero `--ffmpeg-fallback` references.
- [x] **Automated Plugin Parity Test (`crates/qhs-cli/tests/plugin_parity_test.rs`):**
  - Parse `plugin.json`, `mcp_config.json`, `hooks.json`, all 8 `plugin/commands/*.md`, and all 4 `plugin/skills/*/SKILL.md`.
  - Assert:
    - Legacy `plugin/skills/qhs/SKILL.md` does not exist.
    - Every `mcp__qhs__*` tool in `hooks.json` and every tool named in `SKILL.md` / `commands/*.md` exists verbatim in `mcp.rs` `tools/list`.
    - `mcp.rs` `prompts/list` matches the exact 8 `plugin/commands/*.md` basenames 1-to-1.
    - Zero `--ffmpeg-fallback` or external `ffmpeg` workarounds in `plugin/`, `AGENTS.md`, or `mcp.rs`.

**Batch 9.4 Final Gate:**
```bash
CARGO_BUILD_JOBS=4 cargo test --workspace
CARGO_BUILD_JOBS=4 cargo clippy --workspace --all-targets -- -D warnings
CARGO_BUILD_JOBS=4 cargo build --release --workspace
```
