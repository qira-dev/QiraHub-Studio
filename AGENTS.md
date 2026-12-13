# AGENTS.md — QiraHub-Studio (`qhs`)

> **READ THIS FIRST.** Every new session or external AI agent working in `/home/km-abdullah/Work_Project/QiraHub-Studio` MUST follow this contract without shortcuts or deviations.

## 1. Mission
Build **`QiraHub-Studio`** (CLI binary `qhs`): a hardware-agnostic, **Zero-FFmpeg** core, ultra-fast, high-precision **Decoupled Subtitle + Emotion-Preserving AI Dubbing & 250-Track Muxer Studio** (`sub`, `dub`, `both`, `mux`, `probe`, `mcp`) capable of transcribing, translating, voice-cloning, mixing, and muxing **1 to 200+ subtitle tracks** and **1 to 50+ dubbed audio tracks** while preserving original streams untouched.

## 2. Non-Negotiable Technical Rules
1. **100% Pure Rust + `core::arch::asm!` Hot Kernels ONLY:**
   - NO C/C++ source files, NO `cc` build scripts, NO `bindgen`, NO `-sys` C-library bindings (no `whisper-rs`, no `ffmpeg-sys`, no `openssl-sys`).
   - All performance-critical math kernels (`Q8_0`/`Q4_K`/`Q4_0` GEMM, FFT/Mel-filterbank, Attention Softmax) MUST use Rust `core::arch::asm!` inline assembly with runtime CPUID dispatch (`AVX-512` -> `AVX2+FMA` -> `ARM64 NEON` -> portable scalar Rust fallback).
2. **Zero-Video-Frame-Decode, Hardware-Scoped & Memory-Bounded:**
   - Never decode video frames or re-encode video streams (`--keep-original` defaults `true`).
   - `sub` mode (Phases 0–7): strictly **Zero-GPU**, decodes audio to `16 kHz` Mono `f32` PCM (`<= 4.5 GiB` RSS on 2.5h video).
   - `dub` / `both` mode (Phases 8–11): **Hardware-Agnostic** (CPU / CUDA / Metal / ROCm / Remote API adapters with zero vendor lock-in), uses single-pass Dual-Tap (`48 kHz` Stereo `f32` + `16 kHz` Mono `f32`), and keeps `qhs-mux` peak RAM `<= 2.0 GiB` across 250+ tracks.
3. **1x Master Pass -> N-Language Fan-Out (Zero Duplicate Work):**
   - Never run ASR or stem separation per target language.
   - `sub` runs 1x VAD + 1x ASR (`--force-lang` optional) -> N-language NLLB-200 batch translation.
   - `dub` / `both` builds 1x immutable `Arc<CanonicalPlate>` (`BS-RoFormer` 3-stem + `Pyannote` + `Whisper` + Rust DSP) -> N-language dub/sub fan-out -> single-pass `qhs-mux`.
4. **Sequential Execution, Zero Agent Overlap & Zero Shortcuts:**
   - Execute strictly one Phase at a time (`Phase 0` -> `Phase 11`) as defined in `plan/05_ROADMAP_PHASES.md`.
   - **Zero Agent Overlap:** `sub` (`qhs-asr`, `qhs-translate`, `qhs-subtitle`) and `dub` (`qhs-dub`, `qhs-mux`) stay strictly decoupled above `qhs-core` / `qhs-media` / `qhs-dsp-vad`, using isolated WAL subdirs (`{sub,dub}/wal.jsonl`).
   - Do NOT skip tests, do NOT leave `TODO` stubs in completed phases, and ALWAYS update `plan/PROGRESS.md` at every phase boundary.
5. **Mandatory Verification Gates (Every Phase):**
   - `cargo fmt --all -- --check`
   - `cargo clippy --workspace --all-targets --locked -- -D warnings`
   - `cargo test --workspace --locked`
   - Phase-specific parity / accuracy / RTF gates in `plan/06_VERIFICATION_AND_BENCHMARKS.md`.
   - Use `CARGO_BUILD_JOBS=4` on the 4-core host.

## 3. Planning Directory Index
- `plan/00_DECISIONS_AND_CONSTRAINTS.md` — All 17 `d1.3-ultra` locked decisions + hardware envelope.
- `plan/01_SYSTEM_BLUEPRINT.md` — 10-crate `QiraHub-Studio` workspace layout, decoupled `sub|dub|both` data contracts, memory budget, model manifest.
- `plan/02_KERNEL_AND_SIMD_SPEC.md` — `core::arch::asm!` GEMM, FFT/Mel, Softmax, CPUID dispatch, numeric parity.
- `plan/03_MEDIA_VAD_AND_ASR_SPEC.md` — Pure-Rust Dual-Tap demux/decode, `>384 kHz` OOM guard, batched `fsync`, DSP, VAD, Whisper DTW & anti-hallucination.
- `plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md` — NLLB-200 INT4, sliding context window, NFC/BiDi wrapping, WAL checkpoint.
- `plan/05_ROADMAP_PHASES.md` — Sequential Phases `0`–`11` with exact deliverables and exit criteria.
- `plan/06_VERIFICATION_AND_BENCHMARKS.md` — Golden WER, chrF++, Timestamp IoU, crash-resume, RTF, Dubbing & 250-Track Muxer gates.
- `plan/07_MCP_AND_AGENT_SPEC.md` & `ROADMAP_PHASE9_AGENT_CONTROL.md` — `v2.0.0` Phase 9 Agent Control Layer: 10 MCP tools (`sub_probe`, `sub_generate`, `sub_translate_srt`, `sub_status`, `sub_cancel`, `sub_models`, `media_probe`, `dub_generate`, `mux_passthrough`, `audio_decode`), 4 skills (`qhs-probe`, `qhs-subtitles`, `qhs-dubbing`, `qhs-remux-hdr`), 8 slash commands (`sub`, `sub-dual`, `sub-translate`, `sub-status`, `probe`, `dub`, `dub-ai`, `remux`), and 4 pure-Rust hooks (`pre-write`, `pre-decode`, `post-quality`, `post-passthrough`) with zero external `ffmpeg` or shell subprocesses.
- `plan/08_DUBBING_AND_MUX_SPEC.md` — Phases 8–11 master spec: `CanonicalPlate`, `BS-RoFormer`, `single`/`specialist_chain`, Critic, Joint-Stereo `WSOLA`, `-16 LUFS`/`-1.0 dBTP`, `96/128 kbps` Opus/AAC, `oxideav-mkv` (`0.1 ms` `i16` Cluster tick guard, `250+` tracks), `qhs probe`.
- `plan/PROGRESS.md` — Live phase & milestone status tracker.
