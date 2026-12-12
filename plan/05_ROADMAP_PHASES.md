# 05 — Phase-by-Phase Execution Roadmap (Phases 0 – 11)

Execute **strictly one Phase at a time**, in order. Do not begin Phase `N+1` until all exit criteria and verification commands for Phase `N` pass 100% and `plan/PROGRESS.md` is updated.

---

## Phase 0 — Workspace Skeleton, Core Contracts & WAL Foundation
- **Crates:** Root `Cargo.toml` (initial 8 subtitle crates registered; expanded to 10 crates with `qhs-dub` and `qhs-mux` in Phases 8–11) + `qhs-core` (full) + `qhs-cli` & remaining 6 crate manifests.
- **Deliverables:**
  - 8-crate workspace compiling cleanly (`cargo check --workspace`).
  - `qhs-core`: Error types (`thiserror`), `EngineProfile` (`Fast` | `Precision`), `Iso639_1` & `NllbLangCode` (200-language mapping table), BLAKE3 job key hasher, atomic `wal.jsonl` writer/reader.
  - Physical-core thread pool helper (`num_cpus::get_physical()`).
- **Exit Criteria:** `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test -p qhs-core` (WAL crash-recovery unit tests pass).

## Phase 1 — `core::arch::asm!` & Quantized Tensor Kernels (`qhs-asm-kernels`)
- **Deliverables:**
  - Runtime CPUID dispatcher (`OnceLock<KernelDispatch>`): `AVX-512` -> `AVX2+FMA` -> `ARM64 NEON` -> scalar fallback.
  - `BlockQ8_0`, `BlockQ4_0`, `BlockQ4_K` types + GGUF tensor dequantizers.
  - `core::arch::asm!` hot kernels for `x86_64` (`AVX2+FMA`) and `aarch64` (`NEON`):
    - `vec_dot_q8_0_q8_0`, `vec_dot_q4_0_q8_0`, `vec_dot_q4_k_q8_0`
    - Cache-tiled `gemm_q8_0_q8_0` & `gemm_q4_k_q8_0`
    - `softmax_inplace`, `rmsnorm_f32`, `layernorm_f32`, `gelu_f32`, `relu_f32`
    - `mel_fft_512` + `mel_filterbank_dot`
- **Exit Criteria:** Property/parity tests pass across misaligned lengths (`1..1024`) within `1e-5` / `1e-4` vs `f64` reference; micro-benchmark logs GFLOP/s on `i5-6500`.

## Phase 2 — Zero-FFmpeg Media Extraction & DSP/VAD (`qhs-media`, `qhs-dsp-vad`)
- **Deliverables:**
  - Pure-Rust demuxer & audio decoder (`MP4/MOV`, `MKV/WebM`, `WAV/FLAC/MP3/AAC/Opus`) skipping video packets.
  - Polyphase resampler -> `16 kHz` Mono `f32` PCM streamed to cache `mmap` file (`audio.f32`).
  - Clear proprietary codec error + opt-in `--ffmpeg-fallback`.
  - `80 Hz` Butterworth HPF, RMS AGC, and energy+spectral VAD splitter (`<= 28s` valley cuts, `200ms`/`300ms` padding) writing `vad_plan` to WAL.
- **Exit Criteria:** Decodes multi-format test fixtures without FFmpeg; peak heap `< 64 MiB` on synthetic 2.5h PCM stream; VAD split accuracy test passes.

## Phase 3 — Whisper `large-v3-turbo` ASR + DTW + Anti-Hallucination (`qhs-asr`)
- **Deliverables:**
  - Pure-Rust GGUF v3 `mmap` parser & tensor loader (`memmap2`).
  - Whisper BPE tokenizer + Mel spectrogram generator (`128` bins for `v3-turbo`, `80` for `small`).
  - Encoder + KV-cached autoregressive Decoder using `qhs-asm-kernels`.
  - Per-chunk `3s` language-ID auto-detect (`--lang auto`) + `--force-lang` fast path.
  - Cross-attention DTW word-level timestamp aligner.
  - Anti-hallucination guards (`no_speech_prob`, `compression_ratio > 2.4` temperature fallback, N-gram loop killer).
  - Physical-core worker pool writing `asr_done` to `wal.jsonl`.
- **Exit Criteria:** Real speech audio fixtures transcribe accurately with word-level timestamps; silent/music fixtures produce `0` hallucinated lines.

## Phase 4 — NLLB-200 100+ Language Translation Engine (`qhs-translate`)
- **Deliverables:**
  - Sequential stage handoff (drop ASR arenas before mapping NLLB-200).
  - Pure-Rust SentencePiece BPE tokenizer (`256k` vocab) + NLLB-200 encoder-decoder in `Q4_K_M`.
  - 3–5 line overlapping sliding context window with `[L0..Lk]` index marker verification and 1-by-1 fallback recovery on mismatch.
  - Same-language passthrough optimization + batch multi-target translation (`--langs bn,en,ar,...` or `all`) writing `tr_done` to `wal.jsonl`.
- **Exit Criteria:** Preserves exact cue count and timing 100% across Latin, Bengali, Arabic, and CJK test batches; zero marker-drop desync.

## Phase 5 — Subtitle Ergonomics, Unicode/BiDi & Format Renderers (`qhs-subtitle`)
- **Deliverables:**
  - Word-timestamp cue splitter: `<= 42` display columns, `<= 2` lines, `17–20 CPS`, `800ms–6500ms` duration, `40ms` min gap.
  - UTF-8 NFC normalization + grapheme-cluster wrapping (zero broken Bengali conjuncts, CJK `2x` width) + BiDi RTL safety (`RLM` + `.ass` styles).
  - Renderers for `.srt`, `.vtt`, `.ass`, `--dual` (stacked bilingual), and `.json` telemetry.
- **Exit Criteria:** Golden snapshot tests pass for `.srt`, `.vtt`, `.ass`, `--dual`, and `.json` across `en`, `bn`, `ar`, and `zh`.

## Phase 6 — Model Manager, First-Class MCP + Skill/Plugin/Hooks & 2.5h Stress Test (`qhs-cli`)
- **Deliverables:**
  - Model auto-fetcher with SHA256 verification, HTTP `Range` resume, and `--model-dir` offline override.
  - Full CLI (`qhs <video> --langs ... --formats srt,vtt,ass --dual --profile fast|precision --print-caps --no-resume --overwrite`) + progress ETA.
  - Complete MCP Server (`qhs mcp` stdio + optional `--http 127.0.0.1:<port>` with Bearer+Origin guard) implementing `plan/07_MCP_AND_AGENT_SPEC.md`:
    - 6 strict-schema tools (`sub_probe`, `sub_generate`, `sub_translate_srt`, `sub_status`, `sub_cancel`, `sub_models`), disk-backed FIFO queue (`max_concurrent_jobs = 1`), `<= 50ms` control-plane latency, post-gen precision audit, MCP Resources (`sub://languages`, `sub://capabilities`, `sub://jobs/{id}/summary`), and `notifications/progress`.
    - Native Rust hooks (`qhs hook pre|post`), `plugin/skills/qhs/SKILL.md`, 4 slash commands (`/sub`, `/sub-dual`, `/sub-translate`, `/sub-status`), and `.claude-plugin/plugin.json`.
  - End-to-end **2.5-hour video** stress & kill-9 crash-resume test on `i5-6500` verifying RSS `<= 4.5 GiB` and exact resume parity.
- **Exit Criteria:** `qhs` completes 2.5h stress test and crash-resume cleanly with bit-identical output vs uninterrupted run; MCP control-plane latency `<= 50ms` under 100% worker load.

## Phase 7 — Golden Accuracy & Speed Gate + Release Sign-Off
- **Deliverables:**
  - Run full `plan/06_VERIFICATION_AND_BENCHMARKS.md` suite (WER, `chrF++`, Timestamp IoU, CPU RTF).
  - Zero `clippy` warnings, 100% tests passing, release binary stripped & benchmarked, `README.md` + `plan/PROGRESS.md` finalized.
- **Exit Criteria:** All quantitative gates in `06_VERIFICATION_AND_BENCHMARKS.md` (Sections 1–4) are **GREEN**.

---

## Phase 8 — 3-Stem Separation, Diarization & `CanonicalPlate` (`qhs-dsp-vad`, `qhs-dub`)
- **Deliverables:**
  - Dual-Tap `48 kHz` Stereo `f32` integration in `qhs-media` + two-stage `>384 kHz` resampler OOM guard + batched `fsync`.
  - Hardware-agnostic `SeparationProvider` (`BS-RoFormer` / `Bandit v2` 3-stem: `Dialogue`, `Music`, `SFX/Nature` locked `NON_SPEECH_PASS_THROUGH`).
  - `Pyannote` diarization + `OverlapGroup` lane builder (`<= 3` simultaneous active lanes).
  - Pure-Rust DSP analyzer (`qhs-dsp-vad`): `20 Hz` DC-blocker HPF, `100 ms` dynamic `LUFS` contour, `F0`/pYIN pitch contour, crest factor, speech rate, `RT60` room reverb estimate, and paralinguistic tag extraction (`[crying]`, `[laughter]`, `[gasp]`).
  - Immutable `Arc<CanonicalPlate>` persisted once under isolated `dub/wal.jsonl` (`BLAKE3` `JobKey`).
- **Exit Criteria:** 3-stem bleed within `-25..-35 dB` neural bound; `0` panics on malformed/silent/monoaural streams; `CanonicalPlate` reused cleanly when adding new dub languages.

## Phase 9 — Config-Driven AI Dubbing, Quality Critic & Joint-Stereo WSOLA (`qhs-dub`, `qhs-asm-kernels`)
- **Deliverables:**
  - Explicit `--dub-mode single|specialist` (`SingleModelAdapter` vs `Translator` max-2 condense loop -> `VoiceActor` with deterministic `BLAKE3` seed -> `QualityCritic` LID/leak/clipping check, `max 3` per-line retry; skip LID rejection on `<=2`-word / `<=600 ms` interjections).
  - Adapter-driven number/currency/date text normalization; `3.0s..15.0s` clean reference clip extractor (fallback to neutral stock embedding if `< 3.0s`).
  - Joint-stereo phase-locked `WSOLA` in `qhs-asm-kernels` / `qhs-dsp-vad`: Hanning `20..40 ms` window, `±10..15 ms` lag search on mono sum applied identically to L/R, hard-clamped `[0.85x, 1.18x]`, `< 120 ms` bypass, zero inner-loop heap allocations.
- **Exit Criteria:** WSOLA `proptest` passes `[0.85x, 1.18x]` + L/R correlation `> 0.99` + `440 Hz` THD + Dirac impulse checks; Critic loop terminates deterministically within `3` retries.

## Phase 10 — Studio Mixing, Sidechain Ducking & Opus/AAC Encoding (`qhs-dub`)
- **Deliverables:**
  - Streaming 1s chunk mixer sharing read-only `Arc` `Music` + `SFX/Nature` stems across up to `50` dub tracks.
  - Sidechain ducking driven strictly by **dubbed dialogue + preserved non-verbal bursts** (never raw breath noise): `-12..-18 dB` Music duck (`10–20 ms` attack, `200–300 ms` release), `0..-3 dB` SFX pass-through, `-3 dB` simultaneous `OverlapGroup` sum attenuation, `<= 25%` wet `RT60` convolution.
  - EBU R128 `-16 LUFS` integrated loudness + `4x` oversampled `-1.0 dBTP` lookahead true-peak limiter + `NaN`/`Inf` zero-mute guard.
  - Encoding: **`96 kbps` Stereo Opus VBR** default (`128 kbps` `--quality studio`) with `OpusHead` (`pre-skip=312`), `CodecDelay=6,500,000 ns`, `SeekPreRoll=80,000,000 ns`, `DiscardPadding` in `BlockGroup`; **`96–128 kbps` AAC-LC** for `.mp4`; `--sidecar-audio` (`<stem>.<bcp47>.opus`).
- **Exit Criteria:** `0` samples `> -1.0 dBTP` on `+12 dBFS` impulse test; exact integer-sample timestamp monotonicity; `50`-track parallel batch encodes within RAM budget.

## Phase 11 — 250-Track Single-Pass Muxer, `0-FD` Subtitles & `qhs probe` (`qhs-mux`, `qhs-subtitle`, `qhs-cli`)
- **Deliverables:**
  - `qhs-subtitle` upgrades: `0-FD` RAM `Vec<SubtitleCue>`, RTL-only BiDi `RLI`/`PDI` (`Arabic/Urdu/Persian/Hebrew` + `LRI`/`PDI` for embedded LTR tokens), spaceless-only `UAX #29` wrap (`CJK/Japanese/Thai/Lao/Khmer/Burmese`), `PlayResX/Y` DAR match, `\an2`/`\an8` collision shift, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate` distinction, original font `Attachments` pass-through.
  - `qhs-mux` (`oxideav-mkv` + fast-start `co64` MP4): single-pass zero-video-reencode muxer for `1` video + `50` dubs + `200` subs + untouched originals; `TimecodeScale = 100,000 ns` (`0.1 ms`); `Cluster` split at **`delta_ticks > 30_000` ticks (`3,000 ms`)** (`i16` guard); 2-byte VINT `TrackNumber` (`127..251+`); `BlockGroup + BlockDuration` for subs; sparse-cluster interleaving; `Cues` + back-patched `SeekHead`; `Track-0` post-`elst` PTS anchor; `FlagDefault=1` on at most 1 audio track; `MOV+VP9` -> `.mkv` warn/redirect; atomic `.tmp` rename.
  - Mandatory automatic `qhs probe` post-mux verification (`<= 500 ms` on 2.5h 250-track MKV) + standalone `qhs probe --json` + unified `qhs sub|dub|both|mux|probe` CLI.
- **Exit Criteria:** Synthesizes & probes a 251-track MKV (`<= 2.0 GiB` RAM, `<= 40 ms` container sync drift, `0` `i16` overflows, `0` fuzzed-packet panics); all Section 5 gates in `06_VERIFICATION_AND_BENCHMARKS.md` are **GREEN**.
