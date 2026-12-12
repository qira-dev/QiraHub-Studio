# QiraHub-Studio (`qh` / `qhsub`)

**QiraHub-Studio** is a hardware-agnostic, pure-Rust + `core::arch::asm!` **Dual-Engine Media Studio** combining:
- **`sub` Engine (`QiraHub_SUB`):** Zero-FFmpeg, Zero-GPU offline video-to-subtitle pipeline (`Whisper large-v3-turbo` + `DTW` word alignment + `NLLB-200` 200-language batch translation + `.srt`/`.vtt`/`.ass`/`--dual`/`.json`).
- **`dub` & `mux` Engines (`qh-dub`, `qh-mux`):** Emotion-preserving AI dubbing (`BS-RoFormer` 3-stem separation, `Pyannote` diarization, `CanonicalPlate`, `single`/`specialist_chain` voice cloning, joint-stereo `WSOLA`, `-16 LUFS` / `-1.0 dBTP` mastering, `96/128 kbps` Opus VBR / AAC-LC) + single-pass **250+ track** Matroska (`oxideav-mkv`) & fast-start `co64` MP4 muxer with mandatory `qh probe` verification.
- **`both` Mode:** Shares a single-pass Dual-Tap demux/decode (`48 kHz` Stereo + `16 kHz` Mono) with isolated `BLAKE3` `wal.jsonl` checkpoints and merges once at `qh-mux`.

## Current Status
- **Phases 0 – 2 Built:** `qh-core`, `qh-asm-kernels` (`AVX2+FMA` / `NEON` `core::arch::asm!`), `qh-media`, and `qh-dsp-vad` implemented (`263/263` tests passing, zero C/`*-sys` bindings).
- **Phases 0 – 11 Specification Verified:** Full architecture & edge-case matrix audited via `decision-make-mcp` (`d1.3-ultra`, **1,492** unique checks + end-to-end consistency audit).

## Documentation & Specs (`plan/`)
- `AGENTS.md` — Non-negotiable engineering rules & zero-overlap boundaries
- `plan/00_DECISIONS_AND_CONSTRAINTS.md` — Locked core engine decisions & host envelope
- `plan/01_SYSTEM_BLUEPRINT.md` — 10-crate workspace layout, `sub | dub | both` contracts & memory budget
- `plan/02_KERNEL_AND_SIMD_SPEC.md` — `core::arch::asm!` GEMM, FFT/Mel & CPUID dispatch
- `plan/03_MEDIA_VAD_AND_ASR_SPEC.md` — Dual-Tap demux/decode, `>384 kHz` OOM guard, VAD & Whisper ASR
- `plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md` — NLLB-200 sliding context, RTL-only BiDi & spaceless wrapping
- `plan/05_ROADMAP_PHASES.md` — Sequential **Phases 0 – 11** execution roadmap
- `plan/06_VERIFICATION_AND_BENCHMARKS.md` — Quantitative precision, sync, loudness & muxer gates
- `plan/07_MCP_AND_AGENT_SPEC.md` — MCP server (`stdio` / localhost HTTP), agent skill & hooks
- `plan/08_DUBBING_AND_MUX_SPEC.md` — Phases 8–11 master specification (`CanonicalPlate`, `WSOLA`, `oxideav-mkv`, `qh probe`)
- `plan/PROGRESS.md` — Live phase & benchmark tracker
