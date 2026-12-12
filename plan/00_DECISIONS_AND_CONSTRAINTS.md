# 00 — Locked Architecture Decisions & Host Constraints

All 17 core engine decisions below (plus 22 MCP/Agent decisions in `plan/07_MCP_AND_AGENT_SPEC.md` = **39 / 39 total**) were formally evaluated and locked via `decision-make-mcp` (`d1.3-ultra`) across 5 verification rounds before any code was written. **Do not reopen or reverse these decisions mid-build.**

## 1. Host & Target Hardware Envelope (Measured)
- **CPU:** Intel Core i5-6500 @ 3.20GHz (Skylake) — **4 physical cores / 4 threads** (no HT), `AVX2`, `FMA`, `F16C`, `BMI1/2` (no AVX-512).
- **Cache Hierarchy:** L1d `32 KiB/core`, L2 `256 KiB/core`, L3 `6 MiB` shared.
- **RAM:** `15 GiB` total (~`9.1 GiB` typically available).
- **Design Target:** Universal x86_64 + aarch64 binary via runtime CPUID dispatch; tuned first-class for 4-core AVX2+FMA hosts.

## 2. Locked Decisions (`17 / 17` Verified by `d1.3-ultra`)

### Round 1 — Core Architecture (5/5)
1. **4-Stage Pipeline (`96.11%` `noul`):** Zero-FFmpeg Rust audio extraction -> VAD parallel split -> 1x per-chunk auto-detect ASR -> INT4 NLLB-200 batch translation.
2. **Systems Stack (`99.70%`):** Pure Rust pipeline + `core::arch::asm!` inline assembly strictly for hot math kernels (`Q8_0`/`Q4_K` GEMM, FFT/Mel, Attention Softmax). Zero external `.asm` files, zero C/C++.
3. **Master Transcript Strategy (`99.73%`):** `per_chunk_auto_preserve_original` — detect spoken language per VAD speech chunk and transcribe each segment in its original spoken language (preserving mixed-language videos), then translate into each requested target language file. Optional `--force-lang <iso>` flag skips per-chunk language ID for known single-language videos.
4. **Quantization & Precision Balance (`99.71%`):** `hybrid_int8_asr_int4_nllb` — `Q8_0` / `Q4_K` Whisper `large-v3-turbo` for high-precision ASR + `Q4_K` / `Q4_0` NLLB-200 distilled `600M` for fast 200-language translation.
5. **Overall Viability Score (`3.49 / 5.00`, `90.1%` rating `4` or `5`).**

### Round 2 — Deep Engine Internals (5/5)
6. **Timestamp & Line Precision (`99.73%`):** `vad_plus_dtw_word_alignment` — VAD speech boundaries + Whisper cross-attention DTW word-level timestamps + CPS-aware sentence segmentation.
7. **Memory & CPU Parallelism (`99.77%`):** `mmap_streaming_physical_cores` — Zero-copy `mmap` weights + streaming PCM ring-buffer + physical-core-pinned worker pool running cache-tiled `asm!` GEMM.
8. **100+ Language Translation Quality (`99.78%`):** `sliding_context_window_indexed_batch` — Overlapping 3–5 line context windows with explicit line-index/delimiter preservation and post-translation alignment recovery.
9. **Quantized Kernel Block Layout (`99.76%`):** `q4_k_and_q8_0_block32` — GGUF-compatible 32-element block layouts (`Q8_0` + `Q4_0`/`Q4_K`) for AVX2+FMA / AVX-512 / NEON.
10. **Rare Proprietary Codec Policy (`99.49%`):** `pure_rust_core_plus_optional_external_probe` — Pure Rust natively handles MP4/MKV/WebM/MOV/WAV + AAC/Opus/MP3/FLAC/Vorbis/PCM; if an unsupported proprietary codec (e.g., Dolby TrueHD/DTS-HD) is encountered, fail clearly with remediation or allow opt-in `--ffmpeg-fallback`.

### Round 3 — Edge Cases, Safety & Verification (7/7)
11. **Noise & Hallucination Guard (`99.63%`):** `dsp_highpass_plus_no_speech_entropy_loop_guard` — Pure-Rust `80 Hz` high-pass + RMS AGC + `no_speech_prob` + `compression_ratio` + N-gram repetition loop killer with temperature fallback.
12. **2.5h Crash-Resume Checkpointing (`99.84%`):** `per_chunk_atomic_wal_checkpoint` — Content-hash keyed atomic JSONL/WAL checkpoints per VAD chunk in XDG cache dir (`~/.cache/qhsub/jobs/<blake3>/`), skipping completed chunks cleanly on resume.
13. **Model Weight Distribution (`99.86%`):** `auto_fetch_sha256_verified_plus_offline_path` — Tiny compiled binary; auto-download SHA256-verified GGUF weights + tokenizers with HTTP Range resume to `~/.local/share/qhsub/models/` on first run, plus `--model-dir` offline override.
14. **SIMD Runtime Dispatch (`99.94%`):** `runtime_cpuid_dispatch_with_scalar_fallback` — One universal binary dispatching `AVX-512` -> `AVX2+FMA` -> `ARM64 NEON` -> portable Rust scalar fallback at startup.
15. **Multilingual Script & RTL Safety (`99.82%`):** `nfc_bidi_aware_grapheme_wrapping` — UTF-8 NFC normalization, grapheme-cluster-aware CPS/line-width wrapping (CJK `2x` width, zero broken Indic/Bengali conjuncts), and BiDi/RTL punctuation preservation.
16. **Subtitle Output Formats (`99.90%`):** `srt_vtt_ass_dual_and_json` — `.srt`, `.vtt`, styled `.ass` (with RTL/Indic script font-safe styling), `--dual` (stacked bilingual original + target), and `.json` (full word-level timestamps & telemetry).
17. **Automated Precision Verification Gate (`99.89%`):** `wer_chrf_timestamp_iou_plus_rtf_gate` — Golden test suite validating ASR WER, NLLB `chrF++`, timestamp IoU/drift, and CPU Real-Time Factor (RTF) before completion.

## 3. Commercial / Future-Readiness Boundary
- Built initially as a standalone personal CLI + library workspace.
- Keep `qh-core` and engine crates strictly decoupled from any future UI, team server, or license layer so the core can cleanly support an Open-Core split later without refactoring.
