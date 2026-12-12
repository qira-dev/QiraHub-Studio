# 01 — System Blueprint & Workspace Architecture (`QiraHub-Studio`)

## 1. Cargo Workspace Layout (10 Crates — Dual-Engine Core)

`QiraHub-Studio` unifies two **completely decoupled** pipelines (`sub` and `dub`) over a shared zero-C low-level core (`qhs-core`, `qhs-asm-kernels`, `qhs-media`, `qhs-dsp-vad`) and merges only at single-pass `qhs-mux` when `both` is requested.

```text
QiraHub-Studio/
├── Cargo.toml                      # Workspace root (Edition 2024, opt-level=3, LTO=fat, panic=abort release)
├── AGENTS.md
├── plan/                           # Multi-file engineering specs (00..08) & PROGRESS.md
├── plugin/                         # .claude-plugin/plugin.json, skills/, commands/, hooks/hooks.json
└── crates/
    ├── qhs-core/                    # Shared types (CanonicalPlate, OverlapGroup, DubSegment, MuxManifest), BLAKE3 JobKey, atomic wal.jsonl, CorePool
    ├── qhs-asm-kernels/             # core::arch::asm! hot math kernels (Q8_0/Q4_0/Q4_K GEMM, FFT/Mel, Softmax, RMSNorm, WSOLA/OLA SIMD)
    ├── qhs-media/                   # Zero-FFmpeg Pure-Rust demuxer + Dual-Tap decoder (48kHz Stereo f32 + 16kHz Mono f32)
    ├── qhs-dsp-vad/                 # 80Hz/20Hz HPF, AGC, energy+spectral VAD, RT60/LUFS/pYIN prosody contour, joint-stereo WSOLA
    ├── qhs-asr/                     # GGUF mmap loader + Whisper v3-turbo encoder/decoder + DTW word alignment + loop guard
    ├── qhs-translate/               # GGUF mmap loader + NLLB-200 distilled 600M INT4 + sliding context batcher (subtitles)
    ├── qhs-subtitle/                # 0-FD RAM SubtitleCue, UTF-8 NFC, RTL-only BiDi, spaceless UAX#29 wrap, .srt/.vtt/.ass/--dual/.json
    ├── qhs-dub/                     # Phase 8-10: BS-RoFormer 3-stem, Pyannote diarization, single/specialist_chain dubbing, mixing, Opus/AAC
    ├── qhs-mux/                     # Phase 11: Single-pass oxideav-mkv (250+ tracks, 0.1ms TimecodeScale) + fast-start co64 MP4 + qhs probe
    └── qhs-cli/                     # Binary `qhs`: `sub`, `dub`, `both`, `mux`, `probe`, `mcp`, model auto-fetcher
```

## 2. Decoupled Dual-Engine Data Contracts (`sub` | `dub` | `both`)

- **Isolation Rule:** `sub` and `dub` execute in isolated BLAKE3 `JobKey` WAL subdirectories (`~/.cache/qhs/jobs/<blake3>/{sub,dub}/wal.jsonl`). When `qhs both` runs, `qhs-media` performs **one** demux/decode pass (Dual-Tap) and feeds both engines concurrently without duplicating I/O or GPU ASR work.
- **Input Preservation Rule:** Input media (H.264/HEVC/AV1/VP9 in MP4/MKV/WebM/MOV) is 100% read-only; zero video re-encode; all original audio, subtitle, chapter, and ASS font attachment tracks are preserved untouched by default (`--keep-original` defaults `true`).

```text
[Input Video/Audio (Read-Only)]
   │
   ▼ (qhs-media: single-pass Dual-Tap demux + decode, zero video-frame decode)
   ├── Tap A (16 kHz Mono f32 mmap) ──► (qhs-dsp-vad + qhs-asr) ──► MasterTranscript
   └── Tap B (48 kHz Stereo f32 stream)
         │
         ├──[sub engine]──► (qhs-translate + qhs-subtitle) ──► 0..200+ Vec<SubtitleCue> (0-FD RAM)
         │
         └──[dub engine]──► (qhs-dub: BS-RoFormer 3-stem + Pyannote + Rust DSP)
                              ──► Arc<CanonicalPlate> (Dialogue, Music, SFX/Nature NON_SPEECH_PASS_THROUGH)
                              ──► Config-Driven Dub (single | specialist_chain) + Joint-Stereo WSOLA [0.85x, 1.18x]
                              ──► Streaming Mix (-16 LUFS, -1.0 dBTP) -> 96/128 kbps Opus (MKV) | AAC-LC (MP4)
                                    │
                                    ▼
                        (qhs-mux: single-pass oxideav-mkv / co64 MP4 + mandatory qhs probe)
                        Output: <stem>.{subbed,dubbed,qhs}.mkv (or .mp4 / --sidecar-audio)
```

## 3. Memory Budget (2.5-Hour Video on 15 GiB Host)
| Component | Peak RAM Target | Strategy |
|---|---|---|
| Audio PCM (`2.5h @ 16kHz Mono` + `48kHz Stereo` streaming) | **~32–96 MiB** active heap | Stream decoded `f32` PCM to cache `mmap` / chunked 1s rings; batch `fsync` per stage (never per frame) |
| Whisper `large-v3-turbo` (`Q8_0` / `Q4_K`) + KV-Cache | **~1.3 GiB** | `memmap2` read-only `mmap` + reusable worker arena; dropped before NLLB/TTS stage |
| NLLB-200 Distilled 600M (`Q4_K_M`) | **~420 MiB** (mapped) | Loaded sequentially after ASR handoff |
| `qhs-dub` Separation + Mixing (`Arc<CanonicalPlate>`) | **~300–600 MiB** | 1s streaming mix chunks; shared read-only Music + SFX stems across up to 50 dub tracks |
| `qhs-mux` (1 Video + 50 Audio + 200 Subtitle Tracks) | **<= 2.0 GiB** | `0-FD` RAM `Vec<SubtitleCue>` structs, `4 MiB` `BufWriter`, sparse-cluster interleaving |
| **Total Peak Resident RAM (`sub` / `dub` / `both`)** | **~1.4 – 2.2 GiB** | Leaves **> 6.5 GiB headroom** on 15 GiB host; scales cleanly from 4-core CPU to 64+ core/GPU |

## 4. Model Manifest & Storage Layout
- **Cache & Data Paths (XDG):**
  - Models: `$XDG_DATA_HOME/qhs/models/` (default `~/.local/share/qhs/models/`)
  - Checkpoints: `$XDG_CACHE_HOME/qhs/jobs/<blake3_input_plus_config>/{sub,dub}/wal.jsonl` (Phases 0–7 `sub` WAL lives cleanly under `<blake3>/wal.jsonl` or `sub/wal.jsonl`)
  - Binary entry point in `qhs-cli/Cargo.toml`: `qhs` (`qhs sub`, `qhs dub`, `qhs both`, `qhs mux`, `qhs probe`, `qhs mcp`).
- **Pinned Default Subtitle Models (GGUF v3):**
  - **ASR (Precision / Fast):** `whisper-large-v3-turbo` (`Q8_0` ~874 MiB / `Q4_K_M` ~520 MiB) | `whisper-small` (`Q8_0` ~265 MiB)
  - **Translation (200 Languages):** `nllb-200-distilled-600M` (`Q4_K_M` ~410 MiB)
- **Dubbing Model Adapters (Hardware-Agnostic, Zero Vendor Lock-In — see `08_DUBBING_AND_MUX_SPEC.md`):**
  - **3-Stem Separation:** `BS-RoFormer` / `Bandit v2` (Dialogue, Music, SFX/Nature)
  - **Diarization:** `Pyannote` speaker diarization + overlap detector
  - **Voice Synthesis / Cloning:** `Chatterbox Multilingual V3`, `Qwen3-TTS`, `CosyVoice 3`, `Fish Audio S2-Pro`, or remote HTTP/API adapters
- Every downloadable local model carries an exact **URL + byte size + SHA256 digest**; downloads use HTTP `Range` resume and fail closed on checksum mismatch.
