<div align="center">

# QiraHub-Studio (`qhs`)

**Hardware-Agnostic, Pure-Rust + `core::arch::asm!` Dual-Engine Subtitle (202 Languages) & Emotion-Preserving AI Dubbing + 250-Track Muxer Studio**

*Decodes audio in pure Rust without FFmpeg, executes quantized `Whisper` + `NLLB-200` inference via runtime-dispatched `AVX2+FMA` / `ARM64 NEON` inline assembly, builds a once-per-video `CanonicalPlate` for 3-stem separation & speaker cloning, masters mixes to EBU R128 (`-16 LUFS` / `-1.0 dBTP`), encodes pure-Rust `96/128 kbps` Opus & AAC-LC, and single-pass muxes `250+` tracks into Matroska (`oxideav-mkv`) or Fast-Start `co64` MP4 with `<= 500 ms` self-probe verification.*

[![CI](https://github.com/qira-dev/QiraHub-Studio/actions/workflows/ci.yml/badge.svg)](https://github.com/qira-dev/QiraHub-Studio/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust Edition](https://img.shields.io/badge/Rust-2024_Edition_(1.100)-orange.svg)](Cargo.toml)
[![Zero-C](https://img.shields.io/badge/Audit-Zero_C%2FC%2B%2B_%7C_Zero_FFmpeg-brightgreen.svg)](#why-qirahub-studio)
[![SIMD](https://img.shields.io/badge/SIMD-AVX2%2BFMA_%7C_NEON_%7C_Scalar-informational.svg)](crates/qhs-asm-kernels)
[![Languages](https://img.shields.io/badge/NLLB--200-202_Languages-teal.svg)](crates/qhs-core)
[![Muxer](https://img.shields.io/badge/Muxer-251%2B_Tracks_MKV_%7C_co64_MP4-purple.svg)](crates/qhs-mux)
[![MCP Server](https://img.shields.io/badge/MCP-JSON--RPC_2.0_Stdio_%26_HTTP-blueviolet.svg)](crates/qhs-cli/src/mcp.rs)

[**System Architecture**](#system-architecture) · [**Dual-Engine Flows**](#dual-engine-flows-sub-vs-dub) · [**10-Crate Workspace**](#10-crate-workspace-architecture) · [**Verified Benchmarks**](#verified-performance--precision-benchmarks) · [**Quickstart**](#quickstart) · [**CLI & MCP**](#cli-command-reference) · [**Specifications (`plan/`)**](#specification--roadmap-index)

</div>

---

## Why QiraHub-Studio?

Conventional media localization pipelines glue together Python scripts, `FFmpeg` subprocesses, and C/C++ bindings (`whisper-rs`, `audiopus`, `libass`), causing fragile cross-OS builds, duplicate ASR/separation work per target language, memory spikes on 2.5-hour films, and silent sync drift or `i16` Matroska timestamp overflows at high track counts.

**QiraHub-Studio (`qhs`)** replaces the entire stack with a single **4.0 MiB** pure-Rust + `core::arch::asm!` binary:

- **100% Pure Rust + `core::arch::asm!` Hot Kernels (Zero-C Audit):** Zero C/C++ sources, zero `cc`, `cmake`, `bindgen`, or `*-sys` bindings. Compiles identically across **Linux (`x86_64` / `aarch64` NEON / `musl` static)**, **macOS (Apple Silicon)**, and **Windows (`x86_64`)**.
- **Zero-Video-Frame-Decode (`--keep-original`):** Never decodes or re-encodes video frames (`H.264`, `HEVC`, `AV1`, `VP9`). Extracts audio once in pure Rust (`Symphonia` + `symphonia-opus`) with ISO-BMFF `elst` priming & timeline placement.
- **`1x` Master Pass -> `N`-Language Fan-Out:** Never repeats VAD, ASR, or 3-stem separation per language. Runs `1x` Master ASR / `CanonicalPlate` and fans out cleanly across **202** subtitle languages and **50+** dubbed audio tracks.
- **Decoupled Dual-Engine Architecture (`sub` | `dub` | `both`):** The **Subtitle Engine** (`sub`) stays strictly **Zero-GPU** (`16 kHz` Mono tap), while the **AI Dubbing Engine** (`dub`) is **Hardware-Agnostic** (`48 kHz` Stereo + `16 kHz` Mono Dual-Tap) with isolated `BLAKE3` `wal.jsonl` crash-resume logs (`{sub,dub}/wal.jsonl`).
- **250+ Track Single-Pass Muxer & `<= 500 ms` `qhs probe`:** Keeps all `200+` subtitle tracks in RAM (`0` open FDs), splits Matroska `Cluster`s safely at `delta_ticks > 30_000` (`0.1 ms` scale, preventing `i16` overflow), uses 2-byte VINT `TrackNumber`s for tracks `127+`, supports Fast-Start `co64` MP4 (`> 4 GiB`), and validates every muxed file before atomic rename.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Surfaces["Access Surfaces (qhs Binary · 4.0 MiB Stripped)"]
        CLI["CLI & Automation\nqhs sub · translate · probe · models"]
        MCP["First-Class MCP Server\nqhs mcp (JSON-RPC 2.0 Stdio & HTTP)"]
        EXT["Agent Ecosystem\nSKILL.md · Slash Commands · Hooks"]
    end

    subgraph Shared["Shared Zero-FFmpeg Ingestion & SIMD Core"]
        MED["qhs-media (Pure-Rust Dual-Tap)\n16 kHz Mono + 48 kHz Stereo · BMFF elst"]
        ASM["qhs-asm-kernels (core::arch::asm!)\nQ8_0 / Q4_0 / Q4_K GEMM · FFT · Mel · Dispatch"]
        DSP["qhs-dsp-vad (DSP & Dual-Signal VAD)\n80Hz/20Hz HPF · LUFS · pYIN F0 · RT60 · WSOLA"]
        WAL[("BLAKE3 JobKey & Crash-Resume WAL\nIsolated {sub,dub}/wal.jsonl")]
    end

    subgraph EngineSub["Engine 1: Subtitle Pipeline (sub · Strictly Zero-GPU)"]
        ASR["qhs-asr (Whisper large-v3-turbo)\nGGUF INT8/INT4 · DTW Alignment · Anti-Hallucination"]
        TR["qhs-translate (NLLB-200 600M)\n202 Languages · 3-5 Line Sliding Window"]
        SUB["qhs-subtitle (0-FD RAM Ergonomics)\nNFC · RTL-Only BiDi · Spaceless CJK/Thai Wrap"]
    end

    subgraph EngineDub["Engine 2: AI Dubbing Pipeline (dub · Hardware-Agnostic)"]
        PLT["CanonicalPlate (3-Stem + Diarization)\nDialogue / Music / SFX · Pyannote · OverlapGroup"]
        DUB["Config-Driven Dubber & Quality Critic\nSingle / SpecialistChain · BLAKE3 Seed · WSOLA"]
        MIX["1s Streaming Mixer + EBU R128 + Encoders\n-15dB Duck · -16 LUFS / -1dBTP · Opus / AAC-LC"]
    end

    subgraph Output["Unified Single-Pass Muxer & Self-Probe"]
        MUX["qhs-mux (oxideav-mkv + co64 MP4)\n251+ Tracks · 0.1ms i16 Guard · SeekHead/Cues"]
        PRB["Mandatory qhs probe (<= 500 ms)\nTrackIDs · i16 Overflow · Sync <= 40ms · CodecPrivate"]
    end

    CLI & MCP & EXT --> MED
    MED --> ASM & DSP
    MED -->|"16 kHz Mono Tap"| ASR
    MED -->|"48 kHz Stereo + 16 kHz Mono"| PLT
    ASR --> TR --> SUB
    PLT --> DUB --> MIX
    ASR & TR & PLT & DUB <--> WAL
    SUB & MIX -->|"both / mux"| MUX --> PRB
```

### Dual-Engine Flows (`sub` vs `dub`)

Because **Subtitling** and **AI Dubbing** have fundamentally different latency, hardware, and audio-engineering invariants, `qhs` runs them as two decoupled flows that share a single `qhs-media` pass and converge only at `qhs-mux`:

```mermaid
flowchart LR
    IN["Input Video\n(H.264/HEVC/AV1/VP9 Read-Only)"] --> DEMUX["1x Pure-Rust Demux & Decode\n(Track-0 Post-elst PTS Anchor)"]

    subgraph Flow1["Flow A — Subtitle Engine (qhs sub · Zero-GPU)"]
        direction LR
        S1["16 kHz Mono PCM\nPeak Heap <= 7.4 MiB"] --> S2["Dual-Signal VAD\n<= 28s Valley Cuts"]
        S2 --> S3["Whisper ASR + DTW\n0 Hallucination Guard"]
        S3 --> S4["NLLB-200 Batch\n202 Languages"]
        S4 --> S5["0-FD RAM Cues\nSRT / VTT / ASS / JSON"]
    end

    subgraph Flow2["Flow B — AI Dubbing Engine (qhs dub · Hardware-Agnostic)"]
        direction LR
        D1["48 kHz Stereo PCM\n+ 20Hz HPF Prosody"] --> D2["CanonicalPlate\n3-Stem + Diarization"]
        D2 --> D3["Single / SpecialistChain\nCritic (Cos >= 0.72)"]
        D3 --> D4["Joint-Stereo WSOLA\n[0.85x, 1.18x] Phase Lock"]
        D4 --> D5["1s Mixer + -16 LUFS\n96/128k Opus / AAC-LC"]
    end

    DEMUX --> Flow1
    DEMUX --> Flow2
    S5 -->|"qhs both / mux"| MUXOUT["qhs-mux (Single-Pass 251+ Tracks)\nMKV / co64 MP4 -> qhs probe"]
    D5 -->|"qhs both / mux"| MUXOUT
```

---

## 10-Crate Workspace Architecture

| Crate | Responsibility | Key Invariants |
| :--- | :--- | :--- |
| [`qhs-core`](crates/qhs-core) | Error taxonomy, `EngineProfile`, 202-language `NllbLangCode` / `Iso639_1` registry, pure-Rust `BLAKE3`, `JobKey`, XDG paths, `wal.jsonl`, `CorePool` | `#![forbid(unsafe_code)]`, atomic torn-line-safe WAL |
| [`qhs-asm-kernels`](crates/qhs-asm-kernels) | `core::arch::asm!` quantized `Q8_0`/`Q4_0`/`Q4_K` `vec_dot` & `gemm`, `f32` dot, 512-pt FFT, Mel filterbank, activations, CPUID dispatch | Runtime `AVX2+FMA` / `NEON` / Scalar parity `<= 1e-5` |
| [`qhs-media`](crates/qhs-media) | Pure-Rust container demux/decode (`MP4`/`MKV`/`WebM`/`Ogg`/`WAV`/`FLAC`/`MP3`), `bmff` `elst`, Dual-Tap (`48 kHz` Stereo + `16 kHz` Mono) resampler | Zero-FFmpeg core, `>384 kHz` OOM guard, `fsync` `.part` sink |
| [`qhs-dsp-vad`](crates/qhs-dsp-vad) | `80 Hz` / `20 Hz` Butterworth HPF, RMS AGC, dual-signal VAD, `28s` valley splitter, `LUFS`/`pYIN F0`/`RT60` prosody, Joint-Stereo `WSOLA` | `L/R > 0.99` phase lock, `[0.85x, 1.18x]` clamp, `0` alloc inner loop |
| [`qhs-asr`](crates/qhs-asr) | Pure-Rust GGUF v3 Whisper `large-v3-turbo` encoder-decoder, KV cache, DTW word timestamps, 5-layer anti-hallucination guard | `#![forbid(unsafe_code)]`, `mel_dtw_rtf = 0.00170` |
| [`qhs-translate`](crates/qhs-translate) | Pure-Rust NLLB-200 Distilled 600M (`M2M100`) encoder-decoder, SentencePiece FLORES-200 tokenizer, `3–5` line context window | `#![forbid(unsafe_code)]`, 1-by-1 marker-drop fallback |
| [`qhs-subtitle`](crates/qhs-subtitle) | Ergonomic cue segmentation, NFC normalization, RTL-only `RLI`/`PDI` BiDi isolation, spaceless CJK/Thai wrapping, `.srt`/`.vtt`/`.ass`/`.json` | `#![forbid(unsafe_code)]`, `0-FD` RAM cues, non-destructive writer |
| [`qhs-dub`](crates/qhs-dub) | Hardware-agnostic provider traits, 3-stem separation, Pyannote diarization, `CanonicalPlate`, `Single`/`SpecialistChain` + Critic, 1s mixer, EBU R128, Opus & AAC-LC encoders | `#![forbid(unsafe_code)]`, `-16 LUFS` / `-1.0 dBTP`, Symphonia-verified |
| [`qhs-mux`](crates/qhs-mux) | Single-pass 250+ track Matroska (`oxideav-mkv`) & Fast-Start `co64` MP4 muxer + `<= 500 ms` `qhs probe` | `#![forbid(unsafe_code)]`, `0.1 ms` `i16` Cluster split guard |
| [`qhs-cli`](crates/qhs-cli) | `qhs` binary, model manager (`SHA-256` + HTTP Range resume), JSON-RPC 2.0 MCP server, hooks, and golden test gates | `4.0 MiB` stripped release binary, `0.060 ms` MCP `p99` |

---

## Verified Performance & Precision Benchmarks

Measured on `Intel Core i5-6500` (4 cores / 4 threads, `AVX2+FMA`, 15 GiB RAM, `rustc 1.100.1`):

| Gate / Benchmark (`plan/06`) | Target | Measured Result | Status |
| :--- | :--- | :--- | :---: |
| **Zero-C / Zero-FFmpeg Audit** (`cargo tree --edges normal,build`) | `0` C/C++ or `*-sys` crates | `0` C/C++ crates | **PASS** |
| **Release Binary Size** (`target/release/qhs`, stripped) | Compact single binary | **`4.0 MiB`** | **PASS** |
| **`Q8_0` Quantized Kernels** (`qhs-asm-kernels` AVX2+FMA) | Bit-exact `i32` vs scalar | `vec_dot`: **12.86 GFLOP/s**, `gemm`: **15.61 GFLOP/s** | **PASS** |
| **Golden ASR / Translation / Sync** (`phase7_gates`) | `WER <= 0.08`, `chrF++ >= 48`, `IoU >= 0.85`, `drift <= 250 ms` | `WER`: **0.0000**, `chrF++`: **97.50**, `IoU`: **0.975**, `drift`: **38.3 ms** | **PASS** |
| **5-Min Silence & Music Hallucination Gate** | `0` phantom cues | **`0` phantom cues** | **PASS** |
| **DTW Alignment & MCP `p99` Under 100% 4-Core Load** | `RTF <= 0.06`, `p99 <= 50 ms` | `mel_dtw_rtf`: **0.00170**, `mcp_p99`: **0.060 ms** | **PASS** |
| **2.5h Crash-Resume Bit-Identical Parity** | Bit-identical WAL resume | Bit-identical (`fast` & `2.5h` stress suite) | **PASS** |
| **EBU R128 Mastering & Limiter** (`qhs-dub`) | `-16 ± 1 LUFS`, `<= -1.0 dBTP` | **`-16.0 LUFS`**, **`0` peaks above `-1.0 dBTP`** | **PASS** |
| **251-Track Single-Pass MKV + `qhs probe`** (`qhs-mux`) | `251` tracks, `<= 500 ms` probe, `0` `i16` overflows | **`251` tracks**, **`0` overflows**, `qhs probe` verified | **PASS** |

---

## Quickstart

### Build from Source (Pure Rust 1.100+, Zero System C Libraries Required)

```bash
git clone https://github.com/qira-dev/QiraHub-Studio.git
cd QiraHub-Studio
cargo build --release --workspace
./target/release/qhs --print-caps
```

### Run Full Workspace Verification & Zero-C Audit

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

---

## CLI Command Reference

| Command | Description |
| :--- | :--- |
| `qhs --print-caps` | Print SIMD dispatch path (`Avx2Fma`/`Neon`/`Scalar`), physical cores, 202 languages, and model status |
| `qhs probe <file> [--json]` | Run `<= 500 ms` structural container probe (`TrackEntry` count, `i16` Cluster overflows, `CodecPrivate`, `co64`, or raw audio tracks) |
| `qhs models <list\|verify\|pull>` | Inspect, `SHA-256` verify, or HTTP-Range resume download GGUF models |
| `qhs sub <video> --langs bn,ar,zh [--formats srt,vtt,ass]` | Run Zero-GPU 16 kHz Mono VAD -> Whisper ASR -> NLLB-200 -> subtitle export |
| `qhs translate <sub_file> --langs bn,es` | Translate existing `.srt`/`.vtt`/`.ass` files with preserved timings & BiDi/CJK wrapping |
| `qhs mcp [--http 127.0.0.1:PORT]` | Start JSON-RPC 2.0 MCP server (`stdio` default, or bearer-token + Origin-guarded localhost HTTP) |

---

## Model Context Protocol (`qhs mcp`)

`qhs mcp` exposes 6 native tools over `stdio` JSON-RPC 2.0 (or bearer-token-guarded localhost HTTP) with an async FIFO job queue (`sub_start`, `sub_status`, `sub_cancel`, `sub_formats`, `sub_languages`, `models_status`), sub-millisecond `p99` control-plane latency under 100% CPU load, and bundled agent assets in [`plugin/`](plugin/).

---

## Specification & Roadmap Index

- [**`AGENTS.md`**](AGENTS.md) — Non-negotiable Pure-Rust, Zero-FFmpeg & Zero-Overlap rules
- [**`plan/PROGRESS.md`**](plan/PROGRESS.md) — Live phase checklist (**Phases 0–11** built & verified) & benchmark log
- [**`plan/01_SYSTEM_BLUEPRINT.md`**](plan/01_SYSTEM_BLUEPRINT.md) — 10-crate architecture & memory budgets
- [**`plan/02_KERNEL_AND_SIMD_SPEC.md`**](plan/02_KERNEL_AND_SIMD_SPEC.md) — `core::arch::asm!` GEMM, FFT/Mel & CPUID dispatch
- [**`plan/03_MEDIA_VAD_AND_ASR_SPEC.md`**](plan/03_MEDIA_VAD_AND_ASR_SPEC.md) — Pure-Rust Dual-Tap demux, VAD & Whisper ASR
- [**`plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md`**](plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md) — NLLB-200 & Unicode/BiDi subtitle rendering
- [**`plan/08_DUBBING_AND_MUX_SPEC.md`**](plan/08_DUBBING_AND_MUX_SPEC.md) — `CanonicalPlate`, Critic, `WSOLA`, EBU R128, Opus/AAC & 250-track `oxideav-mkv`

---

## License

Licensed under the [**Apache License, Version 2.0**](LICENSE).
