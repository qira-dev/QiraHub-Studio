<div align="center">

# QiraHub-Studio (`qhs`)

**Hardware-Agnostic, Pure-Rust + `core::arch::asm!` Dual-Engine Subtitle (202 Languages) & Emotion-Preserving AI Dubbing + 250-Track Muxer Studio**

*Decodes audio in pure Rust without FFmpeg (`Symphonia` + `symphonia-opus` + ISO-BMFF `elst` timeline), executes quantized `Whisper large-v3-turbo` ASR & `NLLB-200` inference via runtime-dispatched `AVX2+FMA` / `ARM64 NEON` `core::arch::asm!` kernels, builds a once-per-video `CanonicalPlate` (`3-stem` separation, `Pyannote` diarization, `20 Hz` HPF `LUFS`/`pYIN F0`/`RT60` prosody), drives `Single` / `SpecialistChain` dubbing with a `QualityCritic` & Joint-Stereo phase-locked `WSOLA`, masters mixes to EBU R128 (`-16.0 LUFS` / `-1.0 dBTP` `4x`-oversampled lookahead), encodes pure-Rust `96/128 kbps` Opus & AAC-LC, and single-pass muxes `251+` tracks into Matroska (`oxideav-mkv`) or Fast-Start `co64` MP4 with `<= 500 ms` `qhs probe` self-verification.*

[![CI](https://github.com/qira-dev/QiraHub-Studio/actions/workflows/ci.yml/badge.svg)](https://github.com/qira-dev/QiraHub-Studio/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/qira-dev/QiraHub-Studio?color=blue)](https://github.com/qira-dev/QiraHub-Studio/releases/tag/v2.0.0)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust Edition](https://img.shields.io/badge/Rust-2024_Edition_(1.100)-orange.svg)](Cargo.toml)
[![Zero-C](https://img.shields.io/badge/Audit-Zero_C%2FC%2B%2B_%7C_Zero_FFmpeg-brightgreen.svg)](#why-qirahub-studio)
[![SIMD](https://img.shields.io/badge/SIMD-AVX2%2BFMA_%7C_NEON_%7C_Scalar-informational.svg)](#mathematical-formulations--dsp-internals)
[![Languages](https://img.shields.io/badge/NLLB--200-202_Languages-teal.svg)](#10-crate-workspace-architecture)
[![Muxer](https://img.shields.io/badge/Muxer-251%2B_Tracks_MKV_%7C_co64_MP4-purple.svg)](#matroska-oxideav-mkv--co64-mp4-byte-invariants)
[![MCP Server](https://img.shields.io/badge/MCP-JSON--RPC_2.0_Stdio_%26_HTTP-blueviolet.svg)](#model-context-protocol-qhs-mcp)

[**System Architecture**](#system-architecture) · [**Dual-Engine Flows**](#dual-engine-flows-sub-vs-dub) · [**Mathematical & DSP Internals**](#mathematical-formulations--dsp-internals) · [**Muxer Byte Invariants**](#matroska-oxideav-mkv--co64-mp4-byte-invariants) · [**10-Crate Workspace**](#10-crate-workspace-architecture) · [**Benchmarks & Gates**](#verified-performance--precision-benchmarks) · [**CLI & MCP**](#cli-command-reference) · [**Specifications (`plan/`)**](#specification--roadmap-index)

</div>

---

## Why QiraHub-Studio?

Conventional media localization stacks glue together Python orchestration, `FFmpeg` child processes, and fragile C/C++ FFI bindings (`whisper-rs`, `audiopus`, `libass`, `ffmpeg-sys`). That architecture fails in four predictable ways:

1. **Duplicate Work Per Language:** Running VAD, ASR, or 3-stem separation separately for each target language scales cost linearly $O(L \cdot T)$ instead of $O(1 \cdot T + L \cdot \text{fanout})$.
2. **Cross-OS Build & Memory Fragility:** C/C++ toolchains break musl static builds and Windows/macOS cross-compilation, while naive file-per-track subtitle pipelines exhaust OS file descriptors (`EMFILE`) and RAM at `200+` tracks.
3. **Matroska `i16` Cluster & VINT Traps:** Standard muxers overflow signed `i16` block relative timestamps when `TimecodeScale = 100_000 ns` (`0.1 ms` resolution) if clusters span `> 3.276 s`, or fail on 2-byte VINT `TrackNumber`s (`127+`).
4. **Audio-Engineering & Sync Failures:** Naive time-stretching breaks stereo phase (`L/R` comb filtering), breath noise falsely ducks background music, and un-oversampled limiters let inter-sample peaks clip past `-1.0 dBTP`.

**QiraHub-Studio (`qhs`)** solves all four inside a single **4.0 MiB** stripped pure-Rust + `core::arch::asm!` binary:

- **100% Pure Rust + `core::arch::asm!` Hot Kernels (Zero-C Audit):** Zero C/C++ source files, zero `cc`, `cmake`, `bindgen`, or `*-sys` crates. Verified across **Linux (`x86_64` / `aarch64` NEON / `musl` static)**, **macOS (Apple Silicon)**, and **Windows (`x86_64`)**.
- **Decoupled Dual-Engine Contract (`sub` | `dub` | `both`):** `qhs sub` is strictly **Zero-GPU** (`16 kHz` Mono tap), while `qhs dub` is **Hardware-Agnostic** (`48 kHz` Stereo + `16 kHz` Mono Dual-Tap) with isolated `BLAKE3` `wal.jsonl` logs (`{sub,dub}/wal.jsonl`).
- **`1x` Master Pass -> `N`-Language Fan-Out:** Builds one immutable `Arc<CanonicalPlate>` (or `MasterTranscript`) per video, fanning out across **202** subtitle languages and **50+** dubbed audio tracks with zero duplicate ASR or stem separation.
- **Zero-Video-Frame-Decode (`--keep-original`):** Never decodes or re-encodes video streams (`H.264`, `HEVC`, `AV1`, `VP9`), preserving chapters, rotation matrices, HDR atoms (`colr`/`mdcv`/`clli`/`dvcC`), and ASS `TTF`/`OTF` font attachments bit-for-bit.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Surfaces["Access Surfaces (qhs Binary · 4.0 MiB Stripped)"]
        CLI["CLI & Merge Gate\nqhs sub · translate · probe · models"]
        MCP["First-Class MCP Server\nqhs mcp (JSON-RPC 2.0 Stdio & HTTP)"]
        EXT["Agent Ecosystem\nSKILL.md · Slash Commands · Hooks"]
    end

    subgraph Shared["Shared Zero-FFmpeg Ingestion, SIMD & DSP Core"]
        MED["qhs-media (Pure-Rust Dual-Tap)\nSymphonia + BMFF elst · 16k Mono + 48k Stereo"]
        ASM["qhs-asm-kernels (core::arch::asm!)\nQ8_0 / Q4_0 / Q4_K GEMM · 512-pt FFT · Mel"]
        DSP["qhs-dsp-vad (DSP & Dual-Signal VAD)\n80Hz/20Hz HPF · LUFS · pYIN F0 · RT60 · WSOLA"]
        WAL[("BLAKE3 JobKey & Torn-Line-Safe WAL\nIsolated {sub,dub}/wal.jsonl")]
    end

    subgraph EngineSub["Engine 1: Subtitle Pipeline (sub · Strictly Zero-GPU)"]
        ASR["qhs-asr (Whisper large-v3-turbo)\nGGUF INT8/INT4 · DTW Alignment · 5-Layer Guard"]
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

`sub` and `dub` operate as strictly decoupled pipelines above `qhs-core` / `qhs-media` / `qhs-dsp-vad`. In `qhs both` mode, they share **one** `qhs-media` Dual-Tap decode pass and **one** `qhs-asr` pass, persist to isolated WAL subdirectories, and merge once inside `qhs-mux`:

```mermaid
flowchart LR
    IN["Input Video\n(H.264/HEVC/AV1/VP9 Read-Only)"] --> DEMUX["1x Pure-Rust Demux & Decode\n(Track-0 Post-elst PTS Anchor)"]

    subgraph Flow1["Flow A — Subtitle Engine (qhs sub · Zero-GPU)"]
        direction LR
        S1["16 kHz Mono PCM\nPeak Heap <= 7.4 MiB"] --> S2["Dual-Signal VAD\n<= 28s Valley Cuts"]
        S2 --> S3["Whisper ASR + DTW\n5-Layer Hallucination Guard"]
        S3 --> S4["NLLB-200 Batch\n202 FLORES-200 Tags"]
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

### Closed-Loop Dubbing, Critic & `WSOLA` Protocol (`SpecialistChain`)

```mermaid
sequenceDiagram
    participant PLT as CanonicalPlate (Arc)
    participant TRN as Translator (Max 2 Condense)
    participant TTS as Expressive Voice Actor (BLAKE3 Seed)
    participant CRT as QualityCritic (Max 3 Retry)
    participant WSL as Joint-Stereo WSOLA
    participant MIX as 1s Mixer + EBU R128 + qhs-mux

    PLT->>TRN: Segment text + duration budget + speaking rate (sps)
    loop Attempt 1..=3
        TRN-->>TTS: Condensed target text + adapter-driven normalization
        TTS->>CRT: Synthesized 48 kHz Stereo PCM (deterministic BLAKE3 seed)
        CRT->>CRT: Check LID (skip <=2w / <=600ms) · Source Leakage · Cosine >= 0.72 · Peak < -0.1 dBFS
        alt Critic Rejects & Retries < 3
            CRT-->>TRN: Feedback -> adjust seed / condense
        else Critic Passes or Best-Attempt Fallback
            CRT->>WSL: Trim >80ms edge silence + compute clamped ratio [0.85x, 1.18x]
        end
    end
    WSL->>MIX: Mono-summed lag applied identically to L/R (L/R > 0.99, COLA)
    MIX->>MIX: -15dB Sidechain (no breath trigger) -> -16 LUFS / -1dBTP -> Opus/AAC -> qhs probe (<= 500ms)
```

---

## Mathematical Formulations & DSP Internals

### 1. Polyphase Kaiser-Windowed Sinc Resampler & `> 384 kHz` OOM Guard (`qhs-media`)

To map arbitrary container sample rates $f_{\text{in}}$ cleanly to `16 kHz` Mono (ASR) and `48 kHz` Stereo (Dubbing) in a single pass with bit-identical streaming across packet boundaries:

$$L = \frac{f_{\text{out}}}{\gcd(f_{\text{in}}, f_{\text{out}})}, \qquad M = \frac{f_{\text{in}}}{\gcd(f_{\text{in}}, f_{\text{out}})}, \qquad N_{\text{taps}}(f_{\text{in}}) = \max\!\left(32,\; 32 \left\lceil \frac{\lfloor 128 \cdot f_{\text{in}} / 48000 + 0.5 \rfloor}{32} \right\rceil\right)$$

Each polyphase branch $p \in [0, L)$ is normalized to unity DC gain $\sum_{k=0}^{N_{\text{taps}}-1} h_p[k] = 1$ using a Kaiser window ($\beta = 9.0$) and evaluated via the `core::arch::asm!` 4-accumulator `AVX2+FMA` `vec_dot_f32` kernel. Containers declaring malformed coprime rates (`f_in > 384 kHz` or `L * N_taps > MAX_FILTER_COEFFS`) fail closed before allocation.

### 2. Quantized `core::arch::asm!` Kernels & Runtime CPUID Dispatch (`qhs-asm-kernels`)

Every hot matrix-vector and matrix-matrix multiply operates directly on quantized GGUF blocks without materializing full `f32` weight matrices:

- **`BlockQ8_0` (`34` bytes / `32` weights):** $y = \sum_b (d_b^{(x)} \cdot d_b^{(w)}) \sum_{i=0}^{31} q_{b,i}^{(x)} \cdot q_{b,i}^{(w)}$ accumulated in `i32` via `vpmaddubsw` + `vpmaddwd` (`AVX2`) or `sdot` / widening multiply (`NEON`), bit-exact against scalar `i32` and within `<= 1e-4` relative error vs `f64` dequantization.
- **`BlockQ4_0` (`18` bytes / `32` 4-bit weights)** & **`BlockQ4_K` (`144` bytes / `256` weights, 6-bit hierarchical scales/mins):** `1x4` register-tiled cache-blocked GEMM with subnormal float flushing (`|x| < 10^{-30} \to 0.0`) to eliminate x86/ARM denormal stalls.

### 3. Dynamic Time Warping (DTW) Word Alignment & Anti-Hallucination (`qhs-asr`)

Whisper encoder-decoder cross-attention weights across alignment heads are median-filtered and aligned onto `WordSpan`s via bounded monotonic DTW with chunk-duration clamping ($t_{\text{end}} \le t_{\text{chunk\_end}}$):

$$D[i, j] = \left(1 - \bar{A}[i, j]\right) + \min\!\Big(D[i-1, j],\; D[i, j-1],\; D[i-1, j-1]\Big)$$

Hallucinations during silence, music, or repetitive loops are suppressed via 5 deterministic gates: (1) dual-signal VAD pre-gating, (2) elevated `no_speech_prob` suppression, (3) gzip/LZ compression-ratio ceiling, (4) $n$-gram repetition loop detector, and (5) known-hallucination phrase blacklist gated on elevated `no_speech_prob`.

### 4. Dual-Signal VAD, `20 Hz` HPF & `pYIN` Prosody Contour (`qhs-dsp-vad`)

- **Dual-Signal VAD (`10 ms` hops):** Computes a running `1.5 s` noise floor $+ 3\text{ dB}$; triggers speech when frame energy is $+8\text{ dB}$ above floor OR harmonicity exceeds $+2\text{ dB}$ above the recent mean, smoothed by a `3-of-5` majority vote, `< 400 ms` gap merge, `< 100 ms` burst drop, `200/300 ms` asymmetric padding, and lowest-energy valley splitting at `20–28 s`.
- **Prosody Extraction:** Preceded by a `20 Hz` Butterworth HPF DC-blocker, extracts `100 ms` `LUFS`, YIN cumulative mean normalized difference pitch $d'(\tau) = \frac{d(\tau)}{\frac{1}{\tau}\sum_{j=1}^{\tau} d(j)}$ (`F0` Hz), physiological crest factor, speech rate (`sps`), and `RT60` room decay.

### 5. Joint-Stereo Phase-Locked `WSOLA` (`qhs-dsp-vad`)

To eliminate inter-channel phase drift and comb filtering when time-stretching stereo TTS audio to match source isochrony:

$$\delta^* = \arg\max_{\delta \in [-\Delta, +\Delta]} \sum_{n=0}^{W-1} \left(x_L[n] + x_R[n]\right)\left(y_L[n + \delta] + y_R[n + \delta]\right), \qquad y_{\text{out}}[t] = \frac{\sum_k w(t - t_k)\, x_{L/R}[t - t_k + s_k + \delta^*]}{\max\!\left(\sum_k w(t - t_k),\, 10^{-6}\right)}$$

- **Mandatory Invariants:** `20–40 ms` Hanning window (`50%` nominal overlap), `±10–15 ms` search tolerance, identical $\delta^*$ applied to both L and R channels (`L/R` correlation `> 0.99`), micro-segments `< 120 ms` bypassed (`1.0x`), hard stretch clamp **`[0.85x, 1.18x]`** after borrowing up to `50%` of trailing inter-segment silence, zero inner-loop heap allocations via `WsolaScratch`, and `target_samples ± 1` accuracy.

### 6. EBU R128 Loudness (`-16 LUFS`) & `4x` Oversampled True-Peak Limiter (`qhs-dub`)

- **Gated Loudness (ITU-R BS.1770-4):** Applies two-stage K-weighting (`+4 dB` high-shelf pre-filter + `38 Hz` RLB high-pass) over `400 ms` blocks with `75%` overlap (`100 ms` step), `-70 LUFS` absolute gate, and `-10 LU` relative gate, normalizing to **`-16.0 ± 1.0 LUFS`**.
- **`4x` Oversampled `5 ms` Lookahead Limiter:** Evaluates 4-tap Catmull-Rom inter-sample peaks across `4x` sub-phases and applies a `240`-frame (`5 ms` @ `48 kHz`) backward lookahead ramp + `50 ms` release envelope, guaranteeing **0** samples or inter-sample peaks above **`-1.0 dBTP`** ($10^{-1/20} \approx 0.8912509$).

---

## Matroska (`oxideav-mkv`) & `co64` MP4 Byte Invariants

| Invariant | Specification (`plan/08`, §6) | Implementation in `qhs-mux` |
| :--- | :--- | :--- |
| **`TimecodeScale` & `i16` Cluster Split Guard** | `TimecodeScale = 100_000 ns` (`0.1 ms` resolution). Block relative timestamps are signed `i16` (`[-32_768, 32_767]`). | `Cluster` MUST split whenever **`delta_ticks > 30_000`** (`3,000 ms` at `0.1 ms` scale) — preventing `i16` overflow across sparse tracks. |
| **2-Byte EBML VINT `TrackNumber` (`127..251+`)** | Tracks `1..=126` use 1-byte VINT (`0x80 \| n`); tracks `127..=16382` MUST use 2-byte VINT (`0x4000 \| n`). | Verified in `encode_ebml_vint` + `mux_251_tracks_test` (`1` Video + `50` Opus Audio + `200` `0-FD` RAM Subtitles). |
| **Subtitle Blocks & `CodecPrivate` Rules** | Every subtitle cue uses `BlockGroup` + `BlockDuration` (never `SimpleBlock`). `S_TEXT/ASS` requires `[Script Info]+[V4+ Styles]+[Events]`; `S_TEXT/UTF8` MUST omit `CodecPrivate`. | Enforced both at mux time (`mkv.rs`) and verified by `qhs probe` (`probe.rs`). |
| **Opus & AAC-LC Container Headers** | MKV Opus: 19-byte `OpusHead` (`pre-skip = 312`), `CodecDelay = 6_500_000 ns`, `SeekPreRoll = 80_000_000 ns`, `DiscardPadding` on EOS. MP4 AAC-LC: `AudioSpecificConfig` (`[0x11, 0x90]`) in `esds` + `elst` priming (`1024`/`2112`). | Pure-Rust encoders verified end-to-end against `symphonia-opus` and `symphonia` AAC decoders. |
| **Fast-Start `co64` MP4 & Atom Preservation** | `moov` placed before `mdat`; auto-upgrades `stco` -> `co64` when `> 4 GiB`; preserves `tkhd` rotation & `colr`/`mdcv`/`clli`/`dvcC` HDR atoms. | Two-pass `moov` sizing in `mp4.rs` + fail-closed `output_path != input_path` guard + atomic `.tmp` -> `qhs probe` -> `rename`. |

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
| **`Q8_0` Quantized Kernels** (`qhs-asm-kernels` AVX2+FMA) | Bit-exact `i32` vs scalar | `vec_dot_q8_0`: **11.64 GFLOP/s**, `gemm_q8_0`: **12.16 GFLOP/s**, `vec_dot_f32`: **4.33 GFLOP/s** | **PASS** |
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

`qhs mcp` exposes 6 native tools over `stdio` JSON-RPC 2.0 (or bearer-token-guarded localhost HTTP) with an async FIFO job queue (`sub_probe`, `sub_generate`, `sub_translate_srt`, `sub_status`, `sub_cancel`, `sub_models`), `0.060 ms` `p99` control-plane latency under 100% 4-core CPU load, and bundled agent assets in [`plugin/`](plugin/).

---

## Specification & Roadmap Index

- [**`AGENTS.md`**](AGENTS.md) — Non-negotiable Pure-Rust, Zero-FFmpeg & Zero-Overlap rules
- [**`plan/PROGRESS.md`**](plan/PROGRESS.md) — Live phase checklist (**Phases 0–11** built & verified) & benchmark log
- [**`plan/01_SYSTEM_BLUEPRINT.md`**](plan/01_SYSTEM_BLUEPRINT.md) — 10-crate architecture & memory budgets
- [**`plan/02_KERNEL_AND_SIMD_SPEC.md`**](plan/02_KERNEL_AND_SIMD_SPEC.md) — `core::arch::asm!` GEMM, FFT/Mel & CPUID dispatch
- [**`plan/03_MEDIA_VAD_AND_ASR_SPEC.md`**](plan/03_MEDIA_VAD_AND_ASR_SPEC.md) — Pure-Rust Dual-Tap demux, VAD & Whisper ASR
- [**`plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md`**](plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md) — NLLB-200 & Unicode/BiDi subtitle rendering
- [**`plan/05_ROADMAP_PHASES.md`**](plan/05_ROADMAP_PHASES.md) — Sequential **Phases 0 – 11** execution roadmap
- [**`plan/06_VERIFICATION_AND_BENCHMARKS.md`**](plan/06_VERIFICATION_AND_BENCHMARKS.md) — Quantitative precision, sync, loudness & muxer gates
- [**`plan/07_MCP_AND_AGENT_SPEC.md`**](plan/07_MCP_AND_AGENT_SPEC.md) — MCP server (`stdio` / localhost HTTP), agent skill & hooks
- [**`plan/08_DUBBING_AND_MUX_SPEC.md`**](plan/08_DUBBING_AND_MUX_SPEC.md) — `CanonicalPlate`, Critic, `WSOLA`, EBU R128, Opus/AAC & 250-track `oxideav-mkv`

---

## License

Licensed under the [**Apache License, Version 2.0**](LICENSE).
