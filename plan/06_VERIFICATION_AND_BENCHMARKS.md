# 06 — Verification & Benchmark Precision Gates

No phase or final release is marked complete until every quantitative gate below is measured and passed on the target host (**Intel Core i5-6500 · 4 cores · AVX2+FMA · 15 GiB RAM**).

## 1. Static & Build Hygiene Gates (Every Phase)
1. `cargo fmt --all -- --check` -> **0 diffs**
2. `cargo clippy --workspace --all-targets --locked -- -D warnings` -> **0 warnings**
3. `cargo test --workspace --locked` -> **100% pass**
4. **Zero-C/C++ Audit:** `cargo tree` MUST contain zero `-sys` C-binding crates (`ffmpeg-sys`, `whisper-rs`, `cc`, `cmake`, `bindgen`).

## 2. Kernel Numeric Parity Gate (`qhs-asm-kernels`)
- `AVX2+FMA` `core::arch::asm!` vs `f64` scalar reference across lengths `1..1024`:
  - `Q8_0` / `Q4_0` / `Q4_K` integer dot sums: **0 bit mismatch** vs scalar quantized reference; `<= 1e-4` relative error vs dequantized `f64`.
  - `softmax`, `layernorm`, `rmsnorm`, `mel_fft`: **`<= 1e-5`** max absolute error.

## 3. Accuracy & Sync Precision Gates (Golden Suite)
| Metric | Scope | Pass Threshold |
|---|---|---|
| **ASR Word Error Rate (WER)** | Clean + lightly noisy multi-speaker clips (`en`, `bn`, `es`) | **`<= 8%` (`precision` / `v3-turbo`)**, **`<= 12%` (`fast`)** |
| **Translation Quality (`chrF++`)** | Master -> `bn`, `ar`, `es`, `zh`, `hi` golden pairs | **`>= 48.0 chrF++`** average across scripts |
| **Timestamp Alignment (IoU / Drift)** | Word & cue boundaries vs human-timed golden `.srt` | **Mean boundary drift `<= 250 ms`**, **IoU `>= 0.85`** |
| **Silence / Music Hallucination Rate** | 5-min pure music + silence clips | **0 hallucinated cues** |
| **Cue Formatting & BiDi Audit** | `.srt`, `.vtt`, `.ass`, `--dual` across `bn`, `ar`, `zh` | **0 broken Bengali conjuncts**, **0 line-count desyncs**, **100% NFC valid UTF-8** |

## 4. Performance & Resource Gates (on Intel i5-6500, 4 Cores, Zero GPU)
| Benchmark | Target |
|---|---|
| **Audio Demux + Decode + Resample (2.5h MP4)** | **`<= 10 seconds`**, Peak Heap **`<= 64 MiB`** |
| **ASR Real-Time Factor (`RTF = proc_time / audio_dur`)** | **`RTF <= 0.06`** (`fast` profile) · **`RTF <= 0.16`** (`precision` profile) |
| **NLLB-200 Translation Throughput** | **`>= 15 cues/sec`** per target language on 4 cores |
| **Peak Resident Memory (2.5h End-to-End)** | **`<= 4.5 GiB` RSS** (zero OOM / zero swap thrash) |
| **Crash-Resume Integrity (`SIGKILL` @ 50%)** | **Bit-identical** `.srt`/`.vtt`/`.ass` output vs uninterrupted run |
| **MCP Control-Plane Latency (`sub_status` under 100% CPU)** | **`<= 50 ms`** P99 response time; `0` dropped `audit_passed` checks |

## 5. Studio Dubbing & 250-Track Muxer Gates (Phases 8 – 11)
| Metric | Scope | Pass Threshold |
|---|---|---|
| **3-Stem Separation Bleed** | `BS-RoFormer` Dialogue/Music/SFX stems | **`-25 to -35 dB`** residual bleed bound (`NON_SPEECH_PASS_THROUGH` locked) |
| **WSOLA Time-Stretch & Phase Lock** | Stereo speech `[0.85x, 1.18x]`, `440 Hz` & Dirac tests | **L/R correlation `> 0.99`**, **0 `NaN`/`Inf`**, `target_samples ± 1` |
| **Loudness & True-Peak Mastering** | All 50 dubbed audio tracks (EBU R128 + 4x limiter) | **`-16 LUFS ± 1.0`**, **0 samples `> -1.0 dBTP`** even on `+12 dBFS` impulse |
| **Audio Bitrate Floor** | MKV Opus VBR (`standard` / `studio`) & MP4 AAC-LC | **`96 kbps`** default / **`128 kbps`** studio (never `64 kbps` with BGM+SFX) |
| **Container A/V Sync & `elst` Anchor** | 2.5h VFR + multi-`elst` + `ctts` v1 test fixture | **Container/head-tail sync drift `<= 40 ms`** vs Track-0 post-`elst` PTS |
| **MKV `0.1 ms` Cluster `i16` Guard** | `TimecodeScale = 100,000 ns`, `proptest` + 251-track MKV | **`delta_ticks <= 30_000` (`3,000 ms`)**, **0 `i16` relative timestamp overflows** |
| **250-Track Muxer RAM & `qhs probe`** | `1` video + `50` Opus + `200` ASS + originals | **Peak Muxer RAM `<= 2.0 GiB`**, `0-FD` RAM subs, `qhs probe` **`<= 500 ms`** |
| **BiDi & Spaceless Subtitle Audit** | 12 script families (RTL, CJK/Thai/Khmer, Latin/Indic) | `RLI`/`PDI` on RTL-dominant only; `UAX #29` wrap on spaceless only |
| **Demuxer Fuzz & WAL Crash-Resume** | 10,000+ mutated packets + torn last-line WAL `SIGKILL` | **0 panics**, bit-identical resume output, `0` leaked API keys in logs/WAL |
