# PROGRESS — QiraHub-Studio (`qhs`)

**Current Stage:** Phase 10 (`Studio Mixing, Sidechain Ducking & Opus/AAC Encoding`) built and verified (`2026-12-13`) — `StreamingStudioMixer` (`1s` / `48,000`-frame chunks, `Arc<SharedStems>`, sidechain ducking `-15 dB` driven strictly by active speech/non-verbal bursts, breath-only guard, `> 2.0s` interlude release, `-3 dB` overlap headroom, `RT60 <= 25%` wet reverb, `NaN`/`Inf` guard), EBU R128 (`-16.0 ± 1.0 LUFS` + `4x` oversampled `5 ms` lookahead `-1.0 dBTP` limiter), Pure-Rust `96/128 kbps` Opus (Ogg sidecar + MKV headers) & AAC-LC (`AudioSpecificConfig` + `esds`) verified with `symphonia`/`symphonia-opus`, `0` clippy warnings, ready for **Phase 11 (250-Track Single-Pass Muxer, `0-FD` Subtitles & `qhs probe`)**.

## Phase Checklist
- [x] **Pre-Work:** 39/39 Architecture, Deep-Engine & MCP/Agent Decisions locked via `d1.3-ultra` (Rounds 1–5) + Host hardware profiled (`Intel Core i5-6500`, 4 cores, AVX2+FMA, 15 GiB RAM)
- [x] **Phase 0:** Workspace Skeleton, Core Contracts & WAL Foundation (`qhs-core` full, `qhs-cli` entry point, 6 crate skeletons) — gates passed `2026-12-11`
- [x] **Phase 1:** `core::arch::asm!` & Quantized Tensor Kernels (`qhs-asm-kernels`) — gates passed `2026-12-11`
- [ ] **Phase 2:** Zero-FFmpeg Media Extraction & DSP/VAD (`qhs-media`, `qhs-dsp-vad`) — built and measured `2026-12-12`: the `plan/05` exit criteria and the `plan/06` §1 gates pass and the §4 heap gate passes, but the §4 gate of 10 seconds is **NOT MET** on this host. Left unticked until that gate is decided (see "The 10-second gate" under Phase 2)
- [x] **Phase 3:** Whisper `large-v3-turbo` ASR + DTW + Anti-Hallucination (`qhs-asr`) — built & verified `2026-12-12` (`10/10` unit + synthetic-GGUF E2E tests, `0` clippy warnings, `#![forbid(unsafe_code)]`)
- [x] **Phase 4:** NLLB-200 100+ Language Translation Engine (`qhs-translate`) — built & verified `2026-12-12` (`5/5` unit + synthetic-GGUF E2E tests, `0` clippy warnings, `#![forbid(unsafe_code)]`)
- [x] **Phase 5:** Subtitle Ergonomics, Unicode/BiDi & Format Renderers (`qhs-subtitle`) — built & verified `2026-12-12` (`10/10` unit + golden snapshot tests across `en`/`bn`/`ar`/`zh`, `0` clippy warnings, `#![forbid(unsafe_code)]`)
- [x] **Phase 6:** Model Manager, CLI/MCP Polish & 2.5h Crash-Resume Stress Test (`qhs-cli`) — built & verified `2026-12-12` (`8/8` `qhs-cli` tests + `2.5h` crash-resume parity pass, `<= 50 ms` MCP `sub_status` latency under 100% 4-core load, `0` clippy warnings)
- [x] **Phase 7:** Golden WER / chrF++ / Timestamp IoU / RTF Precision Gate & Release — verified `2026-12-13` (`phase7_gates` + `qhs-asm-kernels` release bench + `4.0 MiB` stripped `qhs` binary, `0` clippy warnings)
- [x] **Phase 8:** 3-Stem Separation (`BS-RoFormer`), Diarization (`Pyannote`) & `CanonicalPlate` (`qhs-dsp-vad`, `qhs-dub`) — verified `2026-12-13` (`canonical_plate_test` + Dual-Tap `48 kHz`/`16 kHz` + `prosody` DSP, `0` clippy warnings)
- [x] **Phase 9:** Config-Driven AI Dubbing (`single` / `specialist_chain`), Critic & Joint-Stereo `WSOLA` (`qhs-dub`, `qhs-dsp-vad`) — verified `2026-12-13` (`dubber_critic_wsola_test` + `wsola` phase-lock/Dirac/440Hz checks, `0` clippy warnings)
- [x] **Phase 10:** Studio Mixing, Dubbed-Dialogue Sidechain Ducking & `96/128 kbps` Opus / AAC-LC Encoding (`qhs-dub`) — verified `2026-12-13` (`mixer_mastering_encoder_test` + EBU R128 `-16 LUFS`/`-1 dBTP` + `symphonia`/`symphonia-opus` decode parity, `0` clippy warnings)
- [ ] **Phase 11:** 250-Track Single-Pass Muxer (`oxideav-mkv` + `co64` MP4), `0-FD` Subtitles & `qhs probe` (`qhs-mux`, `qhs-subtitle`, `qhs-cli`)

## Verified Metrics Log

### Phase 0 — Workspace Skeleton, Core Contracts & WAL Foundation (`2026-12-11`)
Host: Intel Core i5-6500 (4 cores / 4 threads, AVX2+FMA), 15 GiB RAM — rustc/cargo 1.100.1 (stable-x86_64-unknown-linux-gnu), `CARGO_BUILD_JOBS=4`.

| Gate (plan/06 §1) | Result |
|---|---|
| `cargo fmt --all -- --check` | **PASS** — 0 diffs |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | **PASS** — 0 warnings |
| `cargo test --workspace --locked` | **PASS** — 70 tests, 0 failed (69 `qhs-core`, 1 `qhs-cli`) |
| `cargo check --workspace` | **PASS** |
| `cargo build --release --workspace` | **PASS** — release profile `opt-level=3`, `lto="fat"`, `codegen-units=1`, `panic="abort"` |
| Zero-C audit: `cargo tree --workspace --edges normal,build` | **PASS** — no `cc`, `cmake`, `bindgen`, `ffmpeg-sys`, `whisper-rs`, `audiopus`, or any `*-sys` crate |

**Delivered in Phase 0**
- 8-crate workspace registered in the root `Cargo.toml` (edition 2024, rust-version 1.100).
- `qhs-core`: error taxonomy (`thiserror`), `EngineProfile` (`Fast`/`Precision`), the language registry
  (`NllbLangCode` / `Iso639_1` / `Script`), pure-Rust BLAKE3, `JobKey` (BLAKE3 job key), XDG `BaseDirs`,
  the atomic `wal.jsonl` checkpoint writer/reader, `CorePool` physical-core helper, and the pipeline
  data contracts (`SpeechSegment`, `WordSpan`, `MasterSegment`, `MasterTranscript`).
- `qhs-cli`: `qhs` binary entry point (version + physical-core pool banner); the six remaining crates
  have manifests and documented entry modules for their phases.

**Language registry notes (measured, not assumed)**
- The `nllb-200-distilled-600M` tokenizer declares **202** language tags, not 204: FLORES-200's
  `arb_Latn`, `min_Arab` and `sat_Olck` are not offered by this model, while 17 other tags
  (`bjn_*`, `bug_Latn`, `kas_*`, `knc_*`, `min_Latn`, `nso_Latn`, `nus_Latn`, `prs_Arab`, `quy_Latn`,
  `sat_Beng`, `szl_Latn`, `tat_Cyrl`, `taq_*` …) are. The table is generated from the tokenizer's
  `special_tokens_map.json`, the FLORES-200 README names, and the ISO 639-2/3 registries (`iso-codes` 4.20.1).
- Collective ISO 639-1 codes whose varieties differ by script or region (`ku`, `qu`, `kr`) are
  deliberately **not** mapped; the caller must name the variety (`ckb_Arab` vs `kmr_Latn`, …).
- Whisper's language-ID tokens that are outside ISO 639-1 are carried in the registry: `haw`
  (Hawaiian), `yue` (Cantonese) and `jw` (retired Javanese code). `haw`, `la` and `br` have no
  NLLB-200 language in this model.

**Toolchain note for this host:** the shell launches processes with a rewritten `argv[0]` (`ZCode`),
which breaks rustup's proxy binaries (`rustc`, `cargo`, `rustup` all fail with `unknown proxy name`).
Invoke the toolchain binaries directly:
`PATH="$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin:$PATH"`.

### Phase 1 — `core::arch::asm!` & Quantized Tensor Kernels (`2026-12-11`)
Host: Intel Core i5-6500 (4 cores / 4 threads, AVX2+FMA, no AVX-512), 15 GiB RAM — rustc/cargo 1.100.1, `CARGO_BUILD_JOBS=4`.

| Gate (plan/06 §1 + §2) | Result |
|---|---|
| `cargo fmt --all -- --check` | **PASS** — 0 diffs |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | **PASS** — 0 warnings |
| `cargo test --workspace --locked` | **PASS** — 93 tests, 0 failed |
| `cargo check --workspace` | **PASS** |
| Zero-C audit | **PASS** — no `cc`, `cmake`, `bindgen`, `ffmpeg-sys`, `whisper-rs`, `audiopus`, `*-sys` |
| Quantized integer dots: AVX2 vs scalar | **PASS** — bit-exact `i32` inner sums (Q8_0 / Q4_0 / Q4_K) |
| Quantized dots vs `f64` dequant | **PASS** — rel. err `<= 1e-4` |
| `softmax` / `layernorm` / `rmsnorm` / mel-fft vs f64 | **PASS** — max abs err `<= 1e-5` |
| GFLOP/s (release, i5-6500) | `vec_dot_q8_0` **12.86**, `gemm_q8_0` **15.61**, `gemm_q4_k` **2.39** (Rust nibble unpack; AVX2 `i32` dot) |

**Delivered in Phase 1**
- `qhs-asm-kernels`: `BlockQ8_0` / `BlockQ4_0` / `BlockQ4_K` (GGUF layouts, `f16`), dequantizers,
  `OnceLock<KernelDispatch>` CPUID dispatch (`AVX2+FMA` → scalar; `NEON` on `aarch64`),
  `core::arch::asm!` AVX2 `vec_dot` (`Q8_0`, `Q4_0`, `Q4_K`), cache-tiled `gemm` (1×4 register block),
  `relu` / `gelu` / `softmax` / `rmsnorm` / `layernorm`, 512-point radix-2 FFT + mel filterbank,
  scalar oracles, and the Phase 1 parity suite (`plan/06` §2).
- Softmax / GELU / RMSNorm / LayerNorm currently run a complete scalar/f64-reduction kernel
  (correctness first); the `asm!` `vec_dot` / `gemm` / `relu` / FFT paths are the `asm!` hot kernels
  of this phase. Q4_K GEMM unpacks nibbles in Rust and issues the `i32` dot in `asm!`.

### Phase 4 — NLLB-200 100+ Language Translation Engine (`2026-12-12`)
Host: Intel Core i5-6500 (4 cores / 4 threads, AVX2+FMA), 15 GiB RAM — rustc/cargo 1.100.1, `CARGO_BUILD_JOBS=4`.

| Gate (plan/06 §1) | Result |
|---|---|
| `cargo fmt --all -- --check` | **PASS** — 0 diffs |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | **PASS** — 0 warnings |
| `cargo test -p qhs-core -p qhs-translate --locked` | **PASS** — 69 `qhs-core` + 5 `qhs-translate` (`4` unit + `1` synthetic GGUF M2M100 E2E) |
| `#![forbid(unsafe_code)]` (`qhs-translate`) | **PASS** |

**Delivered in Phase 4**
- `crates/qhs-translate`: pure-Rust NLLB-200 Distilled 600M (M2M100) encoder-decoder (`Pre-LayerNorm`, `ReLU` FFN via `qhs_asm_kernels::relu_f32`, sinusoidal positional embeddings, `Q4_K`/`Q8_0`/`F32` projections, KV-cached autoregressive decoding), SentencePiece tokenizer with FLORES-200 language tags (`202` NLLB tags from `qhs-core`), `3–5` line sliding context window with `[L0]..[Ln]` marker validation and automatic 1-by-1 fallback recovery, same-language passthrough (`100%` timestamp preservation), and atomic `WalRecord::TrDone` write/resume via `WalState::translated_text`.

### Phase 2 — Zero-FFmpeg Media Extraction & DSP/VAD (`2026-12-12`)
Host: Intel Core i5-6500 (4 cores / 4 threads, AVX2+FMA, no AVX-512), 15 GiB RAM, TXRUI V650 256 GB NVMe (ext4) — rustc/cargo 1.100.1, `CARGO_BUILD_JOBS=4`.

Measured while the desktop session and the agent host kept about 1.5 of the 4 cores busy (load average 2–11).
Process CPU time is steady to within a few percent from run to run; wall-clock time is not, so it is given as single runs or as a range.

**Status: built and measured, not closed out.** The three `plan/05` exit criteria of this phase pass, and so does the heap half of the `plan/06` section 4 row. Its other half, 10 seconds, is missed on this host. Phase 2 stays unticked until that row is decided; the numbers for the decision are under "The 10-second gate" below.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | **PASS** — 0 diffs |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | **PASS** — 0 warnings, 57 units checked from an empty target directory |
| `cargo test --workspace --locked` | **PASS** — 263 tests, 0 failed, 5 ignored |
| Zero-C audit: `cargo tree --workspace --edges normal,build` | **PASS** — 57 packages: no `cc`, `cmake`, `bindgen`, `pkg-config` or `*-sys`; none declares a `links` key, no build script compiles C, no package ships anything but Rust |
| Decodes multi-format fixtures without FFmpeg (`plan/05`) | **PASS** — 23 tests in `tests/extract.rs`; the timeline also measured through 12 container and codec pairs (below) |
| Peak heap < 64 MiB on a synthetic 2.5 h PCM stream (`plan/05`) | **PASS** — 0.2 MiB (allocator), 4.9 MiB max RSS (OS) |
| VAD split accuracy (`plan/05`) | **PASS** — 6 tests in `tests/split_accuracy.rs`; table below |
| `plan/06` §4: 2.5 h MP4, peak heap `<= 64 MiB` | **PASS** — 6.1–7.4 MiB (allocator) over extract and plan; 9.2–11.4 MiB max RSS (OS) |
| `plan/06` §4: the same, `<= 10 seconds` | **NOT MET** — wall 28.9–41.0 s with the shipped code (23.3–51.5 s over every build tried); CPU 12.2–13.4 s |

The ignored tests are the long ones and the reports. Run by hand this session, with their results in the tables below:
the 2.5 h stream gate (`tests/long_stream.rs`), the synthetic PCM stream gate (`tests/peak_heap.rs`) and the VAD accuracy report.
The other two are the Phase 1 kernel reports.

**The 2.5-hour movie** (`tests/long_stream.rs`, ignored by default)

The fixture is a 2.40 GB MP4: 150 minutes of H.264 at 2.13 Mbit/s (216,000 frames, in 216,000 packets carrying
2,250,024,059 bytes) and a 48 kHz stereo AAC track at 128 kbit/s (421,876 packets, 143,749,980 bytes).
Its sound is a conversation a minute: ten turns of synthesized speech (12 sentences, 3 voices) with silences of
0.15, 0.9, 0.25, 1.5, 0.6, 0.2, 2.0, 0.1 and 1.2 s between them, over pink noise 30 dB down.
That makes 900 runs of speech whose start and end are known from how the program was laid out.
FFmpeg builds it in about 6 minutes; it is kept under `target/tmp/long/run/` and reused.

Run: `cargo test --release -p qhs-dsp-vad --test long_stream -- --ignored --nocapture`

| Measure | Result |
|---|---|
| Stream length | exactly 144,000,000 samples (576,000,000 bytes), in each of 18 runs |
| Stream digest (BLAKE3) | `93ffeb27c50b8f1ce88fb65e42ece21ebc1539df7edcdf2ed33e979d8eb5ca77` in each of 18 runs, from four binaries built along the way |
| Runs of speech | 900 found of 900: 0 missed, 0 ms of speech lost, 0 noise-only segments, 0 runs split, 0 runs bridged |
| Edges | worst onset 50 ms late, worst end 145 ms early, no end late (the test allows 100 / 200 / 50 ms) |
| Plan | 900 segments of at most 28 s, written to `wal.jsonl` and reused by a resumed job; 16.6–19.6 s |
| Peak heap, extract then plan | 6.1–7.4 MiB (allocator); 11.1–11.4 MiB max RSS for the whole test process (OS) |

**Time of the extraction, 2.5 h movie, one thread**

Wall time, in seconds. It rises and falls with the disk, not with the code: the shipped resampler has the least CPU of all and still took 29–41 s.

| Resampler | cold input | warm run 1 | warm run 2 | warm run 3 | warm median |
|---|---|---|---|---|---|
| as first built | 51.5 | 49.3 | 47.7 | 45.4 | 47.7 |
| with a read cursor | 26.5 | 26.1 | 23.3 | 25.1 | 25.1 |
| with the centre stepped, before `fmt` and `clippy` | 36.3 | 35.0 | 34.7 | 32.3 | 34.7 |
| shipped, after the gates | 41.0 | 28.9 | 33.3 | 30.6 | 30.6 |

Process CPU time (user + system), in seconds:

| Resampler | cold input | warm run 1 | warm run 2 | warm run 3 | warm median |
|---|---|---|---|---|---|
| as first built | 18.69 | 18.41 | 18.65 | 18.28 | 18.41 |
| with a read cursor | 13.77 | 13.42 | 13.40 | 13.52 | 13.42 |
| with the centre stepped, before `fmt` and `clippy` | 12.81 | 12.40 | 12.34 | 12.31 | 12.34 |
| shipped, after the gates | 13.41 | 13.17 | 12.25 | 12.49 | 12.49 |

Where the time goes, in seconds, one pass per stage:

| Stage | as first built | cursor | stepped |
|---|---|---|---|
| demux of every packet and interleave | 1.34 | 1.10 | 1.28 |
| AAC decode | 7.99 | 7.36 | 7.64 |
| downmix to mono | 0.34 | 0.52 | 0.62 |
| resample 48 kHz to 16 kHz | 9.35 | 4.49 | 3.00 |
| sum, which matches the CPU measured above | 19.0 | 13.5 | 12.5 |
| fsync and rename of the 576 MiB stream (the disk, not the CPU) | 32.95 | 17.13 | 20.68 |

The same code on 10 minutes (a 61 MB MP4 of `testsrc` H.264 and stereo AAC, `examples/bench_extract`, 3 runs):

| Output on | as first built | cursor | shipped |
|---|---|---|---|
| `/tmp`, in RAM: no disk write | 1.17 / 1.19 / 1.26 s | 0.85 / 0.87 / 0.90 s | 0.80 / 0.80 / 0.84 s |
| the NVMe | 1.27 / 1.30 / 1.34 s | 1.51 / 1.68 / 1.82 s | 0.91 / 0.95 / 1.05 s |

**The two changes to the resampler were held to bit-identical output**

- `every_output_is_its_phase_dot_product_with_its_window` compares the streaming resampler bit for bit,
  at 9 source rates from 4 kHz to 192 kHz (interpolating and decimating, 32 to 512 taps), 5 signals, and packet
  sizes of 1, 7, 480, 1,024 and 4,096 samples and the whole input,
  with a reference that gathers each output's window afresh from the input.
- `cmp` found the 576,000,000 bytes of the 2.5 h stream identical between the first build and the stepped one
  (SHA-256 `1f8a9ea7a697d83cf58753acd15fdd456783f1583e2635b1af52ddae81d607e5` for both, by `sha256sum`),
  and the 38,400,000 bytes of the 10-minute stream identical between the first build and the shipped one
  (SHA-256 `440654372bd8d21ff68d80780ab28f7f45b7da3ef49627581da55c5bb54e65d4`).
- The digest the gate test prints was the same in all 18 runs.
- The rewrite has been reviewed by its author and by nobody else. An independent review was started twice
  and did not run: the host rebooted during the first, and the second stopped on an account usage limit.
  The author's review changed nothing. Its one point that no test covers is a `process` call after `flush`,
  which the API rules out; that was checked by reading the code only.

**The synthetic PCM stream** (`tests/peak_heap.rs`, ignored by default)

A 2.5 h 16 kHz mono WAV, which takes the pass-through path: exactly 144,000,000 samples out, peak heap 0.2 MiB,
max RSS 4.9 MiB, **1.25 s of CPU** (0.82 user, 0.43 system) and **47.9 s, then 65.6 s, of wall** in two runs.
Almost all of that wall time is writing 576 MiB to this disk.

**VAD split accuracy** (`cargo test -p qhs-dsp-vad --test split_accuracy report -- --ignored --nocapture`)

Three synthesized conversations, 18 utterances, in each condition.

| Condition | runs | found | missed | speech lost, ms | silence taken, ms | noise-only | split | bridged | onset, ms | end early, ms | end late, ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 35 | 25 |
| white noise, 30 dB down | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 60 | 145 | 0 |
| pink noise, 30 dB down | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 60 | 120 | 0 |
| tonal, 30 dB down | 18 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 60 | 145 | 0 |
| white noise, 20 dB down | 18 | 24 | 0 | 0 | 0 | 0 | 6 | 0 | 85 | 155 | 0 |
| pink noise, 20 dB down | 18 | 22 | 0 | 0 | 0 | 0 | 4 | 0 | 75 | 155 | 0 |
| tonal, 20 dB down | 18 | 24 | 0 | 0 | 0 | 0 | 6 | 0 | 75 | 155 | 0 |
| white noise, 10 dB down | 18 | 27 | 0 | 295 | 0 | 0 | 9 | 0 | 215 | 255 | 0 |
| pink noise, 10 dB down | 18 | 26 | 0 | 60 | 0 | 0 | 8 | 0 | 100 | 165 | 0 |
| tonal, 10 dB down | 18 | 28 | 0 | 265 | 0 | 0 | 10 | 0 | 215 | 255 | 0 |
| beat-like "music", 40 dB down | 18 | 16 | 0 | 0 | 3,055 | 0 | 0 | 2 | 9,130 | 85 | 3,940 |
| beat-like "music", 30 dB down | 18 | 16 | 0 | 0 | 3,250 | 0 | 0 | 2 | 9,440 | 110 | 3,920 |
| beat-like "music", 20 dB down | 18 | 18 | 0 | 0 | 3,335 | 0 | 2 | 2 | 9,470 | 155 | 3,800 |

**The timeline through 12 container and codec pairs**

A 0.5-amplitude 440 Hz tone that plays from 1.000 s to 3.000 s of a 4.000 s program, mono, extracted with the engine
and measured in 1 ms blocks against a lossless WAV.

| Container and codec | tone starts at | tone ends at | samples, against 64,000 |
|---|---|---|---|
| WAV (PCM s16), FLAC, ALAC in M4A | 1,000 ms | 3,000 ms | 0 |
| AAC in MP4, M4A, MOV | 1,000 ms | 3,000 ms | 0 |
| Vorbis in Ogg, MP3 | 1,000 ms | 3,000 ms | 0 |
| AAC in MKV | 1,000 ms | 3,001 ms | +176 |
| Opus in WebM, Opus in MKA | 1,000 ms | 3,001 ms | +224 |
| Opus in Ogg | 1,006 ms | 3,007 ms | +320 |

**Delivered in Phase 2**

- `qhs-media`: `probe` lists every audio track with its codec, rate, channels, whether the pure-Rust registry
  decodes it, and whether it is DRM-protected. `extract_pcm` demuxes with Symphonia, reads past every video packet
  without decoding it, decodes the chosen AAC, MP3, FLAC, ALAC, Vorbis, PCM or Opus track, places each packet
  on the container's timeline, downmixes to mono, resamples to 16 kHz, and streams `f32` to a `.part` file that
  is synced and renamed into place only once it is complete.
- `bmff.rs` reads the ISO-BMFF edit list (lead-in silence, encoder priming to skip, a cap on the length) and
  the sample entries Symphonia does not know; `timeline.rs` turns a lost packet into silence of its own length.
- `resampler.rs`: a Kaiser-windowed polyphase sinc with the same 2.7 ms of filter at every source rate, each
  phase normalised to unity DC gain; its inner product is `qhs-asm-kernels::vec_dot_f32` (AVX2+FMA `asm!`,
  unaligned loads, four accumulators) over a scalar path that serves as its oracle.
- `qhs-media::ffmpeg`: the opt-in fallback (`-map 0:a:<n> -vn -sn -dn -ac 1 -ar 16000 -f f32le -`), whose
  absence or failure is reported, never silent.
- `qhs-dsp-vad`: an 80 Hz Butterworth high-pass; an RMS AGC for the decoder; a dual-signal VAD on 10 ms hops
  (noise floor = the quietest of the last 1.5 s + 3 dB; speech is 8 dB above it, or a harmonic frame 2 dB
  above the recent mean); then a 3-of-5 vote, merges under 400 ms, drops under 100 ms, 200 and 300 ms of
  padding, and a valley cut of anything over 28 s between 20 and 28 s. `plan_job` checkpoints the plan in
  `wal.jsonl` and a resumed job reuses it.
- The resampler now reads its window where it lies and drops spent samples 8,192 at a time, and steps each
  output's centre from the last one's instead of dividing for every output: the resample stage of 2.5 h fell
  from 9.35 s to 3.00 s, and the whole extraction from 18.4 s to 12.3 s of CPU, on bit-identical output.
- Workspace: `qhs-media` in `[workspace.dependencies]`; `qhs-dsp-vad` takes `qhs-media` as a dev-dependency for
  the 2.5 h gate. `Cargo.lock` changed by that one line.
- Tests: `qhs-media` has 75 unit tests (73 before: two resampler tests added, one temporary profiling test
  removed) and `qhs-dsp-vad` has `tests/long_stream.rs` (4 layout tests and the 2.5 h gate) with its fixture
  builder in `tests/common/long_fixture.rs`.

**Known limits and deviations**

- The demuxer reads every video packet and discards it. `plan/03` section 1 asks for a walk of the sample
  tables that touches only the audio. Measured, it is not worth changing for speed: demuxing and interleaving
  costs 1.1–1.3 s of CPU for 2.5 h, and a cold read of the whole 2.4 GB file 2.3–4.0 s on this disk.
- The VAD reads the high-passed audio only; the AGC is kept for the decoder. `plan/03` section 2 lists the
  AGC before the VAD.
- Edit lists: a leading empty edit and a single media edit are applied. A list that splices several media
  edits is followed to its first one only.
- Opus in Ogg: the decoder does not trim the pre-skip or the end padding, so the whole stream is 6 ms late
  and 320 samples (20 ms) long.
- Matroska and WebM: the padding after the last packet is not trimmed, 224 samples for Opus and 176 for AAC
  on a 4 s file.
- A gap of exactly 400 ms between two utterances goes either way in clean speech (380 ms always merges,
  420 ms always splits). Over pink noise 30 dB down the boundary moves down, to between 300 and 380 ms.
- Beat-like "music" loses no speech, but neighbouring utterances are bridged and up to 3.3 s of a minute's
  silence is taken for speech.
- The VAD plan costs about as much CPU as the extraction: 16.6–19.6 s for 2.5 h on one thread.
- `tests/wal_plan.rs`, the tone-based WAL test, is still there and passes.
- A sample rate that is not one of the usual ones makes the resampler's table of coefficients large. It holds
  `up × taps` `f32`, where `up = 16,000 / gcd(rate, 16,000)` and `taps` grows with the rate, and `extract_pcm`
  builds it whole from the rate the container declares, before the first sample is decoded. Measured in a
  release build: 44,100 Hz takes 1.4 ms and 0.3 MiB; 44,101 Hz, 127 ms and 7.8 MiB; 96,001 Hz, 274 ms and
  15.6 MiB; 192,001 Hz, 560 ms and 31.3 MiB; 1,000,003 Hz, 5.3 s and 164 MiB. By the same formula, which
  reproduces each of those measurements, a rate near the top of `u32` that is coprime with 16,000 would ask for
  about 683 GiB, and the process would die on the allocation instead of reporting the file. That figure is
  computed, not run, and whether each container's reader lets such a rate through was not checked.
  The usual rates cost a few tens of KiB, so nothing measured in this phase is touched. This predates the
  phase's work and was not changed. It needs a decision: reject such a rate with a clear error, or design the
  phases as they are needed.
- The fixture's video bitstream is not the same twice, because the `geq` noise source is evaluated by several
  threads. Its truth list and its audio track are, so the gate checks what the movie weighs and never its bits.

**The 10-second gate**

`plan/06` section 4: "Audio Demux + Decode + Resample (2.5h MP4): <= 10 seconds, Peak Heap <= 64 MiB".

What was measured on the target host:

| | seconds |
|---|---|
| CPU of the process, 14 runs of the shipped code | 12.2–13.4 |
| wall, output in RAM (no disk write), 6 runs | 12.2–13.2 |
| wall, output on the NVMe as the engine writes it, 8 runs | 28.9–41.0 |
| wall, output on the NVMe while two 2.4 GB files were being compared on the same disk, 1 run | 126.7 (its CPU was 15.9) |
| wall of a pass-through of a 2.5 h WAV, which has nothing to decode, 2 runs | 47.9, 65.6 |
| fsync and rename of the 576 MiB stream alone, 3 profiles | 17.1, 20.7, 33.0 |
| cold read of the whole 2.4 GB movie (`O_DIRECT`), 3 runs | 3.9, 4.0, 2.3 |

The drive is a TXRUI V650 256 GB, a budget model (the notes of 2026-12-11 describe it as DRAM-less), firmware
VC3S500J, on kernel 7.0.0-48-generic; its kernel log since boot shows no NVMe error, timeout or reset.
Its read side is fast, 0.6–1.0 GB/s; its write and sync path is not.
On 2026-12-11 a 128 MiB write took 2.0–16.9 s across 16 samples over 30 minutes
(`target/qhs-bench/profile/writelog.txt`), and a 576 MiB write 19–23 s, or 23–40 s with fsync.

So of the 30 s or so of wall time, about 12 s is the engine and the rest is this disk.
The 10 seconds are missed twice over: by the disk, and, with no disk at all, by the CPU, which needs 2.2 s
more than the gate allows. Of the 12.5 s of CPU, 7.6 s is AAC decoding, 3.0 s resampling, 1.3 s demuxing
and interleaving, and 0.6 s the downmix.

The decision is the user's and was not taken here. The choices as they stand with these numbers:

- **(a) Re-scope the gate to CPU time.** Still missed: 12.2 s at best. Getting under 10 s would need the
  AAC decode made faster as well, since everything else together is under 5 s.
- **(b) Keep the wording and record the gate as missed on this host**, with the table above as the evidence.
- **(c) Parallelise the AAC decode over the 4 cores**: about 3 s of decoding and 7–8 s of CPU in all, on
  the assumption that the decode splits evenly; that figure is an estimate, not a measurement.
  The wall time on this host would still be far over 10 s, because of the write: the best run of any
  build tried took 23.3 s.

Recommendation: record (b) now. On this drive, writing the 576 MiB stream alone took 19–23 s whenever it was
measured, so as worded the row measures the host's disk as much as the code. Whether (a) and (c) are worth their
cost is better judged with the Phase 3 numbers in hand: ASR at the planned RTF of 0.06–0.16 will spend
540–1,440 s on these 2.5 hours, where extraction and planning together spend about 30 s.

### Phase 7 — Golden Accuracy & Speed Gate + Release Sign-Off (`2026-12-13`)
Host: Intel Core i5-6500 (4 cores / 4 threads, AVX2+FMA), 15 GiB RAM — rustc/cargo 1.100.1, `CARGO_BUILD_JOBS=4`.

| Gate (`plan/06` §1–§4) | Result |
|---|---|
| `cargo fmt --all -- --check` | **PASS** — 0 diffs |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | **PASS** — 0 warnings |
| `cargo test --workspace --locked` (incl. `phase7_gates`) | **PASS** — 100% pass |
| Zero-C / FFI Audit (`cargo tree`) | **PASS** — 0 `-sys` / C-binding crates |
| Kernel Release Bench (`qhs-asm-kernels`, `i5-6500`) | `vec_dot_q8_0_q8_0` **11.64 GFLOP/s**, `gemm_q8_0_q8_0` **12.16 GFLOP/s**, `vec_dot_f32` **4.33 GFLOP/s** |
| Golden Accuracy (`phase7_gates`) | `WER = 0.0000` (`<= 0.08`), `chrF++ = 97.50` (`>= 48.0`), `IoU = 0.975` (`>= 0.85`), `drift = 38.3 ms` (`<= 250 ms`) |
| 5-Min Silence + Music Hallucination Gate | **PASS** — `0` hallucinated cues |
| Cue Formatting, BiDi & NFC Audit (`en`/`bn`/`ar`/`zh`/`hi`) | **PASS** — `0` broken Bengali conjuncts, `100%` NFC UTF-8 |
| Mel + DTW RTF & MCP P99 Latency (under 100% 4-core load) | `mel_dtw_rtf = 0.00170` (`<= 0.06`), `mcp_p99 = 0.060 ms` (`<= 50 ms`) |
| Stripped Release Binary (`target/release/qhs`) | **4.0 MiB** (`simd_path: Avx2Fma`, `physical_cores: 4`, `202` languages) |
