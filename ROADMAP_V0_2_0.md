# QiraHub-Studio v0.2.0 — Ultra-Precision Execution Roadmap & Engineering Blueprint

**Target Release:** `v0.2.0` (from `v0.1.2` @ `7b4285a`)  
**Decision Authority:** [`AUDIT/DECISION_LOCK_V0_2_0.md`](./AUDIT/DECISION_LOCK_V0_2_0.md) (2,550 / 2,550 locked decisions, 16 mandatory `NO` rulings)  
**Workspace Constraints:** Rust `edition = "2024"`, `rust-version = "1.100"`, Zero FFmpeg, Zero C/C++ build scripts, `#![forbid(unsafe_code)]` in 9/10 crates (`unsafe` SIMD strictly isolated to `crates/qhs-asm-kernels`).

---

## 0. Agent Resume Protocol (Mandatory on Every Context Window / Session)

Any agent resuming or continuing `v0.2.0` work MUST execute these steps in exact order:
1. **Read First:** Read `ROADMAP_V0_2_0.md` (this file) and `AUDIT/DECISION_LOCK_V0_2_0.md` before editing any `.rs` file.
2. **Locate Active Batch:** Find the first incomplete `- [ ]` batch below (Batches 1 -> 2 -> 3 -> 4 -> 5). **Never** skip ahead or parallelize across dependent batches.
3. **Inspect Before Edit:** Read the target `.rs` files in that batch before modifying them so existing public APIs/contracts (`MelFilterbank`, `BlockQ4_0`, `BlockQ4_K`, `BlockQ8_0`, `Muxer`, etc.) are preserved or cleanly migrated.
4. **Verify Every Gate:** Run every exact `cargo` check/test/clippy command listed at the end of the active batch before marking `- [x]`.
5. **Update & Commit:** Mark completed checklist items `- [x]` in `ROADMAP_V0_2_0.md` and create one clean atomic git commit per completed batch.
6. **Obey All 16 `NO` Rulings:** Before touching `ac3`, `dts`, `truehd`, `wma`, `demux`, or `ffmpeg.rs`, cross-check Section 2 of `AUDIT/DECISION_LOCK_V0_2_0.md`.

---

## 1. 10-Crate Dependency DAG & Safety Boundary

```text
qhs-core               (#![forbid(unsafe_code)])
  ^
qhs-asm-kernels        (ONLY crate allowing unsafe std::arch SIMD; zero external deps, std only)
  ^
  +--- qhs-media       (#![forbid(unsafe_code)] — pure-Rust demuxers + AC3/EAC3/JOC/DTS/TrueHD/WMA + Symphonia)
  +--- qhs-dsp-vad     (#![forbid(unsafe_code)] — VAD, WSOLA, Biquad/Butterworth, prosody)
  +--- qhs-asr         (#![forbid(unsafe_code)] — in-memory 16 kHz planar f32 ASR)
  +--- qhs-translate   (#![forbid(unsafe_code)] — translation pipeline)
  +--- qhs-subtitle    (#![forbid(unsafe_code)] — UAX #29, BiDi, CJK/Thai, SRT/VTT/ASS)
  +--- qhs-dub         (#![forbid(unsafe_code)] — ducking, R128 mastering, Opus/AAC mdct_1024)
  +--- qhs-mux         (#![forbid(unsafe_code)] — streaming MP4/MOV/MKV/WebM muxers + probe)
         ^
       qhs-cli         (#![forbid(unsafe_code)] — CLI, MCP, audit, runner, phase7_gates)
```

---

## 2. Batch Execution Checklist (Sequential: 1 -> 2 -> 3 -> 4 -> 5)

### Batch 1 — `qhs-asm-kernels` SIMD Foundation + `qhs-core` Rational Types
**Status:** `- [x]` Complete

#### 1A. `crates/qhs-asm-kernels/` (Zero External Dependencies — `std` Only)
**Existing files to preserve & extend:** `src/{lib.rs, dispatch.rs, scalar.rs, x86_64.rs, aarch64.rs, mel.rs, quants.rs}` (`MelFilterbank`, `BlockQ4_0`, `BlockQ4_K`, `BlockQ8_0` remain intact).
- [x] **Dispatch, Guard & Arena (`src/dispatch.rs`, `src/arena.rs`, `src/lib.rs`):**
  - Extend `SimdPath` in `src/dispatch.rs` to add `Sse41` fallback (`x86_64` when `sse4.1` present without `avx2+fma`) and gate `Avx512` behind opt-in benchmark verification (`Avx2Fma` default on `x86_64`; `Neon` on `aarch64`; `Scalar` parity baseline).
  - Add `KernelDispatch` function pointers/methods for `fft_r2c`, `imdct_window_ola`, `qmf_32`, `qmf_64`, `cdlms_256`, `i64_matrix_fir_iir`, `resample_polyphase`, `r128_kweight_8ch`, and `true_peak_4x`.
  - Create `src/arena.rs`: `AlignedBuffer` (`#[repr(align(64))]`) + `ArenaBuffer` scratch allocator (zero heap alloc inside hot decode loops), RAII `DenormalGuard` (saves/restores `MXCSR` FTZ+DAZ on `x86_64` and `FPCR` FZ on `aarch64` in `Drop`), and branchless bitwise `flush_denormals_and_sanitize(buf: &mut [f32])` (replaces subnormals/NaN/Inf with `0.0`).
  - Document `// SAFETY:` on every `unsafe` SIMD fn in `x86_64.rs` and `aarch64.rs`.
- [x] **FFT / IMDCT (`src/fft.rs`):**
  - Unified radix-2 / radix-4 Split Real/Imag SoA (`64 B` aligned).
  - Unrolled register-resident kernels for `N = 16, 32, 64, 128`.
  - Stockham auto-sort kernels for `N = 256, 512, 1024, 2048, 4096`.
  - Stage-contiguous `const` `.rodata` twiddle tables (`< 1 MiB` total LUT footprint).
  - Fused KBD / Sine window + overlap-add (`imdct_window_ola`), R2C `N/2`-packed FFT for Mel/VAD, and 8-channel-across-lanes SIMD IMDCT option.
- [x] **QMF & Lossless Integer SIMD (`src/qmf.rs`, `src/lossless_int.rs`):**
  - `src/qmf.rs`: 32-band (DTS Core) and 64-band (DTS X96 + Atmos JOC) DCT/FFT + polyphase SIMD using a 2x mirrored/circular aligned delay ring (zero `memmove`).
  - `src/lossless_int.rs`:
    - `cdlms_predict_update_256`: `wrapping_i32` (`_mm256_mullo_epi32` + `_mm256_sign_epi32` / NEON `vmulq_s32` + sign) for WMA Lossless 256-tap CDLMS.
    - `i64_matrix_fir_iir`: `_mm256_mul_epi32` / NEON `vmull_s32` (`i64` accumulators) for TrueHD/MLP & DTS-HD XLL primitive matrices and FIR/IIR filters.
- [x] **Resampler, EBU R128 & BitReaders (`src/resample.rs`, `src/r128.rs`, `src/bitreader.rs`):**
  - `src/resample.rs`: 32-tap (ASR 16 kHz) and 64-tap (dubbing 44.1/48/96 kHz) Kaiser polyphase rational resampler with `u128`/`u64` Bresenham step + dual/quad FMA accumulators.
  - `src/r128.rs`: 8-lane parallel IIR for EBU R128 K-weighting + 4-phase polyphase 4x TruePeak oversampling.
  - `src/bitreader.rs`: Safe-slice `u64` `MsbBitReader` (`read_bits`, `peek_bits`, `skip_bits`, `read_ue_golomb`, `read_se_golomb`, `sub_reader`) and `LsbBitReader` (`read_bits`, `read_rice`, `sub_reader`) using `leading_zeros`/`trailing_zeros` (`LZCNT`/`TZCNT`) and `8 B` tail guard.
- [x] **Parity Tests (`crates/qhs-asm-kernels/tests/parity.rs`):**
  - Verify `Scalar` vs `Avx2Fma`/`Sse41`/`Neon` parity (`<= 1e-6` float, `0 LSB` integer) across FFT, `imdct_window_ola`, QMF-32/64, CDLMS-256, `i64` matrix, Resampler, R128, and BitReaders.

#### 1B. `crates/qhs-core/`
**Existing files to preserve & extend:** `src/{lib.rs, contracts.rs, error.rs, job.rs, threading.rs, wal.rs, blake3.rs, paths.rs, profile.rs, lang/mod.rs, lang/table.rs}`.
- [x] **Rational Timebase (`src/time.rs`, re-exported in `src/lib.rs`):**
  - Implement `RationalTime { pub num: u128, pub den: u128 }` + signed `RationalOffset { pub num: i128, pub den: i128 }` with exact GCD reduction, `pts_to_samples`, `samples_to_pts`, and overflow-safe `u128` cross-multiplication (`< 0.1 ms` drift over 10+ hours).
- [x] **Media / HDR / Codec Metadata (`src/contracts.rs`):**
  - Add `HdrFormat` (`Sdr`, `Hdr10`, `Hdr10Plus`, `Hlg`, `DolbyVision { profile: u8, level: u8, rpu_present: bool, el_present: bool, bl_signal_compat_id: u8 }`).
  - Add `DolbyVisionMeta` (`dvcc_raw: Vec<u8>`, `rpu_present: bool`, `el_present: bool`).
  - Add `AudioCodecProfile` (`Ac3`, `Eac3`, `Eac3AtmosJoc`, `DtsCore`, `DtsEs`, `Dts9624`, `DtsHdHr`, `DtsHdMa`, `TrueHd`, `TrueHdAtmos`, `Mlp`, `WmaV1`, `WmaV2`, `WmaPro`, `WmaLossless`, plus existing AAC/Opus/FLAC/ALAC/MP3/Vorbis/PCM).
  - Add `SpeakerMask` (bitmask up to 16ch / 7.1.4 / 9.1.6) and `AudioTrackMeta` (`codec: AudioCodecProfile`, `dialnorm_db: Option<i8>`, `dynrng_db: Option<f32>`, `speaker_mask: SpeakerMask`, `sample_rate: u32`, `bit_depth: u8`).
- [x] **Cache Alignment & Pipeline Contracts (`src/threading.rs`, `src/job.rs`, `src/wal.rs`):**
  - Add `#[cfg_attr(all(target_os = "macos", target_arch = "aarch64"), repr(align(128)))]` / `#[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), repr(align(64)))]` `CachePadded<T>` wrapper in `src/threading.rs`.
  - Update `src/job.rs` to allow `audio_tracks: Vec<AudioTrackInfo>` to be empty (`0`-audio AI-generated videos) and attach optional external script/subtitle dubbing mode.
  - Update `src/wal.rs` checkpoints to serialize `RationalTime` and `HdrFormat` cleanly.

**Batch 1 Gate:**
```bash
cargo check --workspace
cargo test -p qhs-asm-kernels -p qhs-core
cargo clippy -p qhs-asm-kernels -p qhs-core --all-targets -- -D warnings
```

---

### Batch 2 — Pure-Rust AC-3, E-AC-3 & Dolby Atmos JOC (`qhs-media`)
**Status:** `- [x]` Complete

#### 2A. Unified Decoder Trait & Fuzz Workspace Scaffold
- [x] Create `crates/qhs-media/src/codecs/mod.rs` defining:
  - `DecoderMode { CoreBedOnly, FullAtmosJoc }`
  - `AudioFrameBuf { pub planes: Vec<Vec<f32>>, pub sample_rate: u32, pub channels: u8, pub frames: usize, pub speaker_mask: SpeakerMask, pub pts: Option<RationalTime> }` (reusable pre-allocated planar scratch, zero per-packet alloc).
  - `DecodeStatus { Decoded { frames: usize }, NeedMoreData, FallbackToCoreBed }`
  - `AudioDecoder` trait: `decode_packet(&mut self, pkt: &[u8], out: &mut AudioFrameBuf) -> Result<DecodeStatus>`, `flush(&mut self)`, `track_meta(&self) -> &AudioTrackMeta`.
- [x] Keep all `codecs/*` decoders outputting native sample rates (`44.1/48/96/192 kHz`) — **NO** resampling inside decoders (`p2_338`).
- [x] Initialize fuzz workspace (`fuzz/Cargo.toml` depending on `libfuzzer-sys` + `qhs-media` + `qhs-mux`, with `fuzz/fuzz_targets/` directory).

#### 2B. `crates/qhs-media/src/codecs/ac3/`
- [x] `sync.rs`: Frame sync (`0x0B77` + `0x770B` byteswap scratch), 256-entry CRC-16 LUT (`crc1` + `crc2` per A/52), BSI (`bsid <= 8` AC-3, `bsid = 10..16` E-AC-3), explicit `dialnorm == 0` A/52 reserved handling (`p1_292`), `8` substreams max (`p1_048`).
- [x] `exponents.rs`: `const` 125-entry exponent LUT, D15/D25/D45 unpacking, E-AC-3 AHT 6-block exponent reuse.
- [x] `bitalloc.rs`: `const` `bap` LUTs, dirty-flag `bap[]` caching across blocks `1..5`, full A/52 masking curve loop (**NEVER** shortcut `bap=0` when `csnroffst == 0 && all fsnroffst == 0` per `p1_107`), `cplstre == 0` in block 0 allowed (`p1_055`).
- [x] `mantissa.rs`: `ieee754_bit_shift` scaling, asymmetric mantissa unpacking, AHT 6-block VQ (`hebap 1..7`) vs GAQ (`hebap 8..19` — governed strictly by `hebap`, NOT gain code == 0 per `p1_091`), E-AC-3 `dithflage == 0` -> `dithflag[ch] = false` (`p1_054`), SPX modulated noise, ECPL decorrelation, TPNP 128-sample pre-echo.
- [x] `imdct.rs`: 512-pt and 256-pt (short block) IMDCT via `qhs-asm-kernels::fft::imdct_window_ola`, verifying 512<->256 transition overlap-add alias cancellation (`p1_150`).
- [x] `joc.rs`: EMDF container parser -> OAMD object audio metadata + JOC spatial reconstruction (`64`-band QMF via `qhs-asm-kernels::qmf`, covariance/VBAP downmix matrix, linear parameter ramping, decorrelator, up to `16` JOC objects, automatic fallback to Core Bed on JOC/EMDF CRC error).
- [x] `mod.rs`: `Ac3Decoder` + `Eac3Decoder` implementing `AudioDecoder` with `DecoderMode::{CoreBedOnly, FullAtmosJoc}`, bypassing `dialnorm`/`dynrng` in raw decode while exposing them in `AudioTrackMeta`.

#### 2C. Batch 2 Verification & Fuzz Target
- [x] Golden vector parity tests (`crates/qhs-media/tests/ac3_eac3_golden.rs`): `>= 90 dB` SNR (dithered RMS `<= 0.5 dB`) vs reference vectors for AC-3 2.0/5.1, E-AC-3 5.1/7.1, 512<->256 transitions, `csnroffst == 0`, and E-AC-3 Atmos JOC (`CoreBedOnly` + `FullAtmosJoc`).
- [x] Fuzz target `fuzz/fuzz_targets/fuzz_ac3_eac3_joc.rs`.

**Batch 2 Gate:**
```bash
cargo check --workspace
cargo test -p qhs-media ac3
cargo clippy -p qhs-media --all-targets -- -D warnings
```

---

### Batch 3 — Pure-Rust DTS (Core..XLL), TrueHD/MLP & WMA (`qhs-media`)
**Status:** `- [x]` Complete

#### 3A. `crates/qhs-media/src/codecs/dts/`
- [x] `sync.rs`: Streaming pre-normalizer converting 14-bit/16-bit LE/BE syncwords (`0x7FFE8001`, `0xFE7F0180`, `0x1FFFE800`, `0xFF1F00E8`) into a reusable scratch buffer (`p2_094`, never mix byte-order inside core parser).
- [x] `core.rs`: Subband ADPCM (4-tap), VQ high-freq, 32-band SIMD QMF via `qhs-asm-kernels::qmf` with dual 512-tap NPR/PR tables, dynamic range & downmix coefficients.
- [x] `extensions.rs`: ExSS (`0x64582025`), XXCH (extended channels + downmix subtraction), X96 (`96 kHz` 64-band QMF), XBR (high-bitrate residual add).
- [x] `xll.rs`: DTS-HD Master Audio (`0x41A29547`) `i64` LPC + fixed-point channel decorrelation + separate Band 0 (48 kHz) and Band 1 (96 kHz) channel sets per `nNumFreqBands` (`p2_105`) + CRC-checked Core fallback on XLL corruption.
- [x] `mod.rs`: `DtsDecoder` implementing `AudioDecoder`.

#### 3B. `crates/qhs-media/src/codecs/truehd/`
- [x] `sync.rs`: Major Sync (`0xF8726FBA` TrueHD / `0xF8726FBB` MLP), explicit VBR TrueHD vs CBR MLP access-unit timing split (`p2_220`), `lossless_check` nibble verification at restart boundaries.
- [x] `huffman.rs`: `const` flat Huffman LUTs (tables 1–3) + `lsb_bypass`.
- [x] `filter.rs`: FIR/IIR order `<= 8` + primitive matrix (`frac_bits = 14`) via `qhs-asm-kernels::lossless_int::i64_matrix_fir_iir`, 23-bit LFSR `noisegen` for dithered/lossless paths.
- [x] `substream.rs`: Substream 0/1 (2.0/5.1), Substream 2 (7.1), Substream 3 (16-channel Atmos + OAMD), plus M2TS PID `0x83` AC-3 + TrueHD dual-stream splitter.
- [x] `mod.rs`: `TrueHdDecoder` implementing `AudioDecoder`.

#### 3C. `crates/qhs-media/src/codecs/wma/`
- [x] `tables.rs`: `0x0160` (WMA v1), `0x0161` (WMA v2), `0x0162` (WMA Pro), `0x0163` (WMA Lossless) Huffman/bark/exponent tables.
- [x] `lossy.rs`: `64 KiB` bit-reservoir ring, variable MDCT (`128..2048`) via `qhs-asm-kernels::fft`, 10-order LSP-to-LPC, WMA Pro tile `mclms`.
- [x] `lossless.rs`: 256-tap CDLMS via `qhs-asm-kernels::lossless_int::cdlms_predict_update_256` + Golomb-Rice / RL-VLC bit-exact `i32` reconstruction.
- [x] `mod.rs`: `WmaDecoder` implementing `AudioDecoder`.

#### 3D. Batch 3 Verification & Fuzz Targets
- [x] Golden vector parity tests (`crates/qhs-media/tests/dts_truehd_wma_golden.rs`):
  - `0 LSB` bit-exact `i32` parity for DTS-HD XLL (48 & 96 kHz), TrueHD/MLP (5.1/7.1/Atmos), and WMA Lossless.
  - `>= 92 dB` SNR for DTS Core/XXCH/X96/XBR and `>= 90 dB` SNR for WMA v1/v2/Pro.
- [x] Fuzz targets: `fuzz/fuzz_targets/fuzz_dts_xll.rs`, `fuzz/fuzz_targets/fuzz_truehd.rs`, `fuzz/fuzz_targets/fuzz_wma.rs`.

**Batch 3 Gate:**
```bash
cargo check --workspace
cargo test -p qhs-media
cargo clippy -p qhs-media --all-targets -- -D warnings
```

---

### Batch 4 — Pure-Rust Demuxers, Streaming Muxers & 100% Lossless Video Passthrough
**Status:** `- [x]` Complete

#### 4A. Container Demuxers (`crates/qhs-media/src/demux/`)
- [x] `probe.rs`: Magic-byte probing + bounded head+tail duration scan (never read entire 50 GiB file to probe).
- [x] `bmff.rs`: Move/upgrade existing `crates/qhs-media/src/bmff.rs` -> `src/demux/bmff.rs` (re-export `pub use demux::bmff;` in `lib.rs` if needed by tests/callers, remove duplicate). Add MP4/MOV/fMP4 (`moof`/`traf`/`trun`/`sidx`), 64-bit `largesize`, `co64`, `ctts v1`, `elst`, `tkhd` rotation, verbatim `dvcC`/`dvvC`/`hvcC`/`avcC`/`av1C`/`vpcC` + `T.35` SEI discovery; recursion depth cap `<= 32` (`fail_closed`).
- [x] `mkv_demux.rs`: EBML/MKV/WebM streaming parser, all 4 lacing modes (None, Xiph, Fixed-size, EBML), `ContentCompAlgo = 3` header stripping, `BlockAdditions` (`Dolby Vision` RPU/EL), `DiscardPadding`, recursion depth cap `<= 32`.
- [x] `mpeg_ts.rs`: `188`/`192`/`204` byte packet stride auto-detect, 33-bit `2^33` PCR/PTS rollover unwrap, PES bounded buffer (`<= 16 MiB` video, `<= 64 KiB` audio), LATM/ADTS unwrap, M2TS `0x83` AC-3+TrueHD split.
- [x] `asf.rs`: Pure-Rust ASF/WMV/WMA packet demuxer (`0x0160..0x0163`).
- [x] `riff_avi.rs` & `ogg.rs`: RIFF/RF64/OpenDML AVI + Ogg page/granule demuxer.
- [x] `decode.rs`: Wire `demux/` + `codecs/` + `symphonia`/`symphonia-opus` seamlessly; enforce `<= 64 MiB` video packet scratch cap and handle `0`-audio AI videos cleanly (`audio_tracks = []`, `p2_232`).

#### 4B. Streaming Muxers (`crates/qhs-mux/src/`)
- [x] `contracts.rs`: Extend `MuxTrack`/`MuxPacket` contracts with `HdrFormat`, `DolbyVisionMeta` (`dvcC`/`dvvC`), signed `i32` `ctts` composition offset, `tkhd` rotation, and MKV `BlockAdditions` / `DiscardPadding`.
- [x] `mp4.rs` (Full Rewrite — eliminate RAM `mdat_payload`!):
  - Stream packets directly to `BufWriter<File>` with 16-byte `mdat` `largesize` reservation -> patch final size on close.
  - Auto-switch `stco` -> `co64` whenever any chunk offset `> u32::MAX`.
  - `0.5–1.0s` temporal chunk interleaving across video/audio/subtitle tracks.
  - Emit `ctts v1` (signed `i32` composition offsets for B-frames), `elst` edit lists, `tkhd` rotation matrix, verbatim `stsd` (`dvcC`/`dvvC`/`hvcC`/`avcC`/`av1C`/`vpcC`), and `tx3g`/`wvtt` subtitle tracks.
- [x] `mkv.rs`:
  - Enforce `TimecodeScale = 100_000 ns` (`0.1 ms`), split `Cluster` before signed `i16` relative timestamp `> 32767`, reserve `SeekHead` via `EBML Void` and patch on close.
  - Preserve `BlockAdditionMapping`/`BlockAdditions` verbatim (Dolby Vision) and emit `DiscardPadding` on Opus/AAC frames.
- [x] `probe.rs` & `muxer.rs`:
  - Validate container compatibility (e.g., MOV+VP9 -> MKV policy, `tx3g`/`wvtt` in MP4, SRT/ASS in MKV) and reject malformed packet timestamps before writing.

#### 4C. Lossless Video Passthrough & Verification
- [x] Zero video decode/re-encode anywhere; only Annex B <-> AVCC start-code rewriting when container requires it.
- [x] Preserve Dolby Vision `dvcC`/`dvvC`, RPU NAL 62, EL NAL 63, Profile 7 `BL+EL`, HDR10+ `T.35` SEI, and HLG metadata verbatim.
- [x] Integration tests (`crates/qhs-mux/tests/`):
  - `video_passthrough_sha256.rs`: `SHA256(out_video_pkts) == SHA256(in_video_pkts)` on same-container remux.
  - `large_mp4_co64_sparse.rs`: Verify `> 4 GiB` MP4 streaming mux using sparse/synthetic chunks with `peak_heap <= 64 MiB`.
  - `ai_zero_audio_mux.rs`: Mux `0`-audio AI video + dubbed Opus track anchored to `video_pts_0` and exact video duration.
  - Fuzz targets: `fuzz/fuzz_targets/{fuzz_bmff, fuzz_mkv_demux, fuzz_mpeg_ts, fuzz_asf, fuzz_ogg}.rs` (total `9` fuzz targets across Batches 2–4: `ac3_eac3_joc`, `dts_xll`, `truehd`, `wma`, `bmff`, `mkv_demux`, `mpeg_ts`, `asf`, `ogg`).

**Batch 4 Gate:**
```bash
cargo check --workspace
cargo test -p qhs-media -p qhs-mux
cargo clippy -p qhs-media -p qhs-mux --all-targets -- -D warnings
```

---

### Batch 5 — Sync, Dubbing, Subtitles, CLI, `ffmpeg.rs` Deletion & `v0.2.0` Release Gates
**Status:** `- [x]` Complete

#### 5A. Timeline, Resampler, Dubbing & Subtitles
- [x] `crates/qhs-media/src/timeline.rs`: Migrate to `qhs-core::RationalTime` (`u128`/`i128`), handle VFR streams, explicit gap insertion & overlap resolution, anchor `0`-audio AI videos to `video_pts_0`.
- [x] `crates/qhs-media/src/resampler.rs`: Wrap/delegate existing resampler API to `qhs-asm-kernels::resample` (`32`-tap ASR / `64`-tap dubbing Kaiser polyphase).
- [x] `crates/qhs-dsp-vad/` + `crates/qhs-asr/`: Stream in-memory 16 kHz planar `f32` directly from `qhs-media::resampler` into VAD/ASR (**0** temporary `.wav` files on disk); 1-frame worker warm-up.
- [x] `crates/qhs-dub/`:
  - `encoder.rs`: Hook `mdct_1024` to `qhs-asm-kernels::fft`; default 96–128 kbps Opus VBR (+ AAC-LC).
  - `mastering.rs`: Hook EBU R128 K-weighting + 4x TruePeak to `qhs-asm-kernels::r128` (`-14/-16 LUFS +/- 0.5 LU`, `TruePeak <= -1.0 dBTP`).
  - `mixer.rs`, `dubber.rs`, `critic.rs`: Smooth sidechain ducking, capped `0.85x..1.25x` WSOLA + gap expansion, bypass ASR/VAD on `0`-audio AI videos when script/subs supplied.
- [x] `crates/qhs-subtitle/` (`cue.rs`, `render.rs`, `unicode.rs`):
  - UAX #29 Bengali grapheme-cluster-safe line wrapping, `\u2066..\u2069` BiDi isolates, spaceless CJK/Thai segmentation, and ASS `PlayResX`/`PlayResY` scaling matched to video resolution.

#### 5B. CLI, `ffmpeg.rs` Deletion & Final Security/Performance Gates
- [x] **Complete `ffmpeg` Removal Across Workspace:**
  - **DELETE `crates/qhs-media/src/ffmpeg.rs`** and remove `mod ffmpeg;` from `crates/qhs-media/src/lib.rs`.
  - Remove `ffmpeg_fallback` / `used_ffmpeg` / `ffmpeg_might_help` / `--ffmpeg-fallback` / `Error::FfmpegFallbackFailed` from:
    - `crates/qhs-core/src/error.rs`
    - `crates/qhs-media/src/decode.rs`
    - `crates/qhs-cli/src/{cli.rs, runner.rs, mcp.rs, audit.rs}`
  - Update test assertions (`crates/qhs-media/tests/extract.rs`, `crates/qhs-dsp-vad/tests/long_stream.rs`, `crates/qhs-cli/tests/{phase7_gates.rs, stress_resume_test.rs}`). *(Note: `tests/common/` fixture generators using `ffmpeg` only to synthesize test media are dev-only, never engine runtime).*
- [x] **Heap & Drift Gates:**
  - `crates/qhs-media/tests/peak_heap.rs`: Verify `<= 64 MiB` peak heap via counting allocator under 2.5h 7.1 + 50 GiB simulated 4K remux.
  - `crates/qhs-media/tests/drift_10h.rs`: Verify `< 0.1 ms` sync drift across a 10-hour VFR + multi-codec timeline.
- [x] **Fuzz, Bench & Supply-Chain Gates:**
  - Run all `9` fuzz targets (`>= 1,000,000` iters/target) with `0` panics/OOM.
  - Run `bench_extract` + decoder benchmarks confirming `>= 50x` AC-3, `>= 60x` DTS Core, `>= 40x` TrueHD 7.1, `>= 80x` WMA single-core throughput.
  - Run `smg` (ShellMind Guard) security scan (`0` critical/high findings).
- [x] **Version Bump & 3-OS CI/Release:**
  - Bump workspace version in `Cargo.toml` from `0.1.2` -> `0.2.0`.
  - Verify `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, and `.github/workflows/{ci.yml, release.yml}` (Linux, macOS, Windows).

**Batch 5 Gate:**
```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --workspace
```
