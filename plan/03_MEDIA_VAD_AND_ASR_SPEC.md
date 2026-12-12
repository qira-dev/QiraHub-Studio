# 03 — Media Extraction, DSP/VAD & Whisper ASR Specification

## 1. Zero-FFmpeg Media Layer (`qh-media`)
- **Pure-Rust Demux + Decode (`symphonia` pure-Rust features + `ogg`/`lewton`/`claxon` or native ISO-BMFF/Matroska probe):**
  - Strictly **ZERO** C-FFI (`no ffmpeg-sys`, `no mpv`, `no gstreamer`).
  - Containers: `.mp4`, `.m4v`, `.mov`, `.mkv`, `.webm`, `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`.
  - Audio Codecs: `AAC-LC`, `MP3`, `FLAC`, `Vorbis`, `ALAC`, `PCM (s16/s24/s32/f32)` via Pure-Rust `symphonia`; **Opus** ONLY via a 100% Pure-Rust decoder crate (never `libopus`/`audiopus` C-bindings — if a WebM/MKV Opus stream hits an unsupported edge feature, route to `--ffmpeg-fallback` if enabled).
  - **Multi-Audio Track Selection:** Support `--audio-track <index>` (default: first valid audio stream) for dual-audio movies/anime.
  - **Video-Frame Skip:** Only parse selected audio track samples (`stsz`/`stco` in MP4, audio track clusters in MKV); never touch H.264/HEVC/AV1/VP9 video packets.
  - **Dual-Tap Streaming Decode (`sub` vs `dub` vs `both`):**
  - In `sub` mode: resamples directly to `16,000 Hz` Mono `f32` PCM (`audio.f32` cache `mmap`).
  - In `dub` / `both` mode: decodes **once** to canonical `48,000 Hz` Stereo `f32` PCM (for separation, WSOLA, mixing, Opus/AAC) and derives the `16,000 Hz` Mono `f32` tap in the same single pass—zero duplicate demux/decode.
- **Resampler & OOM Guard:** Pure-Rust two-stage rational-bounded polyphase sinc resampler (`44.1kHz`/`48kHz`/`96kHz` stereo/5.1 -> `16,000 Hz` Mono `f32` or `48,000 Hz` Stereo `f32`). Sample rates `> 384 kHz` or coprime ratios (e.g. `1,000,003 Hz`) MUST use two-stage bounded decimation or fail closed before allocating filter tables (preventing `164 MiB–683 GiB` filter OOM). `0 Hz`, `> 16` channels, `NaN`/`±Inf`, and `0` audio tracks fail closed immediately.
- **Container Timing, `elst` & Batched `fsync` Invariants:**
  - Anchor all newly generated tracks to **Track 0's effective post-`elst` presentation start** (supporting multi-`elst` and negative `media_time`).
  - Handle `ctts` v0 (unsigned) vs v1 (signed negative B-frame offsets), `stsz` constant-size optimization, `stsc` bounds validation, `stts` zero-duration tail sanitization, `co64` (>4 GiB), `HE-AAC/SBR` decoded-frame rate doubling, `UTF-8 BOM` metadata stripping, `64 MiB` max single-packet cap, and DRM fail-closed (`encv`/`enca`/`ContentEncAlgo`).
  - **Batched `fsync`:** Flush/sync WAL & PCM buffers at coarse stage/segment boundaries (never per audio frame, eliminating the `17–33s` NVMe `fsync` stall measured in Phase 2).
- **Streaming Target:** Write decoded `16kHz` mono `f32` PCM into a temp cache-backed `mmap` file (`~/.cache/qirahub/jobs/<blake3>/audio.f32`) so a 2.5-hour video uses `~32 MiB` active heap instead of pinning `576 MiB`.
- **Rare Proprietary Codec Policy:**
  - If the audio track is `Dolby TrueHD`, `DTS-HD`, `EAC3/AC-3` (when unsupported), or encrypted DRM: emit a clear actionable error explaining the codec name, and support an explicit opt-in `--ffmpeg-fallback` flag that shells out to user-installed `ffmpeg -vn -ac 1 -ar 16000 -f f32le` if present on `$PATH`.

## 2. DSP Pre-Conditioning & VAD Splitter (`qh-dsp-vad`)
1. **DSP Conditioning:**
   - 2nd-order Butterworth **`80 Hz` High-Pass Filter** (kills rumble/wind/AC hum without touching human vocal fundamentals).
   - Gentle frame-level **RMS AGC** (prevents whisper clipping and boosts quiet dialogue before Mel extraction).
2. **VAD-First Parallel Splitter:**
   - Dual-signal VAD: short-time energy + spectral flatness / zero-crossing speech-band ratio (`300 Hz – 3400 Hz`) with hangover padding (`200 ms` pre-pad, `300 ms` post-pad).
   - Merge adjacent speech bursts separated by `< 400 ms` silence; split any continuous speech block `> 28.0 s` at lowest-energy valley (`20–28s` target window so each chunk fits inside Whisper's `30s` encoder receptive field with zero mid-word cuts).
   - Output `Vec<SpeechSegment>` persisted immediately to job `wal.jsonl`.

## 3. Whisper `large-v3-turbo` ASR Engine (`qh-asr`)
- **GGUF Mmap Loader:** Parses GGUF v3 header + tensor table, maps weights read-only via `memmap2`, verifies architecture metadata (`n_mels = 128` for `v3-turbo` vs `80` for `v2/small`).
- **30s Encoder Window Contract:** Pad every `< 30s` VAD speech chunk with zero-energy silence to exact `3000` Mel frames (`1500` encoder frames after Conv1D stride-2) so Whisper's learned `1500`-position embeddings align identically, while clamping DTW timestamps strictly to the actual unpadded `chunk_duration_ms`.
- **Master Language Strategy:**
  - Default (`--lang auto`): Run Whisper language-ID logits on the first `3s` of each VAD chunk. Preserve each chunk's original spoken `Iso639_1` language in `MasterTranscript` (handles mixed-language videos accurately).
  - Single-language fast path (`--force-lang en`): Skip language-ID softmax and lock prompt token `<|en|>`.
- **Cross-Attention DTW Word Timestamps:**
  - Extract attention weights from Whisper's alignment heads (`alignment_heads` metadata) during decoding.
  - Run Dynamic Time Warping (DTW) over Mel frames vs decoded token sequence to assign **exact `start_ms` / `end_ms` per word** (median-filtered to remove outliers).
- **Anti-Hallucination & Loop Guards (Mandatory):**
  - Skip/suppress decode if `no_speech_prob > 0.65` AND average log-prob `< -1.0`.
  - Compute zlib/LZ77 `compression_ratio` on decoded segment text; if `> 2.4`, trigger **temperature fallback** (`0.0 -> 0.2 -> 0.4 -> 0.6`).
  - N-gram repetition loop killer: abort & retry with higher temperature if any `2..6`-word n-gram repeats `>= 4` consecutive times.
  - Known Whisper silence hallucination blacklist filter (`"Thanks for watching"`, `"Subtitles by"`, `"MBC 뉴스"`, etc.) ONLY when `no_speech_prob > 0.45`.
- **Parallelism:**
  - Dispatch `SpeechSegment` queue across physical-core worker pool (`4` workers on `i5-6500`), writing each completed `MasterSegment` atomically to `wal.jsonl`.
