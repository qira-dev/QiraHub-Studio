# 04 — 100+ Language Translation, Subtitle Rendering & WAL Checkpoint Spec

## 1. NLLB-200 Multilingual Translation Engine (`qh-translate`)
- **Model:** `nllb-200-distilled-600M` in `GGUF Q4_K_M` (~410 MiB mmap'd) + SentencePiece BPE tokenizer (`256k` vocab, pure Rust).
- **Stage Handoff:** Drop Whisper encoder/decoder activation arenas *before* mapping NLLB-200 so Whisper + NLLB never compete for RAM on 15 GiB hosts.
- **200-Language Registry:**
  - Map standard ISO 639-1/2/3 CLI codes (`bn`, `en`, `es`, `ar`, `hi`, `zh`, `ja`, `fr`, `de`, `ru`, etc.) to FLORES-200 codes (`ben_Beng`, `eng_Latn`, `spa_Latn`, `arb_Arab`, `hin_Deva`, `zho_Hans`, `jpn_Jpan`, etc.).
  - Support `--langs all` (top 100+ curated pack or full 200) and comma-separated lists `--langs bn,en,ar,es`.
- **Sliding Context Window + Strict Line-Index Alignment:**
  - Group `MasterSegment` cues into batches of **4 lines** with **1 line overlap** on each side (for pronoun/tense/gender continuity across cue boundaries).
  - Tag each line with explicit markers `[L0] ...`, `[L1] ...`, `[L2] ...`, `[L3] ...`.
  - **Alignment Verification:** After decoding, verify all `[L0..Lk]` indices exist verbatim. If any batch drops or merges a marker, automatically re-translate the mismatched cues **1-by-1 in isolated fallback mode** so timestamps NEVER shift or desync.
- **Same-Language Passthrough:** If a chunk's `detected_lang == target_lang`, copy the master text directly without wasting NLLB cycles.

## 2. Subtitle Ergonomics, Unicode & BiDi Safety (`qh-subtitle`)
- **Cue Segmentation (from Word Timestamps):**
  - Target max **42 display columns** per line (CJK/fullwidth = `2` columns; combining marks = `0` columns; grapheme clusters via `unicode-segmentation` so **Bengali/Devanagari conjuncts NEVER split mid-cluster**).
  - Max **2 lines per cue**, max **~17–20 CPS** (Characters Per Second), min cue duration `800 ms`, max cue duration `6,500 ms`, min gap between cues `40 ms` (prevent flicker).
- **Unicode, BiDi & Spaceless Wrapping:**
  - Normalize all output text to **UTF-8 NFC** (`unicode-normalization`). Strip `UTF-8 BOM` (`\uFEFF`) for all MKV-muxed blocks (`--bom` applies strictly to standalone `.srt` files).
  - For **RTL-dominant scripts** (`arb_Arab`, `urd_Arab`, `heb_Hebr`, `pes_Arab`): wrap with Unicode `RLI`/`PDI` isolates (`\u2067..\u2069`) and `LRI`/`PDI` for embedded LTR numbers/URLs (never apply blanket RTL isolates to LTR tracks), plus emit RTL-safe `.ass` alignment/encoding tags.
  - Apply `UAX #29` grapheme/punctuation spaceless line-breaking **strictly to spaceless scripts** (`CJK`, `Japanese`, `Thai`, `Lao`, `Khmer`, `Burmese`).
- **Output Formats (Non-Destructive by Default):**
  - Never overwrite existing subtitle files unless `--overwrite` is explicitly passed.
  1. `.srt` — SubRip UTF-8 (with optional BOM `--bom` for legacy Windows players).
  2. `.vtt` — WebVTT (`WEBVTT` header + `HH:MM:SS.mmm` cue timings).
  3. `.ass` — Advanced SubStation Alpha (clean readable sans/Unicode style, configurable font/size, bottom-center safe margins).
  4. `--dual` — Stacked bilingual mode (Target language on top / Original spoken language below, or vice versa, in `.srt`/`.vtt`/`.ass`).
  5. `.json` — Structured master + per-language telemetry (word timestamps, `detected_lang`, `lang_prob`, `no_speech_prob`, RTF).

## 3. Atomic WAL Crash-Resume Checkpointing (`qh-core`)
- **Job Key:** `BLAKE3(canonical_video_size + first_64KB + last_64KB + mtime + model_id + force_lang + target_langs)`.
- **WAL Format (`~/.cache/qhsub/jobs/<job_key>/wal.jsonl`):**
  - Append-only newline-delimited JSON records, written via `write + flush + sync_data`:
    - `{"kind":"vad_plan","segments":[...]}`
    - `{"kind":"asr_done","seg_id":14,"segment":{...}}`
    - `{"kind":"tr_done","lang":"ben_Beng","seg_id":14,"text":"..."}`
- **Resume Semantics:** On restart with the same video + settings, `qhsub` loads `wal.jsonl`, skips all `asr_done` and `tr_done` IDs, and resumes from the exact interrupted chunk. `--no-resume` forces a clean restart.
