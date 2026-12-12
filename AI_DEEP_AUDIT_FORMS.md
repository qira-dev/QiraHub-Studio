# QiraHub-Studio v0.1.0 — Independent Ultra-Maximum Deep Audit Forms (7 Forms · 100.0% Coverage)

> **How to Use (Zero Confusion, Zero Overwrite):**
> 1. Pick **ONE** Form block below and copy-paste **only that `text` block** into a fresh AI session (every block is 100% self-contained — no separate global rules to copy, and no subagents needed).
> 2. Each AI auditor creates **ONE single report file** inside `AUDIT/` using its own name: **`AUDIT/AUDIT_<AI_NAME>_v0.1.0.md`** (for example `AUDIT/AUDIT_CLAUDE_v0.1.0.md` or `AUDIT/AUDIT_CODEX_v0.1.0.md`).
> 3. As you feed Forms 1 through 7 one by one to that same AI, every form **strictly appends** its section to the end of that **same single file** — never overwriting earlier forms!
> 4. **Mathematically Verified Coverage:** All **100 production & test Rust files (34,884 LOC)** across all **10 workspace crates** (`qhs-core`, `qhs-asm-kernels`, `qhs-media`, `qhs-dsp-vad`, `qhs-asr`, `qhs-translate`, `qhs-subtitle`, `qhs-dub`, `qhs-mux`, `qhs-cli`) + all non-Rust build, CI/CD, specification (`AGENTS.md`, `plan/*.md`), documentation (`README.md`, `LICENSE`), and plugin manifests (`plugin/*`) — **0 missing, 0 duplicates**.
> 5. **Ultra-Maximum Deep 10-Lens Standard:** Enforces Lenses `(a)–(j)` spanning Crash/UTF-8/OOM Safety, Mathematical/DSP/Quantization/Timing Soundness, `core::arch::asm!` ABI & `unsafe` Isolation, Concurrency/Determinism/WAL Recovery, Zero-Alloc & Memory Budgets, Zero-C/Zero-FFmpeg Compliance, Cross-OS Parity, Anti-Hallucination & Guardrail Bypass, Dual-Engine Flow Wiring, and Container Byte-Level Standards Compliance.

---

## FORM 1 — Core Contracts, 202-Language Registry, Pure-Rust BLAKE3, Threading & Torn-Line-Safe WAL (`qhs-core`)
*Independent copy-paste prompt (11 files · 4,504 LOC)*

```text
ROLE: Principal Rust Systems, Compilers, DSP/Media, Formal Verification & Security Auditor.
REPO: /home/km-abdullah/Work_Project/QiraHub-Studio (v0.1.0, Rust Edition 2024, 10 workspace crates, 100% Pure Rust + core::arch::asm! hot kernels, Zero-FFmpeg core, 202 FLORES-200 languages, Dual-Engine sub|dub|both + 251-track MKV/co64-MP4 muxer).
AUDIT UNIT: FORM 1 — Core Contracts, 202-Language Registry, Pure-Rust BLAKE3, Threading & Torn-Line-Safe WAL (qhs-core)
MODE: READ-ONLY CODE AUDIT — You MAY run read-only inspection & verification commands (rg/grep, find, wc, git status/log/diff, CARGO_BUILD_JOBS=4 cargo check/clippy/test --locked). STRICTLY FORBIDDEN: modifying, editing, creating, deleting, renaming, git checkout/reset/clean, git commit/push on any repository file. The ONLY permitted file write is creating/appending your findings to AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md. DO NOT spawn subagents.

SINGLE-FILE APPEND-ONLY REPORT PROTOCOL (CRITICAL — ZERO OVERWRITE):
- Output file: `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` (replace <YOUR_AI_NAME> with your model name, e.g. CLAUDE, CODEX, GEMINI — use the EXACT SAME filename for Forms 1 through 7).
- Before writing, check if `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` already exists:
  1) Does NOT exist yet -> create it with `# QiraHub-Studio v0.1.0 Ultra-Maximum Deep Audit (<YOUR_AI_NAME>)` and write `## FORM 1 — Core Contracts, 202-Language Registry, Pure-Rust BLAKE3, Threading & Torn-Line-Safe WAL (qhs-core)`.
  2) Already exists from earlier forms -> read earlier headings to avoid duplicate findings, then STRICTLY APPEND `## FORM 1 — Core Contracts, 202-Language Registry, Pure-Rust BLAKE3, Threading & Torn-Line-Safe WAL (qhs-core)` at the VERY END of the file. NEVER overwrite, truncate, or modify any earlier Form's content!
  3) Already contains `## FORM 1` -> do NOT overwrite; append under `## FORM 1 — ... (Re-run)`.
  4) TOOL SAFETY: NEVER call full-file overwrite/Write on an existing `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` — use append (`>>`) or targeted end-of-file edit only, and verify earlier Form headings remain intact after writing.
- If you do not have file-write access, output the full `## FORM 1` section in chat.

MANDATORY ZERO-HALLUCINATION & ULTRA-MAXIMUM DEEP 10-LENS RULES:
1. Read EVERY assigned file below directly from line 1 to EOF before reporting. Never guess, skim, infer from comments, or emit generic advice.
2. Apply ALL 10 ULTRA-MAXIMUM DEEP LENSES to every function, branch, kernel, parser, and guardrail:
   (a) Panic/Crash/UTF-8 Char-Boundary/Integer Overflow/Stack-Overflow/OOM DoS on hostile, malformed, binary, or deeply nested media/text/GGUF inputs;
   (b) Mathematical, DSP, Quantization & Timing Soundness (Kaiser polyphase DC unity, Q8_0/Q4_0/Q4_K i32 bit-exactness, DTW monotonic bounds, 20Hz/80Hz HPF, pYIN F0, Joint-Stereo WSOLA [0.85x, 1.18x] & L/R > 0.99 COLA, EBU R128 -16.0±1.0 LUFS & 4x Catmull-Rom -1.0 dBTP, TimecodeScale=100_000ns i16 Cluster guard);
   (c) `unsafe` & `core::arch::asm!` ABI Soundness (`unsafe` strictly isolated to `qhs-asm-kernels`; verify `#![forbid(unsafe_code)]` elsewhere, exact register clobbers `out("ymm*")`/`lateout(...)`, SysV vs Windows x64 ABI, AArch64 NEON, tail alignment);
   (d) Concurrency, Determinism (`1T==NT`), Torn-Line-Safe WAL Crash-Recovery (`{sub,dub}/wal.jsonl`), `0-FD` RAM Cues & MCP `<= 50 ms` Control-Plane Isolation;
   (e) Algorithmic Complexity (`O(N)` streaming), Zero Inner-Loop Heap Allocations (`WsolaScratch`) & Memory Budgets (`sub <= 4.5 GiB`, media heap `<= 64 MiB`, `qhs-mux <= 2.0 GiB` at 250+ tracks);
   (f) Silent Errors (`let _ =`), Dead Logic, Zero-C/Zero-FFmpeg Compliance (`0` C/C++ or `*-sys` crates) & Spec/Catalog Desync (`AGENTS.md`, `plan/00..08`, `202` NLLB languages);
   (g) Cross-OS Parity (Linux `x86_64`/`aarch64`/`musl`, macOS Apple Silicon, Windows `x86_64` 16 MiB stack, CRLF, XDG/APPDATA paths, non-destructive output guards);
   (h) Anti-Hallucination, QualityCritic & Guardrail Bypass Audit (5-layer Whisper hallucination gates, QualityCritic LID/source-leakage/cosine>=0.72/-0.1 dBFS, breath-noise sidechain guard, `output_path != input_path`, MCP Bearer+Origin DNS-rebinding guard);
   (i) End-to-End Dual-Engine Flow & Wiring Verification (`sub` Zero-GPU vs `dub` Hardware-Agnostic vs `both` convergence at `qhs-mux`, 1x `CanonicalPlate` -> N-lang fan-out, `<= 500 ms` `qhs probe`);
   (j) Container Byte-Level & Codec Standards Compliance (`oxideav-mkv` 2-byte VINT TrackNumber>=127, `BlockGroup`+`BlockDuration`, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate`, `OpusHead` pre-skip=312/`CodecDelay`/`SeekPreRoll`, Fast-Start `co64` MP4 `moov`-before-`mdat`, `symphonia` decode parity).
3. STRICT PROOF-OR-REJECT STANDARD: Every finding MUST include: Severity (P0|P1|P2|P3), exact `file:line` + symbol, exact root cause, minimal concrete repro/payload, blast radius, and surgical fix. Zero speculative or stylistic nitpicks.
4. End your section with: (1) Severity Summary (P0/P1/P2/P3); (2) Adversarial Edge-Case Tests Attempted (list concrete edge cases/inputs you tested and whether they failed or were blocked); (3) Per-File Verdict Table (every assigned file, exact line count, `FINDINGS: N` or `CLEAN — verified line-by-line across lenses a–j`).

EXACT FILES TO READ IN FULL (11 files · 4,504 LOC):
- crates/qhs-core/src/lib.rs (75 lines)
- crates/qhs-core/src/contracts.rs (157 lines)
- crates/qhs-core/src/error.rs (283 lines)
- crates/qhs-core/src/profile.rs (116 lines)
- crates/qhs-core/src/blake3.rs (543 lines)
- crates/qhs-core/src/job.rs (409 lines)
- crates/qhs-core/src/paths.rs (299 lines)
- crates/qhs-core/src/threading.rs (198 lines)
- crates/qhs-core/src/wal.rs (791 lines)
- crates/qhs-core/src/lang/mod.rs (752 lines)
- crates/qhs-core/src/lang/table.rs (881 lines)

ULTRA-MAXIMUM DEEP AUDIT CHECKLIST (apply strictly to the EXACT FILES listed above):
1. `lib.rs` & `contracts.rs`: Verify `#![forbid(unsafe_code)]`, `SpeechSegment`/`MasterSegment`/`WordSpan` invariants, non-finite float guards, and serialization stability.
2. `blake3.rs` & `job.rs`: Mathematically verify pure-Rust `BLAKE3` compression/keyed/XOF against official test vectors; audit `JobKey` hashing (file head+tail+size+mtime, `EngineProfile`, `force_lang`, `audio_track`, sorted target langs set) for collisions or missing config fields.
3. `wal.rs`: Audit `WalWriter` exclusive `try_lock`, torn-line truncation (`complete_records_len`), `sync_data` + parent directory `sync_all`, NaN/Inf rejection in `check()`, and `WalState` deterministic replay (`VadPlan`, `AsrDone`, `TrDone`) + `{sub,dub}/wal.jsonl` isolation.
4. `paths.rs` & `threading.rs`: Audit Linux/macOS/Windows XDG/`APPDATA`/`LOCALAPPDATA` resolution, relative-env rejection, `CorePool` panic propagation (`catch_unwind`/worker error ordering), and zero deadlocks.
5. `lang/mod.rs` & `lang/table.rs`: Verify all 202 FLORES-200 tags, sorted uniqueness, ISO-639-1/2/3 disambiguation, RTL detection, and script metadata.
```

---

## FORM 2 — Pure-Rust `core::arch::asm!` SIMD Kernels, Quantized GEMM & Runtime CPUID Dispatch (`qhs-asm-kernels`)
*Independent copy-paste prompt (8 files · 2,742 LOC)*

```text
ROLE: Principal Rust Systems, Compilers, DSP/Media, Formal Verification & Security Auditor.
REPO: /home/km-abdullah/Work_Project/QiraHub-Studio (v0.1.0, Rust Edition 2024, 10 workspace crates, 100% Pure Rust + core::arch::asm! hot kernels, Zero-FFmpeg core, 202 FLORES-200 languages, Dual-Engine sub|dub|both + 251-track MKV/co64-MP4 muxer).
AUDIT UNIT: FORM 2 — Pure-Rust core::arch::asm! SIMD Kernels, Quantized GEMM & Runtime CPUID Dispatch (qhs-asm-kernels)
MODE: READ-ONLY CODE AUDIT — You MAY run read-only inspection & verification commands (rg/grep, find, wc, git status/log/diff, CARGO_BUILD_JOBS=4 cargo check/clippy/test --locked). STRICTLY FORBIDDEN: modifying, editing, creating, deleting, renaming, git checkout/reset/clean, git commit/push on any repository file. The ONLY permitted file write is creating/appending your findings to AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md. DO NOT spawn subagents.

SINGLE-FILE APPEND-ONLY REPORT PROTOCOL (CRITICAL — ZERO OVERWRITE):
- Output file: `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` (replace <YOUR_AI_NAME> with your model name, e.g. CLAUDE, CODEX, GEMINI — use the EXACT SAME filename for Forms 1 through 7).
- Before writing, check if `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` already exists:
  1) Does NOT exist yet -> create it with `# QiraHub-Studio v0.1.0 Ultra-Maximum Deep Audit (<YOUR_AI_NAME>)` and write `## FORM 2 — Pure-Rust core::arch::asm! SIMD Kernels, Quantized GEMM & Runtime CPUID Dispatch (qhs-asm-kernels)`.
  2) Already exists from earlier forms -> read earlier headings to avoid duplicate findings, then STRICTLY APPEND `## FORM 2 — ...` at the VERY END of the file. NEVER overwrite, truncate, or modify any earlier Form's content!
  3) Already contains `## FORM 2` -> do NOT overwrite; append under `## FORM 2 — ... (Re-run)`.
  4) TOOL SAFETY: NEVER call full-file overwrite/Write on an existing `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` — use append (`>>`) or targeted end-of-file edit only, and verify earlier Form headings remain intact after writing.
- If you do not have file-write access, output the full `## FORM 2` section in chat.

MANDATORY ZERO-HALLUCINATION & ULTRA-MAXIMUM DEEP 10-LENS RULES:
1. Read EVERY assigned file below directly from line 1 to EOF before reporting. Never guess, skim, infer from comments, or emit generic advice.
2. Apply ALL 10 ULTRA-MAXIMUM DEEP LENSES to every function, branch, kernel, parser, and guardrail:
   (a) Panic/Crash/UTF-8 Char-Boundary/Integer Overflow/Stack-Overflow/OOM DoS on hostile, malformed, binary, or deeply nested media/text/GGUF inputs;
   (b) Mathematical, DSP, Quantization & Timing Soundness (Kaiser polyphase DC unity, Q8_0/Q4_0/Q4_K i32 bit-exactness, DTW monotonic bounds, 20Hz/80Hz HPF, pYIN F0, Joint-Stereo WSOLA [0.85x, 1.18x] & L/R > 0.99 COLA, EBU R128 -16.0±1.0 LUFS & 4x Catmull-Rom -1.0 dBTP, TimecodeScale=100_000ns i16 Cluster guard);
   (c) `unsafe` & `core::arch::asm!` ABI Soundness (`unsafe` strictly isolated to `qhs-asm-kernels`; verify `#![forbid(unsafe_code)]` elsewhere, exact register clobbers `out("ymm*")`/`lateout(...)`, SysV vs Windows x64 ABI, AArch64 NEON, tail alignment);
   (d) Concurrency, Determinism (`1T==NT`), Torn-Line-Safe WAL Crash-Recovery (`{sub,dub}/wal.jsonl`), `0-FD` RAM Cues & MCP `<= 50 ms` Control-Plane Isolation;
   (e) Algorithmic Complexity (`O(N)` streaming), Zero Inner-Loop Heap Allocations (`WsolaScratch`) & Memory Budgets (`sub <= 4.5 GiB`, media heap `<= 64 MiB`, `qhs-mux <= 2.0 GiB` at 250+ tracks);
   (f) Silent Errors (`let _ =`), Dead Logic, Zero-C/Zero-FFmpeg Compliance (`0` C/C++ or `*-sys` crates) & Spec/Catalog Desync (`AGENTS.md`, `plan/00..08`, `202` NLLB languages);
   (g) Cross-OS Parity (Linux `x86_64`/`aarch64`/`musl`, macOS Apple Silicon, Windows `x86_64` 16 MiB stack, CRLF, XDG/APPDATA paths, non-destructive output guards);
   (h) Anti-Hallucination, QualityCritic & Guardrail Bypass Audit (5-layer Whisper hallucination gates, QualityCritic LID/source-leakage/cosine>=0.72/-0.1 dBFS, breath-noise sidechain guard, `output_path != input_path`, MCP Bearer+Origin DNS-rebinding guard);
   (i) End-to-End Dual-Engine Flow & Wiring Verification (`sub` Zero-GPU vs `dub` Hardware-Agnostic vs `both` convergence at `qhs-mux`, 1x `CanonicalPlate` -> N-lang fan-out, `<= 500 ms` `qhs probe`);
   (j) Container Byte-Level & Codec Standards Compliance (`oxideav-mkv` 2-byte VINT TrackNumber>=127, `BlockGroup`+`BlockDuration`, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate`, `OpusHead` pre-skip=312/`CodecDelay`/`SeekPreRoll`, Fast-Start `co64` MP4 `moov`-before-`mdat`, `symphonia` decode parity).
3. STRICT PROOF-OR-REJECT STANDARD: Every finding MUST include: Severity (P0|P1|P2|P3), exact `file:line` + symbol, exact root cause, minimal concrete repro/payload, blast radius, and surgical fix. Zero speculative or stylistic nitpicks.
4. End your section with: (1) Severity Summary (P0/P1/P2/P3); (2) Adversarial Edge-Case Tests Attempted (list concrete edge cases/inputs you tested and whether they failed or were blocked); (3) Per-File Verdict Table (every assigned file, exact line count, `FINDINGS: N` or `CLEAN — verified line-by-line across lenses a–j`).

EXACT FILES TO READ IN FULL (8 files · 2,742 LOC):
- crates/qhs-asm-kernels/src/lib.rs (223 lines)
- crates/qhs-asm-kernels/src/dispatch.rs (174 lines)
- crates/qhs-asm-kernels/src/quants.rs (395 lines)
- crates/qhs-asm-kernels/src/scalar.rs (230 lines)
- crates/qhs-asm-kernels/src/mel.rs (251 lines)
- crates/qhs-asm-kernels/src/x86_64.rs (643 lines)
- crates/qhs-asm-kernels/src/aarch64.rs (278 lines)
- crates/qhs-asm-kernels/tests/parity.rs (548 lines)

ULTRA-MAXIMUM DEEP AUDIT CHECKLIST (apply strictly to the EXACT FILES listed above):
1. `x86_64.rs` & `aarch64.rs` (**CRITICAL `core::arch::asm!` AUDIT**):
   - Line-by-line check EVERY `asm!` block for missing `out("ymm*")`/`out("v*")`/`lateout(...)` clobbers, `xmm` vs `ymm` partial clobbers, SysV vs Windows x64 ABI safety, `options(nostack)` validity, pointer over-reads past slice end, `vzeroupper` transitions, and `#[target_feature(...)]` preconditions.
2. `quants.rs`: Verify `BlockQ8_0` (`34 B`), `BlockQ4_0` (`18 B`), `BlockQ4_K` (`144 B`) `#[repr(C, packed)]` / layout parity with GGUF, `f16_to_f32` IEEE-754 subnormals/NaN/Inf, `get_scale_min_k4` bit-unpacking, and `quantize_row_q8_0` rounding/saturation.
3. `dispatch.rs`, `scalar.rs`, `mel.rs`, `lib.rs`, `parity.rs`:
   - Audit CPUID/XGETBV detection (`AVX-512` vs `AVX2+FMA+F16C` vs `NEON` vs `Scalar`), `OnceLock` thread safety, `softmax_inplace` overflow/all-`-Inf` handling, `rmsnorm`/`layernorm` zero-length/variance guards, `512`-pt FFT & sparse Mel projection bounds, and parity test coverage across misaligned lengths (`1, 7, 31, 33, 255`).
```

---

## FORM 3 — Zero-FFmpeg Pure-Rust Dual-Tap Demuxer, BMFF `elst`, Timeline & Polyphase Kaiser Resampler (`qhs-media`)
*Independent copy-paste prompt (10 files · 5,422 LOC)*

```text
ROLE: Principal Rust Systems, Compilers, DSP/Media, Formal Verification & Security Auditor.
REPO: /home/km-abdullah/Work_Project/QiraHub-Studio (v0.1.0, Rust Edition 2024, 10 workspace crates, 100% Pure Rust + core::arch::asm! hot kernels, Zero-FFmpeg core, 202 FLORES-200 languages, Dual-Engine sub|dub|both + 251-track MKV/co64-MP4 muxer).
AUDIT UNIT: FORM 3 — Zero-FFmpeg Pure-Rust Dual-Tap Demuxer, BMFF elst, Timeline & Polyphase Kaiser Resampler (qhs-media)
MODE: READ-ONLY CODE AUDIT — You MAY run read-only inspection & verification commands (rg/grep, find, wc, git status/log/diff, CARGO_BUILD_JOBS=4 cargo check/clippy/test --locked). STRICTLY FORBIDDEN: modifying, editing, creating, deleting, renaming, git checkout/reset/clean, git commit/push on any repository file. The ONLY permitted file write is creating/appending your findings to AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md. DO NOT spawn subagents.

SINGLE-FILE APPEND-ONLY REPORT PROTOCOL (CRITICAL — ZERO OVERWRITE):
- Output file: `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` (replace <YOUR_AI_NAME> with your model name, e.g. CLAUDE, CODEX, GEMINI — use the EXACT SAME filename for Forms 1 through 7).
- Before writing, check if `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` already exists:
  1) Does NOT exist yet -> create it with `# QiraHub-Studio v0.1.0 Ultra-Maximum Deep Audit (<YOUR_AI_NAME>)` and write `## FORM 3 — Zero-FFmpeg Pure-Rust Dual-Tap Demuxer, BMFF elst, Timeline & Polyphase Kaiser Resampler (qhs-media)`.
  2) Already exists from earlier forms -> read earlier headings to avoid duplicate findings, then STRICTLY APPEND `## FORM 3 — ...` at the VERY END of the file. NEVER overwrite, truncate, or modify any earlier Form's content!
  3) Already contains `## FORM 3` -> do NOT overwrite; append under `## FORM 3 — ... (Re-run)`.
  4) TOOL SAFETY: NEVER call full-file overwrite/Write on an existing `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` — use append (`>>`) or targeted end-of-file edit only, and verify earlier Form headings remain intact after writing.
- If you do not have file-write access, output the full `## FORM 3` section in chat.

MANDATORY ZERO-HALLUCINATION & ULTRA-MAXIMUM DEEP 10-LENS RULES:
1. Read EVERY assigned file below directly from line 1 to EOF before reporting. Never guess, skim, infer from comments, or emit generic advice.
2. Apply ALL 10 ULTRA-MAXIMUM DEEP LENSES to every function, branch, kernel, parser, and guardrail:
   (a) Panic/Crash/UTF-8 Char-Boundary/Integer Overflow/Stack-Overflow/OOM DoS on hostile, malformed, binary, or deeply nested media/text/GGUF inputs;
   (b) Mathematical, DSP, Quantization & Timing Soundness (Kaiser polyphase DC unity, Q8_0/Q4_0/Q4_K i32 bit-exactness, DTW monotonic bounds, 20Hz/80Hz HPF, pYIN F0, Joint-Stereo WSOLA [0.85x, 1.18x] & L/R > 0.99 COLA, EBU R128 -16.0±1.0 LUFS & 4x Catmull-Rom -1.0 dBTP, TimecodeScale=100_000ns i16 Cluster guard);
   (c) `unsafe` & `core::arch::asm!` ABI Soundness (`unsafe` strictly isolated to `qhs-asm-kernels`; verify `#![forbid(unsafe_code)]` elsewhere, exact register clobbers `out("ymm*")`/`lateout(...)`, SysV vs Windows x64 ABI, AArch64 NEON, tail alignment);
   (d) Concurrency, Determinism (`1T==NT`), Torn-Line-Safe WAL Crash-Recovery (`{sub,dub}/wal.jsonl`), `0-FD` RAM Cues & MCP `<= 50 ms` Control-Plane Isolation;
   (e) Algorithmic Complexity (`O(N)` streaming), Zero Inner-Loop Heap Allocations (`WsolaScratch`) & Memory Budgets (`sub <= 4.5 GiB`, media heap `<= 64 MiB`, `qhs-mux <= 2.0 GiB` at 250+ tracks);
   (f) Silent Errors (`let _ =`), Dead Logic, Zero-C/Zero-FFmpeg Compliance (`0` C/C++ or `*-sys` crates) & Spec/Catalog Desync (`AGENTS.md`, `plan/00..08`, `202` NLLB languages);
   (g) Cross-OS Parity (Linux `x86_64`/`aarch64`/`musl`, macOS Apple Silicon, Windows `x86_64` 16 MiB stack, CRLF, XDG/APPDATA paths, non-destructive output guards);
   (h) Anti-Hallucination, QualityCritic & Guardrail Bypass Audit (5-layer Whisper hallucination gates, QualityCritic LID/source-leakage/cosine>=0.72/-0.1 dBFS, breath-noise sidechain guard, `output_path != input_path`, MCP Bearer+Origin DNS-rebinding guard);
   (i) End-to-End Dual-Engine Flow & Wiring Verification (`sub` Zero-GPU vs `dub` Hardware-Agnostic vs `both` convergence at `qhs-mux`, 1x `CanonicalPlate` -> N-lang fan-out, `<= 500 ms` `qhs probe`);
   (j) Container Byte-Level & Codec Standards Compliance (`oxideav-mkv` 2-byte VINT TrackNumber>=127, `BlockGroup`+`BlockDuration`, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate`, `OpusHead` pre-skip=312/`CodecDelay`/`SeekPreRoll`, Fast-Start `co64` MP4 `moov`-before-`mdat`, `symphonia` decode parity).
3. STRICT PROOF-OR-REJECT STANDARD: Every finding MUST include: Severity (P0|P1|P2|P3), exact `file:line` + symbol, exact root cause, minimal concrete repro/payload, blast radius, and surgical fix. Zero speculative or stylistic nitpicks.
4. End your section with: (1) Severity Summary (P0/P1/P2/P3); (2) Adversarial Edge-Case Tests Attempted (list concrete edge cases/inputs you tested and whether they failed or were blocked); (3) Per-File Verdict Table (every assigned file, exact line count, `FINDINGS: N` or `CLEAN — verified line-by-line across lenses a–j`).

EXACT FILES TO READ IN FULL (10 files · 5,422 LOC):
- crates/qhs-media/src/lib.rs (32 lines)
- crates/qhs-media/src/bmff.rs (924 lines)
- crates/qhs-media/src/decode.rs (1,506 lines)
- crates/qhs-media/src/resampler.rs (857 lines)
- crates/qhs-media/src/timeline.rs (270 lines)
- crates/qhs-media/src/ffmpeg.rs (352 lines)
- crates/qhs-media/examples/bench_extract.rs (82 lines)
- crates/qhs-media/tests/common/mod.rs (297 lines)
- crates/qhs-media/tests/extract.rs (939 lines)
- crates/qhs-media/tests/peak_heap.rs (163 lines)

ULTRA-MAXIMUM DEEP AUDIT CHECKLIST (apply strictly to the EXACT FILES listed above):
1. `bmff.rs`: Audit recursive MP4/ISO-BMFF box parser for infinite loops on `size == 0` / `size == 1` (`largesize`), integer overflow in box offsets, nested box depth DoS, `elst` version 0/1 signed `media_time`, priming delay, and DRM detection (`sinf`/`schm`/`encv`/`enca`).
2. `decode.rs`: Audit Dual-Tap (`16 kHz` Mono + `48 kHz` Stereo) streaming, `symphonia` + `symphonia-opus` packet loop, multi-channel downmix, `.part` atomic `fsync` + `rename` sink, `<= 64 MiB` peak heap, and zero-video-frame-decode guarantees.
3. `resampler.rs` & `timeline.rs`: Verify `> 384 kHz` + `MAX_COEFF_ELEMS` OOM guard, Kaiser `beta = 9.0` unity DC gain across every polyphase branch, packet-boundary invariance, negative/overlapping PTS trimming, and codec-delay trimming.
4. `ffmpeg.rs` & tests: Verify fallback is strictly opt-in / error-guided (never invoked on standard Symphonia-supported codecs), command argument safety, and non-tautological `extract.rs` & `peak_heap.rs` assertions.
```

---

## FORM 4 — Audio Conditioning, Dual-Signal VAD, `28s` Valley Splitter, Prosody & Joint-Stereo `WSOLA` (`qhs-dsp-vad`)
*Independent copy-paste prompt (11 files · 5,004 LOC)*

```text
ROLE: Principal Rust Systems, Compilers, DSP/Media, Formal Verification & Security Auditor.
REPO: /home/km-abdullah/Work_Project/QiraHub-Studio (v0.1.0, Rust Edition 2024, 10 workspace crates, 100% Pure Rust + core::arch::asm! hot kernels, Zero-FFmpeg core, 202 FLORES-200 languages, Dual-Engine sub|dub|both + 251-track MKV/co64-MP4 muxer).
AUDIT UNIT: FORM 4 — Audio Conditioning, Dual-Signal VAD, 28s Valley Splitter, Prosody & Joint-Stereo WSOLA (qhs-dsp-vad)
MODE: READ-ONLY CODE AUDIT — You MAY run read-only inspection & verification commands (rg/grep, find, wc, git status/log/diff, CARGO_BUILD_JOBS=4 cargo check/clippy/test --locked). STRICTLY FORBIDDEN: modifying, editing, creating, deleting, renaming, git checkout/reset/clean, git commit/push on any repository file. The ONLY permitted file write is creating/appending your findings to AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md. DO NOT spawn subagents.

SINGLE-FILE APPEND-ONLY REPORT PROTOCOL (CRITICAL — ZERO OVERWRITE):
- Output file: `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` (replace <YOUR_AI_NAME> with your model name, e.g. CLAUDE, CODEX, GEMINI — use the EXACT SAME filename for Forms 1 through 7).
- Before writing, check if `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` already exists:
  1) Does NOT exist yet -> create it with `# QiraHub-Studio v0.1.0 Ultra-Maximum Deep Audit (<YOUR_AI_NAME>)` and write `## FORM 4 — Audio Conditioning, Dual-Signal VAD, 28s Valley Splitter, Prosody & Joint-Stereo WSOLA (qhs-dsp-vad)`.
  2) Already exists from earlier forms -> read earlier headings to avoid duplicate findings, then STRICTLY APPEND `## FORM 4 — ...` at the VERY END of the file. NEVER overwrite, truncate, or modify any earlier Form's content!
  3) Already contains `## FORM 4` -> do NOT overwrite; append under `## FORM 4 — ... (Re-run)`.
  4) TOOL SAFETY: NEVER call full-file overwrite/Write on an existing `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` — use append (`>>`) or targeted end-of-file edit only, and verify earlier Form headings remain intact after writing.
- If you do not have file-write access, output the full `## FORM 4` section in chat.

MANDATORY ZERO-HALLUCINATION & ULTRA-MAXIMUM DEEP 10-LENS RULES:
1. Read EVERY assigned file below directly from line 1 to EOF before reporting. Never guess, skim, infer from comments, or emit generic advice.
2. Apply ALL 10 ULTRA-MAXIMUM DEEP LENSES to every function, branch, kernel, parser, and guardrail:
   (a) Panic/Crash/UTF-8 Char-Boundary/Integer Overflow/Stack-Overflow/OOM DoS on hostile, malformed, binary, or deeply nested media/text/GGUF inputs;
   (b) Mathematical, DSP, Quantization & Timing Soundness (Kaiser polyphase DC unity, Q8_0/Q4_0/Q4_K i32 bit-exactness, DTW monotonic bounds, 20Hz/80Hz HPF, pYIN F0, Joint-Stereo WSOLA [0.85x, 1.18x] & L/R > 0.99 COLA, EBU R128 -16.0±1.0 LUFS & 4x Catmull-Rom -1.0 dBTP, TimecodeScale=100_000ns i16 Cluster guard);
   (c) `unsafe` & `core::arch::asm!` ABI Soundness (`unsafe` strictly isolated to `qhs-asm-kernels`; verify `#![forbid(unsafe_code)]` elsewhere, exact register clobbers `out("ymm*")`/`lateout(...)`, SysV vs Windows x64 ABI, AArch64 NEON, tail alignment);
   (d) Concurrency, Determinism (`1T==NT`), Torn-Line-Safe WAL Crash-Recovery (`{sub,dub}/wal.jsonl`), `0-FD` RAM Cues & MCP `<= 50 ms` Control-Plane Isolation;
   (e) Algorithmic Complexity (`O(N)` streaming), Zero Inner-Loop Heap Allocations (`WsolaScratch`) & Memory Budgets (`sub <= 4.5 GiB`, media heap `<= 64 MiB`, `qhs-mux <= 2.0 GiB` at 250+ tracks);
   (f) Silent Errors (`let _ =`), Dead Logic, Zero-C/Zero-FFmpeg Compliance (`0` C/C++ or `*-sys` crates) & Spec/Catalog Desync (`AGENTS.md`, `plan/00..08`, `202` NLLB languages);
   (g) Cross-OS Parity (Linux `x86_64`/`aarch64`/`musl`, macOS Apple Silicon, Windows `x86_64` 16 MiB stack, CRLF, XDG/APPDATA paths, non-destructive output guards);
   (h) Anti-Hallucination, QualityCritic & Guardrail Bypass Audit (5-layer Whisper hallucination gates, QualityCritic LID/source-leakage/cosine>=0.72/-0.1 dBFS, breath-noise sidechain guard, `output_path != input_path`, MCP Bearer+Origin DNS-rebinding guard);
   (i) End-to-End Dual-Engine Flow & Wiring Verification (`sub` Zero-GPU vs `dub` Hardware-Agnostic vs `both` convergence at `qhs-mux`, 1x `CanonicalPlate` -> N-lang fan-out, `<= 500 ms` `qhs probe`);
   (j) Container Byte-Level & Codec Standards Compliance (`oxideav-mkv` 2-byte VINT TrackNumber>=127, `BlockGroup`+`BlockDuration`, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate`, `OpusHead` pre-skip=312/`CodecDelay`/`SeekPreRoll`, Fast-Start `co64` MP4 `moov`-before-`mdat`, `symphonia` decode parity).
3. STRICT PROOF-OR-REJECT STANDARD: Every finding MUST include: Severity (P0|P1|P2|P3), exact `file:line` + symbol, exact root cause, minimal concrete repro/payload, blast radius, and surgical fix. Zero speculative or stylistic nitpicks.
4. End your section with: (1) Severity Summary (P0/P1/P2/P3); (2) Adversarial Edge-Case Tests Attempted (list concrete edge cases/inputs you tested and whether they failed or were blocked); (3) Per-File Verdict Table (every assigned file, exact line count, `FINDINGS: N` or `CLEAN — verified line-by-line across lenses a–j`).

EXACT FILES TO READ IN FULL (11 files · 5,004 LOC):
- crates/qhs-dsp-vad/src/lib.rs (33 lines)
- crates/qhs-dsp-vad/src/filter.rs (671 lines)
- crates/qhs-dsp-vad/src/vad.rs (560 lines)
- crates/qhs-dsp-vad/src/plan.rs (1,016 lines)
- crates/qhs-dsp-vad/src/prosody.rs (300 lines)
- crates/qhs-dsp-vad/src/wsola.rs (378 lines)
- crates/qhs-dsp-vad/tests/common/mod.rs (637 lines)
- crates/qhs-dsp-vad/tests/common/long_fixture.rs (313 lines)
- crates/qhs-dsp-vad/tests/long_stream.rs (531 lines)
- crates/qhs-dsp-vad/tests/split_accuracy.rs (429 lines)
- crates/qhs-dsp-vad/tests/wal_plan.rs (136 lines)

ULTRA-MAXIMUM DEEP AUDIT CHECKLIST (apply strictly to the EXACT FILES listed above):
1. `filter.rs`: Verify 80 Hz 2nd-order Butterworth HPF biquad coefficients, RMS AGC attack/release stability, lookahead limiter ceiling, and NaN/Inf/denormal immunity.
2. `vad.rs` & `plan.rs`: Audit 1.5s noise-floor tracking, +8 dB energy / +2 dB harmonicity triggers, 3-of-5 majority vote, `< 400 ms` gap merge, `< 100 ms` burst drop, `200/300 ms` padding, `20–28 s` valley splitting, and chunk-boundary invariance.
3. `prosody.rs`: Verify 20 Hz HPF DC blocker, `100 ms` LUFS, YIN `F0` CMND division-by-zero guards, crest factor, speech rate (`sps`), `RT60` estimate, and `flush_subnormals`.
4. `wsola.rs`: Audit Joint-Stereo mono-summed cross-correlation lag (`L/R > 0.99`), `COLA` Hanning normalization, `< 120 ms` bypass, `[0.85x, 1.18x]` hard clamp after `<= 50%` trailing gap borrow, `WsolaScratch` zero inner-loop heap allocations, and `target_samples ± 1` accuracy.
```

---

## FORM 5 — Engine 1 (`sub` Zero-GPU): GGUF Whisper ASR + DTW + Guards, NLLB-200 Translation & 0-FD Unicode/BiDi Subtitles (`qhs-asr`, `qhs-translate`, `qhs-subtitle`)
*Independent copy-paste prompt (23 files · 5,878 LOC)*

```text
ROLE: Principal Rust Systems, Compilers, DSP/Media, Formal Verification & Security Auditor.
REPO: /home/km-abdullah/Work_Project/QiraHub-Studio (v0.1.0, Rust Edition 2024, 10 workspace crates, 100% Pure Rust + core::arch::asm! hot kernels, Zero-FFmpeg core, 202 FLORES-200 languages, Dual-Engine sub|dub|both + 251-track MKV/co64-MP4 muxer).
AUDIT UNIT: FORM 5 — Engine 1 (sub Zero-GPU): GGUF Whisper ASR + DTW + Guards, NLLB-200 Translation & 0-FD Unicode/BiDi Subtitles (qhs-asr, qhs-translate, qhs-subtitle)
MODE: READ-ONLY CODE AUDIT — You MAY run read-only inspection & verification commands (rg/grep, find, wc, git status/log/diff, CARGO_BUILD_JOBS=4 cargo check/clippy/test --locked). STRICTLY FORBIDDEN: modifying, editing, creating, deleting, renaming, git checkout/reset/clean, git commit/push on any repository file. The ONLY permitted file write is creating/appending your findings to AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md. DO NOT spawn subagents.

SINGLE-FILE APPEND-ONLY REPORT PROTOCOL (CRITICAL — ZERO OVERWRITE):
- Output file: `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` (replace <YOUR_AI_NAME> with your model name, e.g. CLAUDE, CODEX, GEMINI — use the EXACT SAME filename for Forms 1 through 7).
- Before writing, check if `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` already exists:
  1) Does NOT exist yet -> create it with `# QiraHub-Studio v0.1.0 Ultra-Maximum Deep Audit (<YOUR_AI_NAME>)` and write `## FORM 5 — Engine 1 (sub Zero-GPU): GGUF Whisper ASR + DTW + Guards, NLLB-200 Translation & 0-FD Unicode/BiDi Subtitles`.
  2) Already exists from earlier forms -> read earlier headings to avoid duplicate findings, then STRICTLY APPEND `## FORM 5 — ...` at the VERY END of the file. NEVER overwrite, truncate, or modify any earlier Form's content!
  3) Already contains `## FORM 5` -> do NOT overwrite; append under `## FORM 5 — ... (Re-run)`.
  4) TOOL SAFETY: NEVER call full-file overwrite/Write on an existing `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` — use append (`>>`) or targeted end-of-file edit only, and verify earlier Form headings remain intact after writing.
- If you do not have file-write access, output the full `## FORM 5` section in chat.

MANDATORY ZERO-HALLUCINATION & ULTRA-MAXIMUM DEEP 10-LENS RULES:
1. Read EVERY assigned file below directly from line 1 to EOF before reporting. Never guess, skim, infer from comments, or emit generic advice.
2. Apply ALL 10 ULTRA-MAXIMUM DEEP LENSES to every function, branch, kernel, parser, and guardrail:
   (a) Panic/Crash/UTF-8 Char-Boundary/Integer Overflow/Stack-Overflow/OOM DoS on hostile, malformed, binary, or deeply nested media/text/GGUF inputs;
   (b) Mathematical, DSP, Quantization & Timing Soundness (Kaiser polyphase DC unity, Q8_0/Q4_0/Q4_K i32 bit-exactness, DTW monotonic bounds, 20Hz/80Hz HPF, pYIN F0, Joint-Stereo WSOLA [0.85x, 1.18x] & L/R > 0.99 COLA, EBU R128 -16.0±1.0 LUFS & 4x Catmull-Rom -1.0 dBTP, TimecodeScale=100_000ns i16 Cluster guard);
   (c) `unsafe` & `core::arch::asm!` ABI Soundness (`unsafe` strictly isolated to `qhs-asm-kernels`; verify `#![forbid(unsafe_code)]` elsewhere, exact register clobbers `out("ymm*")`/`lateout(...)`, SysV vs Windows x64 ABI, AArch64 NEON, tail alignment);
   (d) Concurrency, Determinism (`1T==NT`), Torn-Line-Safe WAL Crash-Recovery (`{sub,dub}/wal.jsonl`), `0-FD` RAM Cues & MCP `<= 50 ms` Control-Plane Isolation;
   (e) Algorithmic Complexity (`O(N)` streaming), Zero Inner-Loop Heap Allocations (`WsolaScratch`) & Memory Budgets (`sub <= 4.5 GiB`, media heap `<= 64 MiB`, `qhs-mux <= 2.0 GiB` at 250+ tracks);
   (f) Silent Errors (`let _ =`), Dead Logic, Zero-C/Zero-FFmpeg Compliance (`0` C/C++ or `*-sys` crates) & Spec/Catalog Desync (`AGENTS.md`, `plan/00..08`, `202` NLLB languages);
   (g) Cross-OS Parity (Linux `x86_64`/`aarch64`/`musl`, macOS Apple Silicon, Windows `x86_64` 16 MiB stack, CRLF, XDG/APPDATA paths, non-destructive output guards);
   (h) Anti-Hallucination, QualityCritic & Guardrail Bypass Audit (5-layer Whisper hallucination gates, QualityCritic LID/source-leakage/cosine>=0.72/-0.1 dBFS, breath-noise sidechain guard, `output_path != input_path`, MCP Bearer+Origin DNS-rebinding guard);
   (i) End-to-End Dual-Engine Flow & Wiring Verification (`sub` Zero-GPU vs `dub` Hardware-Agnostic vs `both` convergence at `qhs-mux`, 1x `CanonicalPlate` -> N-lang fan-out, `<= 500 ms` `qhs probe`);
   (j) Container Byte-Level & Codec Standards Compliance (`oxideav-mkv` 2-byte VINT TrackNumber>=127, `BlockGroup`+`BlockDuration`, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate`, `OpusHead` pre-skip=312/`CodecDelay`/`SeekPreRoll`, Fast-Start `co64` MP4 `moov`-before-`mdat`, `symphonia` decode parity).
3. STRICT PROOF-OR-REJECT STANDARD: Every finding MUST include: Severity (P0|P1|P2|P3), exact `file:line` + symbol, exact root cause, minimal concrete repro/payload, blast radius, and surgical fix. Zero speculative or stylistic nitpicks.
4. End your section with: (1) Severity Summary (P0/P1/P2/P3); (2) Adversarial Edge-Case Tests Attempted (list concrete edge cases/inputs you tested and whether they failed or were blocked); (3) Per-File Verdict Table (every assigned file, exact line count, `FINDINGS: N` or `CLEAN — verified line-by-line across lenses a–j`).

EXACT FILES TO READ IN FULL (23 files · 5,878 LOC):
- crates/qhs-asr/src/lib.rs (33 lines)
- crates/qhs-asr/src/error.rs (34 lines)
- crates/qhs-asr/src/gguf.rs (601 lines)
- crates/qhs-asr/src/mel.rs (131 lines)
- crates/qhs-asr/src/model.rs (863 lines)
- crates/qhs-asr/src/dtw.rs (231 lines)
- crates/qhs-asr/src/guards.rs (198 lines)
- crates/qhs-asr/src/tokenizer.rs (195 lines)
- crates/qhs-asr/src/pipeline.rs (223 lines)
- crates/qhs-asr/tests/synthetic_whisper.rs (284 lines)
- crates/qhs-translate/src/lib.rs (24 lines)
- crates/qhs-translate/src/error.rs (30 lines)
- crates/qhs-translate/src/model.rs (488 lines)
- crates/qhs-translate/src/tokenizer.rs (201 lines)
- crates/qhs-translate/src/window.rs (154 lines)
- crates/qhs-translate/src/pipeline.rs (280 lines)
- crates/qhs-translate/tests/synthetic_nllb.rs (294 lines)
- crates/qhs-subtitle/src/lib.rs (25 lines)
- crates/qhs-subtitle/src/error.rs (40 lines)
- crates/qhs-subtitle/src/cue.rs (393 lines)
- crates/qhs-subtitle/src/unicode.rs (401 lines)
- crates/qhs-subtitle/src/render.rs (486 lines)
- crates/qhs-subtitle/tests/golden_snapshots.rs (269 lines)

ULTRA-MAXIMUM DEEP AUDIT CHECKLIST (apply strictly to the EXACT FILES listed above):
1. `qhs-asr`: Audit `gguf.rs` bounds (`MAX_KV_COUNT`, `MAX_TENSOR_COUNT`, integer overflow in tensor `dims` product & `offset + byte_len`), `mel.rs` 3000-frame padding, `model.rs` KV-cache & decoding loop, `dtw.rs` monotonic alignment & `t_end <= t_chunk_end`, `guards.rs` 5-layer anti-hallucination gates, and `pipeline.rs` WAL resume parity.
2. `qhs-translate`: Audit `model.rs` `M2M100` encoder-decoder, `tokenizer.rs` SentencePiece + FLORES-200 tags, `window.rs` `[L0..Lk]` marker parsing (check duplicate `[L1]`/`[L{n}]` evasion -> 1-by-1 fallback), and `pipeline.rs` `src == tgt` passthrough + WAL resume.
3. `qhs-subtitle`: Audit `unicode.rs` NFC normalization, RTL-only `RLI`/`PDI` BiDi isolation, Bengali conjunct grapheme preservation, spaceless CJK/Thai 2x width wrapping, `cue.rs` reading-speed ergonomics, and `render.rs` SRT/VTT/ASS/JSON escaping + non-destructive `--overwrite` guard + `0-FD` RAM export.
```

---

## FORM 6 — Engine 2 (`dub` Hardware-Agnostic) & Unified Muxer: `CanonicalPlate`, Critic, Studio Mixer, EBU R128, Opus/AAC-LC & 251-Track MKV/co64-MP4 + `qhs probe` (`qhs-dub`, `qhs-mux`)
*Independent copy-paste prompt (23 files · 6,442 LOC)*

```text
ROLE: Principal Rust Systems, Compilers, DSP/Media, Formal Verification & Security Auditor.
REPO: /home/km-abdullah/Work_Project/QiraHub-Studio (v0.1.0, Rust Edition 2024, 10 workspace crates, 100% Pure Rust + core::arch::asm! hot kernels, Zero-FFmpeg core, 202 FLORES-200 languages, Dual-Engine sub|dub|both + 251-track MKV/co64-MP4 muxer).
AUDIT UNIT: FORM 6 — Engine 2 (dub Hardware-Agnostic) & Unified Muxer: CanonicalPlate, Critic, Studio Mixer, EBU R128, Opus/AAC-LC & 251-Track MKV/co64-MP4 + qhs probe (qhs-dub, qhs-mux)
MODE: READ-ONLY CODE AUDIT — You MAY run read-only inspection & verification commands (rg/grep, find, wc, git status/log/diff, CARGO_BUILD_JOBS=4 cargo check/clippy/test --locked). STRICTLY FORBIDDEN: modifying, editing, creating, deleting, renaming, git checkout/reset/clean, git commit/push on any repository file. The ONLY permitted file write is creating/appending your findings to AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md. DO NOT spawn subagents.

SINGLE-FILE APPEND-ONLY REPORT PROTOCOL (CRITICAL — ZERO OVERWRITE):
- Output file: `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` (replace <YOUR_AI_NAME> with your model name, e.g. CLAUDE, CODEX, GEMINI — use the EXACT SAME filename for Forms 1 through 7).
- Before writing, check if `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` already exists:
  1) Does NOT exist yet -> create it with `# QiraHub-Studio v0.1.0 Ultra-Maximum Deep Audit (<YOUR_AI_NAME>)` and write `## FORM 6 — Engine 2 (dub Hardware-Agnostic) & Unified Muxer`.
  2) Already exists from earlier forms -> read earlier headings to avoid duplicate findings, then STRICTLY APPEND `## FORM 6 — ...` at the VERY END of the file. NEVER overwrite, truncate, or modify any earlier Form's content!
  3) Already contains `## FORM 6` -> do NOT overwrite; append under `## FORM 6 — ... (Re-run)`.
  4) TOOL SAFETY: NEVER call full-file overwrite/Write on an existing `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` — use append (`>>`) or targeted end-of-file edit only, and verify earlier Form headings remain intact after writing.
- If you do not have file-write access, output the full `## FORM 6` section in chat.

MANDATORY ZERO-HALLUCINATION & ULTRA-MAXIMUM DEEP 10-LENS RULES:
1. Read EVERY assigned file below directly from line 1 to EOF before reporting. Never guess, skim, infer from comments, or emit generic advice.
2. Apply ALL 10 ULTRA-MAXIMUM DEEP LENSES to every function, branch, kernel, parser, and guardrail:
   (a) Panic/Crash/UTF-8 Char-Boundary/Integer Overflow/Stack-Overflow/OOM DoS on hostile, malformed, binary, or deeply nested media/text/GGUF inputs;
   (b) Mathematical, DSP, Quantization & Timing Soundness (Kaiser polyphase DC unity, Q8_0/Q4_0/Q4_K i32 bit-exactness, DTW monotonic bounds, 20Hz/80Hz HPF, pYIN F0, Joint-Stereo WSOLA [0.85x, 1.18x] & L/R > 0.99 COLA, EBU R128 -16.0±1.0 LUFS & 4x Catmull-Rom -1.0 dBTP, TimecodeScale=100_000ns i16 Cluster guard);
   (c) `unsafe` & `core::arch::asm!` ABI Soundness (`unsafe` strictly isolated to `qhs-asm-kernels`; verify `#![forbid(unsafe_code)]` elsewhere, exact register clobbers `out("ymm*")`/`lateout(...)`, SysV vs Windows x64 ABI, AArch64 NEON, tail alignment);
   (d) Concurrency, Determinism (`1T==NT`), Torn-Line-Safe WAL Crash-Recovery (`{sub,dub}/wal.jsonl`), `0-FD` RAM Cues & MCP `<= 50 ms` Control-Plane Isolation;
   (e) Algorithmic Complexity (`O(N)` streaming), Zero Inner-Loop Heap Allocations (`WsolaScratch`) & Memory Budgets (`sub <= 4.5 GiB`, media heap `<= 64 MiB`, `qhs-mux <= 2.0 GiB` at 250+ tracks);
   (f) Silent Errors (`let _ =`), Dead Logic, Zero-C/Zero-FFmpeg Compliance (`0` C/C++ or `*-sys` crates) & Spec/Catalog Desync (`AGENTS.md`, `plan/00..08`, `202` NLLB languages);
   (g) Cross-OS Parity (Linux `x86_64`/`aarch64`/`musl`, macOS Apple Silicon, Windows `x86_64` 16 MiB stack, CRLF, XDG/APPDATA paths, non-destructive output guards);
   (h) Anti-Hallucination, QualityCritic & Guardrail Bypass Audit (5-layer Whisper hallucination gates, QualityCritic LID/source-leakage/cosine>=0.72/-0.1 dBFS, breath-noise sidechain guard, `output_path != input_path`, MCP Bearer+Origin DNS-rebinding guard);
   (i) End-to-End Dual-Engine Flow & Wiring Verification (`sub` Zero-GPU vs `dub` Hardware-Agnostic vs `both` convergence at `qhs-mux`, 1x `CanonicalPlate` -> N-lang fan-out, `<= 500 ms` `qhs probe`);
   (j) Container Byte-Level & Codec Standards Compliance (`oxideav-mkv` 2-byte VINT TrackNumber>=127, `BlockGroup`+`BlockDuration`, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate`, `OpusHead` pre-skip=312/`CodecDelay`/`SeekPreRoll`, Fast-Start `co64` MP4 `moov`-before-`mdat`, `symphonia` decode parity).
3. STRICT PROOF-OR-REJECT STANDARD: Every finding MUST include: Severity (P0|P1|P2|P3), exact `file:line` + symbol, exact root cause, minimal concrete repro/payload, blast radius, and surgical fix. Zero speculative or stylistic nitpicks.
4. End your section with: (1) Severity Summary (P0/P1/P2/P3); (2) Adversarial Edge-Case Tests Attempted (list concrete edge cases/inputs you tested and whether they failed or were blocked); (3) Per-File Verdict Table (every assigned file, exact line count, `FINDINGS: N` or `CLEAN — verified line-by-line across lenses a–j`).

EXACT FILES TO READ IN FULL (23 files · 6,442 LOC):
- crates/qhs-dub/src/lib.rs (63 lines)
- crates/qhs-dub/src/error.rs (41 lines)
- crates/qhs-dub/src/contracts.rs (112 lines)
- crates/qhs-dub/src/providers.rs (192 lines)
- crates/qhs-dub/src/separation.rs (171 lines)
- crates/qhs-dub/src/diarization.rs (223 lines)
- crates/qhs-dub/src/plate.rs (289 lines)
- crates/qhs-dub/src/critic.rs (212 lines)
- crates/qhs-dub/src/dubber.rs (355 lines)
- crates/qhs-dub/src/mixer.rs (503 lines)
- crates/qhs-dub/src/mastering.rs (352 lines)
- crates/qhs-dub/src/encoder.rs (676 lines)
- crates/qhs-dub/tests/canonical_plate_test.rs (234 lines)
- crates/qhs-dub/tests/dubber_critic_wsola_test.rs (270 lines)
- crates/qhs-dub/tests/mixer_mastering_encoder_test.rs (231 lines)
- crates/qhs-mux/src/lib.rs (23 lines)
- crates/qhs-mux/src/error.rs (36 lines)
- crates/qhs-mux/src/contracts.rs (267 lines)
- crates/qhs-mux/src/muxer.rs (127 lines)
- crates/qhs-mux/src/mkv.rs (686 lines)
- crates/qhs-mux/src/mp4.rs (616 lines)
- crates/qhs-mux/src/probe.rs (504 lines)
- crates/qhs-mux/tests/mux_251_tracks_test.rs (259 lines)

ULTRA-MAXIMUM DEEP AUDIT CHECKLIST (apply strictly to the EXACT FILES listed above):
1. `qhs-dub` (`plate.rs`, `separation.rs`, `diarization.rs`, `critic.rs`, `dubber.rs`, `providers.rs`):
   - Verify 1x `Arc<CanonicalPlate>` reuse, overlap cap (`>= 2` speakers), `Single`/`SpecialistChain` retry bounds (`max 3`), deterministic `BLAKE3` seed, `QualityCritic` checks (LID skip `<= 2w` / `<= 600 ms`, source leakage, cosine `>= 0.72`, clipping `< -0.1 dBFS`), and `dub/wal.jsonl` resume.
2. `qhs-dub` (`mixer.rs`, `mastering.rs`, `encoder.rs`):
   - Verify `1 s` streaming chunk memory, `-15 dB` sidechain breath-noise guard, `-16.0 ± 1.0 LUFS` ITU-R BS.1770-4 K-weighting + gating, `4x` Catmull-Rom `5 ms` lookahead limiter (`<= -1.0 dBTP` strict ceiling), and pure-Rust Opus / AAC-LC bitstreams verified against `symphonia`.
3. `qhs-mux` (`muxer.rs`, `mkv.rs`, `mp4.rs`, `probe.rs`, `contracts.rs`):
   - Byte-by-byte audit `oxideav-mkv`: `TimecodeScale = 100_000 ns`, `delta_ticks > 30_000` Cluster split guard, 2-byte VINT `TrackNumber` (`127..251+`), `CueRelativePosition`, `BlockGroup`+`BlockDuration` on subtitles, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate`, `OpusHead` (`pre-skip=312`, `CodecDelay=6_500_000`, `SeekPreRoll=80_000_000`, `DiscardPadding`).
   - Byte-by-byte audit `mp4.rs`: two-pass `moov`-before-`mdat`, `stco` -> `co64` upgrade (`> 4 GiB`), `AudioSpecificConfig [0x11, 0x90]`, `tkhd` rotation & HDR atoms.
   - Audit `muxer.rs` (`output_path != input_path`, `.tmp` -> `probe_container` -> atomic `rename`) and `probe.rs` (`<= 500 ms` parse bounds on hostile/truncated MKV/MP4 files).
```

---

## FORM 7 — CLI, Model Manager (`SHA-256` + Range Resume), Runner, JSON-RPC 2.0 MCP Server, Hooks, Golden Gates & Workspace/CI/Docs/Plugin Supply Chain (`qhs-cli` + Non-Rust)
*Independent copy-paste prompt (14 Rust files · 4,892 LOC + All Non-Rust Files)*

```text
ROLE: Principal Rust Systems, Compilers, DSP/Media, Formal Verification & Security Auditor.
REPO: /home/km-abdullah/Work_Project/QiraHub-Studio (v0.1.0, Rust Edition 2024, 10 workspace crates, 100% Pure Rust + core::arch::asm! hot kernels, Zero-FFmpeg core, 202 FLORES-200 languages, Dual-Engine sub|dub|both + 251-track MKV/co64-MP4 muxer).
AUDIT UNIT: FORM 7 — CLI, Model Manager, Runner, MCP Server, Hooks, Golden Gates & Workspace/CI/Docs/Plugin Supply Chain (qhs-cli + Non-Rust)
MODE: READ-ONLY CODE AUDIT — You MAY run read-only inspection & verification commands (rg/grep, find, wc, git status/log/diff, CARGO_BUILD_JOBS=4 cargo fmt --all -- --check, cargo clippy --workspace --all-targets --locked -- -D warnings, cargo test --workspace --locked, cargo tree --edges normal,build). STRICTLY FORBIDDEN: modifying, editing, creating, deleting, renaming, git checkout/reset/clean, git commit/push on any repository file. The ONLY permitted file write is creating/appending your findings to AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md. DO NOT spawn subagents.

SINGLE-FILE APPEND-ONLY REPORT PROTOCOL (CRITICAL — ZERO OVERWRITE):
- Output file: `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` (replace <YOUR_AI_NAME> with your model name, e.g. CLAUDE, CODEX, GEMINI — use the EXACT SAME filename for Forms 1 through 7).
- Before writing, check if `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` already exists:
  1) Does NOT exist yet -> create it with `# QiraHub-Studio v0.1.0 Ultra-Maximum Deep Audit (<YOUR_AI_NAME>)` and write `## FORM 7 — CLI, Model Manager, Runner, MCP Server, Hooks, Golden Gates & Workspace/CI/Docs/Plugin Supply Chain`.
  2) Already exists from earlier forms -> read earlier headings to avoid duplicate findings, then STRICTLY APPEND `## FORM 7 — ...` at the VERY END of the file. NEVER overwrite, truncate, or modify any earlier Form's content!
  3) Already contains `## FORM 7` -> do NOT overwrite; append under `## FORM 7 — ... (Re-run)`.
  4) TOOL SAFETY: NEVER call full-file overwrite/Write on an existing `AUDIT/AUDIT_<YOUR_AI_NAME>_v0.1.0.md` — use append (`>>`) or targeted end-of-file edit only, and verify earlier Form headings remain intact after writing.
- If you do not have file-write access, output the full `## FORM 7` section in chat.

MANDATORY ZERO-HALLUCINATION & ULTRA-MAXIMUM DEEP 10-LENS RULES:
1. Read EVERY assigned file below directly from line 1 to EOF before reporting. Never guess, skim, infer from comments, or emit generic advice.
2. Apply ALL 10 ULTRA-MAXIMUM DEEP LENSES to every function, branch, kernel, parser, and guardrail:
   (a) Panic/Crash/UTF-8 Char-Boundary/Integer Overflow/Stack-Overflow/OOM DoS on hostile, malformed, binary, or deeply nested media/text/GGUF inputs;
   (b) Mathematical, DSP, Quantization & Timing Soundness (Kaiser polyphase DC unity, Q8_0/Q4_0/Q4_K i32 bit-exactness, DTW monotonic bounds, 20Hz/80Hz HPF, pYIN F0, Joint-Stereo WSOLA [0.85x, 1.18x] & L/R > 0.99 COLA, EBU R128 -16.0±1.0 LUFS & 4x Catmull-Rom -1.0 dBTP, TimecodeScale=100_000ns i16 Cluster guard);
   (c) `unsafe` & `core::arch::asm!` ABI Soundness (`unsafe` strictly isolated to `qhs-asm-kernels`; verify `#![forbid(unsafe_code)]` elsewhere, exact register clobbers `out("ymm*")`/`lateout(...)`, SysV vs Windows x64 ABI, AArch64 NEON, tail alignment);
   (d) Concurrency, Determinism (`1T==NT`), Torn-Line-Safe WAL Crash-Recovery (`{sub,dub}/wal.jsonl`), `0-FD` RAM Cues & MCP `<= 50 ms` Control-Plane Isolation;
   (e) Algorithmic Complexity (`O(N)` streaming), Zero Inner-Loop Heap Allocations (`WsolaScratch`) & Memory Budgets (`sub <= 4.5 GiB`, media heap `<= 64 MiB`, `qhs-mux <= 2.0 GiB` at 250+ tracks);
   (f) Silent Errors (`let _ =`), Dead Logic, Zero-C/Zero-FFmpeg Compliance (`0` C/C++ or `*-sys` crates) & Spec/Catalog Desync (`AGENTS.md`, `plan/00..08`, `202` NLLB languages);
   (g) Cross-OS Parity (Linux `x86_64`/`aarch64`/`musl`, macOS Apple Silicon, Windows `x86_64` 16 MiB stack, CRLF, XDG/APPDATA paths, non-destructive output guards);
   (h) Anti-Hallucination, QualityCritic & Guardrail Bypass Audit (5-layer Whisper hallucination gates, QualityCritic LID/source-leakage/cosine>=0.72/-0.1 dBFS, breath-noise sidechain guard, `output_path != input_path`, MCP Bearer+Origin DNS-rebinding guard);
   (i) End-to-End Dual-Engine Flow & Wiring Verification (`sub` Zero-GPU vs `dub` Hardware-Agnostic vs `both` convergence at `qhs-mux`, 1x `CanonicalPlate` -> N-lang fan-out, `<= 500 ms` `qhs probe`);
   (j) Container Byte-Level & Codec Standards Compliance (`oxideav-mkv` 2-byte VINT TrackNumber>=127, `BlockGroup`+`BlockDuration`, `S_TEXT/ASS` vs `S_TEXT/UTF8` `CodecPrivate`, `OpusHead` pre-skip=312/`CodecDelay`/`SeekPreRoll`, Fast-Start `co64` MP4 `moov`-before-`mdat`, `symphonia` decode parity).
3. STRICT PROOF-OR-REJECT STANDARD: Every finding MUST include: Severity (P0|P1|P2|P3), exact `file:line` + symbol, exact root cause, minimal concrete repro/payload, blast radius, and surgical fix. Zero speculative or stylistic nitpicks.
4. End your section with: (1) Severity Summary (P0/P1/P2/P3); (2) Adversarial Edge-Case Tests Attempted (list concrete edge cases/inputs you tested and whether they failed or were blocked); (3) Per-File Verdict Table (every assigned file, exact line count, `FINDINGS: N` or `CLEAN — verified line-by-line across lenses a–j`).

EXACT RUST FILES TO READ IN FULL (14 files · 4,892 LOC):
- crates/qhs-cli/src/lib.rs (12 lines)
- crates/qhs-cli/src/main.rs (17 lines)
- crates/qhs-cli/src/error.rs (72 lines)
- crates/qhs-cli/src/cli.rs (716 lines)
- crates/qhs-cli/src/runner.rs (984 lines)
- crates/qhs-cli/src/models.rs (402 lines)
- crates/qhs-cli/src/sha256.rs (274 lines)
- crates/qhs-cli/src/audit.rs (153 lines)
- crates/qhs-cli/src/hooks.rs (167 lines)
- crates/qhs-cli/src/mcp.rs (887 lines)
- crates/qhs-cli/tests/mcp_test.rs (242 lines)
- crates/qhs-cli/tests/models_test.rs (133 lines)
- crates/qhs-cli/tests/phase7_gates.rs (552 lines)
- crates/qhs-cli/tests/stress_resume_test.rs (281 lines)

EXACT NON-RUST & SUPPLY-CHAIN FILES TO READ IN FULL:
- Cargo.toml, Cargo.lock, .gitignore, all 10 crates/*/Cargo.toml, LICENSE, AGENTS.md, README.md
- .github/workflows/ci.yml, .github/workflows/release.yml
- plan/PROGRESS.md & plan/00..08 specs (`plan/00_DECISIONS_AND_CONSTRAINTS.md` .. `plan/08_DUBBING_AND_MUX_SPEC.md`)
- plugin/.claude-plugin/plugin.json, plugin/mcp_config.json, plugin/hooks/hooks.json, plugin/commands/*.md, plugin/skills/qhs/SKILL.md
- whisper_small_tokenizer_langs.json, whisper_turbo_tokenizer_langs.json

ULTRA-MAXIMUM DEEP AUDIT CHECKLIST (apply strictly to the EXACT FILES listed above):
1. `cli.rs`, `runner.rs`, `audit.rs`, `hooks.rs`:
   - Audit all CLI subcommands (`--print-caps`, `probe`, `models`, `sub`, `translate`, `mcp`, `hook`), argument bounds, non-destructive output guards, and `phase7_gates.rs` / `stress_resume_test.rs` authenticity (no tautological assertions!).
2. `models.rs` & `sha256.rs`:
   - Audit `sha256.rs` against NIST FIPS 180-4, HTTP Range resume offset validation, `SHA-256` mismatch fail-closed `.part` cleanup, and TLS/URL safety.
3. `mcp.rs` & `mcp_test.rs`:
   - Verify all 6 MCP tools (`sub_probe`, `sub_generate`, `sub_translate_srt`, `sub_status`, `sub_cancel`, `sub_models`), FIFO job queue (`max_concurrent_jobs = 1`), `<= 50 ms` control-plane latency under 100% 4-core CPU load, CSPRNG Bearer token + strict `Origin` header DNS-rebinding guard on `--http 127.0.0.1:PORT`, and bounded HTTP request reads.
4. Workspace, CI/CD & Supply Chain:
   - Run `cargo tree --edges normal,build` to verify `0` C/C++ or `*-sys` crates; verify `ci.yml` & `release.yml` 3-OS gates, `Apache-2.0` license inheritance across all 10 crates, valid JSON in `plugin/*`, and exact `README.md` <-> codebase parity.
```
