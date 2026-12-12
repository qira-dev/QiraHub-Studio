# 02 — `core::arch::asm!` & SIMD Kernel Specification (`qhs-asm-kernels`)

## 1. Zero-FFI Rule & Runtime CPUID Dispatch
- **100% Rust Crate:** Uses `core::arch::asm!` inside `#[target_feature(enable = "...")]` wrappers. No `.S`/`.asm` files, no `nasm`, no `cc`.
- **One-Time Startup Dispatch (`OnceLock<KernelDispatch>`):**
  - `x86_64`:
    1. `AVX-512F + AVX-512BW + AVX-512VNNI` (if supported)
    2. `AVX2 + FMA + F16C` (**Primary target for Intel Core i5-6500 Skylake**)
    3. Portable Rust scalar fallback (debug/verification & legacy CPUs)
  - `aarch64`:
    1. `NEON + dotprod`
    2. Portable Rust scalar fallback
- Expose `--print-caps` in CLI to print active CPUID path and L1/L2 tile parameters.

## 2. Quantized Block Layouts (GGUF-Compatible)
1. **`BlockQ8_0` (34 bytes / 32 weights):**
   - `d: f16` (2 bytes scale) + `qs: [i8; 32]` (32 bytes)
   - Dequantized value: `w[i] = f16_to_f32(d) * (qs[i] as f32)`
   - **Used for:** Whisper `large-v3-turbo` weights & quantized activations (`vec_dot_q8_0_q8_0`).
2. **`BlockQ4_0` (18 bytes / 32 weights):**
   - `d: f16` (2 bytes) + `qs: [u8; 16]` (low/high 4-bit nibbles, unsigned `0..15` minus `8`)
   - **Used for:** Ultra-fast NLLB-200 layers & fast-profile ASR.
3. **`BlockQ4_K` (144 bytes / 256 weights = 8 sub-blocks of 32):**
   - Super-block `d: f16`, `dmin: f16`, `scales: [u8; 12]`, `qs: [u8; 128]`.
   - **Used for:** Default NLLB-200 distilled `600M` (`Q4_K_M`) for near-FP16 translation quality at 4-bit memory bandwidth.

## 3. Hot Kernels Required in `qhs-asm-kernels`
1. **`gemv_q8_0_q8_0` & `gemm_q8_0_q8_0` (Autoregressive Decoder + Prefill):**
   - x86_64 `AVX2+FMA` micro-kernel:
     - `vpmaddubsw` (`u8 * i8 -> i16` pairs) + `vpmaddwd` (`i16 -> i32` 4-way sum) + `vcvtdq2ps` + `vfmadd231ps` with block scale `d_w * d_x`.
     - **Register blocking:** `4x4` or `6x2` YMM accumulators (`ymm0..ymm11` accumulators, `ymm12..ymm15` loads/scales) to stay inside Skylake's 16 architectural YMM registers without spilling.
     - **Prefetching:** `prefetcht0` 2 cache lines (128B) ahead on weight rows.
2. **`gemv_q4_0_q8_0` & `gemv_q4_k_q8_0`:**
   - Unpack 4-bit nibbles in YMM via `vpand 0x0F` + `vpsrlw 4`, multiply-add against quantized `Q8_0` activation vector, accumulate in `ymm`.
3. **`mel_fft_radix2_avx2` + `mel_filterbank_dot`:**
   - 400-sample Hann window + 512-point real-to-complex FFT (hop `160` = `10ms` @ `16kHz`) + `80`/`128`-bin log-mel projection.
4. **`softmax_inplace_avx2`, `layernorm_f32_avx2`, `rmsnorm_f32_avx2`, `gelu_f32_avx2`, `relu_f32_avx2`:**
   - Numerically stable 2-pass `max` + fast polynomial/range-reduced `exp2f` (`vfmadd213ps` Horner) in `AVX2+FMA` for `softmax` and Whisper `GELU` (`tanh` approx); vectorized `vmaxps` for NLLB-200 `ReLU`.
5. **Cache Tiling & Threading:**
   - Pin thread pool to **physical cores** (`4` on i5-6500).
   - Tile `M x K x N` blocks so working tile fits inside `L1d (32 KiB)` / `L2 (256 KiB)` per core without L3 thrashing.

## 4. Mandatory Numeric Parity Tests
- Every `core::arch::asm!` kernel MUST have a deterministic property/fuzz test comparing its output against an `f64` scalar reference across misaligned lengths (`len = 1, 7, 31, 32, 33, 255, 256, 1024`):
  - `softmax` / `layernorm` / `rmsnorm` / `mel_fft`: `max_abs_err <= 1e-5`
  - `q8_0` / `q4_0` / `q4_k` dot & GEMM: `max_rel_err <= 1e-4` vs dequantized `f64` reference
  - **100% bit-exact** parity between `AVX2` and scalar quantized integer dot products (`i32` inner sum before `f32` scale).
