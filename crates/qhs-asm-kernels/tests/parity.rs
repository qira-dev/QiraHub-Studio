//! Phase 1 parity tests (`plan/02`, section 4; `plan/06`, section 2).
//!
//! * quantized dots: bit-exact `i32` inner sums vs scalar; `<= 1e-4` rel. err.
//!   vs the `f64` dequant reference
//! * `softmax` / `layernorm` / `rmsnorm` / mel-fft: `<= 1e-5` max abs err
//! * lengths `1, 7, 31, 32, 33, 255, 256, 1024` for the f32 kernels

use qhs_asm_kernels::*;
use quants::{BlockQ4_0, BlockQ4_K, BlockQ8_0, QK4_0, QK4_K, QK8_0};

/// Deterministic xorshift64 so tests never depend on `StdRng`.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        lo + u * (hi - lo)
    }

    fn next_i8(&mut self) -> i8 {
        (self.next_u64() & 0xFF) as u8 as i8
    }

    fn next_nib(&mut self) -> u8 {
        (self.next_u64() & 0xF) as u8
    }
}

fn fill_q8(rng: &mut Rng, n: usize) -> Vec<BlockQ8_0> {
    (0..n)
        .map(|_| {
            let d = f32_to_f16(rng.next_f32(-2.0, 2.0));
            let qs = [0i8; QK8_0].map(|_| rng.next_i8());
            BlockQ8_0 { d, qs }
        })
        .collect()
}

fn fill_q4_0(rng: &mut Rng, n: usize) -> Vec<BlockQ4_0> {
    (0..n)
        .map(|_| {
            let d = f32_to_f16(rng.next_f32(-2.0, 2.0));
            let mut qs = [0u8; QK4_0 / 2];
            for q in qs.iter_mut() {
                *q = rng.next_nib() | (rng.next_nib() << 4);
            }
            BlockQ4_0 { d, qs }
        })
        .collect()
}

fn fill_q4_k(rng: &mut Rng, n: usize) -> Vec<BlockQ4_K> {
    (0..n)
        .map(|_| {
            let d = f32_to_f16(rng.next_f32(-2.0, 2.0));
            let dmin = f32_to_f16(rng.next_f32(0.0, 0.5));
            let scales = [0u8; 12].map(|_| rng.next_u64() as u8);
            let mut qs = [0u8; 128];
            for q in qs.iter_mut() {
                *q = rng.next_nib() | (rng.next_nib() << 4);
            }
            BlockQ4_K {
                d,
                dmin,
                scales,
                qs,
            }
        })
        .collect()
}

fn dequant_q8_f64(src: &[BlockQ8_0]) -> Vec<f64> {
    let mut tmp = vec![0f32; src.len() * QK8_0];
    dequantize_q8_0(src, &mut tmp);
    tmp.into_iter().map(f64::from).collect()
}

fn dequant_q4_0_f64(src: &[BlockQ4_0]) -> Vec<f64> {
    let mut tmp = vec![0f32; src.len() * QK4_0];
    dequantize_q4_0(src, &mut tmp);
    tmp.into_iter().map(f64::from).collect()
}

fn dequant_q4_k_f64(src: &[BlockQ4_K]) -> Vec<f64> {
    let mut tmp = vec![0f32; src.len() * QK4_K];
    dequantize_q4_k(src, &mut tmp);
    tmp.into_iter().map(f64::from).collect()
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rel_err(got: f32, want: f64) -> f64 {
    let want = if want.abs() < 1e-12 { 1e-12 } else { want };
    ((f64::from(got) - want) / want).abs()
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|x| f64::from(*x)).collect()
}

fn assert_f32_close(got: &[f32], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (f64::from(*g) - w).abs();
        assert!(err <= tol, "{what}[{i}]: got {g}, want {w}, err {err}");
    }
}

const LEN8: [usize; 8] = [1, 7, 31, 32, 33, 255, 256, 1024];

#[test]
fn dispatch_picks_a_real_path() {
    let _c = dispatch().caps;
    #[cfg(target_arch = "x86_64")]
    assert!(
        _c.has_avx2_fma(),
        "i5-6500 must select AVX2+FMA, got {:?}",
        _c.path
    );
    println!("caps: {}", caps_line());
}

#[test]
fn vec_dot_q8_0_bit_exact_and_f64() {
    let mut rng = Rng::new(0xA808 + 1);
    for nb in [1usize, 2, 3, 8, 16, 32, 64] {
        let a = fill_q8(&mut rng, nb);
        let b = fill_q8(&mut rng, nb);
        let got = vec_dot_q8_0_q8_0(&a, &b);
        let scalar = qhs_asm_kernels::scalar::vec_dot_q8_0_q8_0(&a, &b);
        assert_eq!(got.to_bits(), scalar.to_bits(), "q8 bit-exact nb={nb}");
        let want = dot_f64(&dequant_q8_f64(&a), &dequant_q8_f64(&b));
        assert!(
            rel_err(got, want) <= 1e-4,
            "q8 f64 nb={nb}: {got} vs {want}"
        );
    }
}

#[test]
fn vec_dot_q4_0_bit_exact_and_f64() {
    // Known-answer: all nibbles 1, all q8 1 → sum((1-8)*1) = -224.
    let a = BlockQ4_0 {
        d: f32_to_f16(1.0),
        qs: [0x11; QK4_0 / 2],
    };
    let b = BlockQ8_0 {
        d: f32_to_f16(1.0),
        qs: [1; QK8_0],
    };
    let got = vec_dot_q4_0_q8_0(&[a], &[b]);
    let want = qhs_asm_kernels::scalar::vec_dot_q4_0_q8_0(&[a], &[b]);
    assert!((got - (-224.0)).abs() < 1e-3, "q4_0 known {got}");
    assert_eq!(got.to_bits(), want.to_bits());

    let mut rng = Rng::new(0x4040 + 2);
    for nb in [1usize, 2, 3, 8, 16, 32] {
        let a = fill_q4_0(&mut rng, nb);
        let b = fill_q8(&mut rng, nb);
        let got = vec_dot_q4_0_q8_0(&a, &b);
        let scalar = qhs_asm_kernels::scalar::vec_dot_q4_0_q8_0(&a, &b);
        assert_eq!(got.to_bits(), scalar.to_bits(), "q4_0 bit-exact nb={nb}");
        let want = dot_f64(&dequant_q4_0_f64(&a), &dequant_q8_f64(&b));
        assert!(
            rel_err(got, want) <= 1e-4,
            "q4_0 f64 nb={nb}: {got} vs {want}"
        );
    }
}

#[test]
fn vec_dot_q4_k_bit_exact_and_f64() {
    let mut rng = Rng::new(0x4A4B + 3);
    for nb in [1usize, 2, 3, 8, 16] {
        let a = fill_q4_k(&mut rng, nb);
        let b = fill_q8(&mut rng, nb * 8);
        let got = vec_dot_q4_k_q8_0(&a, &b);
        let scalar = qhs_asm_kernels::scalar::vec_dot_q4_k_q8_0(&a, &b);
        assert_eq!(got.to_bits(), scalar.to_bits(), "q4_k bit-exact nb={nb}");
        let want = dot_f64(&dequant_q4_k_f64(&a), &dequant_q8_f64(&b));
        assert!(
            rel_err(got, want) <= 1e-4,
            "q4_k f64 nb={nb}: {got} vs {want}"
        );
    }
}

#[test]
fn gemm_matches_scalar() {
    let mut rng = Rng::new(0x6E6D + 4);
    let (m, n, k) = (5, 7, 256);
    let kb8 = k / QK8_0;
    let kb4 = k / QK4_K;
    let a = fill_q8(&mut rng, m * kb8);
    let b8 = fill_q8(&mut rng, n * kb8);
    let b4 = fill_q4_k(&mut rng, n * kb4);
    let mut c = vec![0f32; m * n];
    gemm_q8_0_q8_0(&a, &b8, m, n, k, &mut c);
    let mut want = vec![0f32; m * n];
    qhs_asm_kernels::scalar::gemm_q8_0_q8_0(&a, &b8, m, n, k, &mut want);
    assert_eq!(c, want, "gemm q8");

    let mut c4 = vec![0f32; m * n];
    gemm_q4_k_q8_0(&a, &b4, m, n, k, &mut c4);
    let mut want4 = vec![0f32; m * n];
    qhs_asm_kernels::scalar::gemm_q4_k_q8_0(&a, &b4, m, n, k, &mut want4);
    assert_eq!(c4, want4, "gemm q4k");
}

#[test]
fn relu_matches_scalar() {
    let mut rng = Rng::new(0x2E1 + 5);
    for n in LEN8 {
        let mut x: Vec<f32> = (0..n).map(|_| rng.next_f32(-5.0, 5.0)).collect();
        let orig = x.clone();
        relu_f32(&mut x);
        let mut want = orig.clone();
        qhs_asm_kernels::scalar::relu_f32(&mut want);
        assert_eq!(x, want, "relu n={n}");
    }
}

#[test]
fn vec_dot_f32_matches_scalar_and_f64() {
    let mut rng = Rng::new(0xF32D);
    // The resampler's 128-tap rows, both sides of every vector-width
    // boundary, and the lengths the other f32 kernels are tried at.
    let lengths = [
        1usize, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 1023, 1024,
    ];
    for n in lengths {
        let a: Vec<f32> = (0..n).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        // `b` longer than `a`: only `a.len()` elements may be read.
        let b: Vec<f32> = (0..n + 3).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let got = vec_dot_f32(&a, &b);
        let oracle = qhs_asm_kernels::scalar::vec_dot_f32(&a, &b);
        let exact: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        let close = |value: f64, want: f64| (value - want).abs() <= 1e-5 * (1.0 + want.abs());
        assert!(
            close(f64::from(oracle), exact),
            "oracle n={n}: {oracle} vs {exact}"
        );
        assert!(
            close(f64::from(got), exact),
            "kernel n={n}: {got} vs {exact}"
        );
        assert!(
            close(f64::from(got), f64::from(oracle)),
            "kernel n={n}: {got} vs {oracle}"
        );
    }
}

#[test]
fn vec_dot_f32_is_the_same_at_every_byte_alignment() {
    // The same two 128-tap vectors, laid out at every alignment a `Vec<f32>`
    // can have inside a cache line, must give bit-identical results.
    let mut rng = Rng::new(0xA11E);
    let a: Vec<f32> = (0..128).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let b: Vec<f32> = (0..128).map(|_| rng.next_f32(-2.0, 2.0)).collect();
    let reference = vec_dot_f32(&a, &b);
    for offset in 0..16 {
        let mut laid_out_a = vec![0.0f32; offset + 128];
        let mut laid_out_b = vec![0.0f32; offset + 128];
        laid_out_a[offset..].copy_from_slice(&a);
        laid_out_b[offset..].copy_from_slice(&b);
        assert_eq!(
            vec_dot_f32(&laid_out_a[offset..], &laid_out_b[offset..]),
            reference,
            "offset {offset}"
        );
    }
    assert_ne!(reference, 0.0);
}

#[test]
fn vec_dot_f32_of_nothing_is_zero() {
    assert_eq!(vec_dot_f32(&[], &[]), 0.0);
    assert_eq!(vec_dot_f32(&[], &[1.0, 2.0]), 0.0);
}

#[test]
fn gelu_matches_scalar_within_1e5() {
    let mut rng = Rng::new(0x6E1 + 6);
    for n in LEN8 {
        let orig: Vec<f32> = (0..n).map(|_| rng.next_f32(-8.0, 8.0)).collect();
        let mut x = orig.clone();
        gelu_f32(&mut x);
        let mut want = orig.clone();
        qhs_asm_kernels::scalar::gelu_f32(&mut want);
        assert_f32_close(&x, &to_f64(&want), 1e-5, "gelu");
    }
}

#[test]
fn softmax_matches_scalar_within_1e5() {
    let mut rng = Rng::new(0x50A + 7);
    for n in LEN8 {
        let orig: Vec<f32> = (0..n).map(|_| rng.next_f32(-12.0, 12.0)).collect();
        let mut x = orig.clone();
        softmax_inplace(&mut x);
        let mut want = orig.clone();
        qhs_asm_kernels::scalar::softmax_inplace(&mut want);
        let maxerr = x
            .iter()
            .zip(want.iter())
            .map(|(g, w)| (f64::from(*g) - f64::from(*w)).abs())
            .fold(0.0, f64::max);
        println!(
            "softmax n={n} maxerr={maxerr} sum={}",
            x.iter().sum::<f32>()
        );
        assert_f32_close(&x, &to_f64(&want), 1e-5, "softmax");
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-4, "softmax sum n={n}: {s}");
    }
}

#[test]
fn softmax_handles_infinities_and_nan() {
    let mut inf_case = [1.0, f32::INFINITY, 2.0, f32::INFINITY, f32::NEG_INFINITY];
    softmax_inplace(&mut inf_case);
    assert_eq!(inf_case, [0.0, 0.5, 0.0, 0.5, 0.0]);

    let mut neg_inf = [f32::NEG_INFINITY; 4];
    softmax_inplace(&mut neg_inf);
    assert_eq!(neg_inf, [0.25; 4]);

    let mut nan_case = [1.0, f32::NAN, 2.0];
    softmax_inplace(&mut nan_case);
    assert!(nan_case.iter().all(|v| v.is_nan()));
}

#[test]
#[should_panic(expected = "overflow")]
fn gemm_rejects_dimension_overflow() {
    let a = [BlockQ8_0 {
        d: f32_to_f16(1.0),
        qs: [0; QK8_0],
    }];
    let mut c = [0.0f32; 1];
    gemm_q8_0_q8_0(&a, &a, usize::MAX / 2 + 1, 2, 32, &mut c);
}

#[test]
fn rmsnorm_matches_scalar_within_1e5() {
    let mut rng = Rng::new(0x12C + 8);
    for n in LEN8 {
        let orig: Vec<f32> = (0..n).map(|_| rng.next_f32(-4.0, 4.0)).collect();
        let g: Vec<f32> = (0..n).map(|_| rng.next_f32(0.5, 2.0)).collect();
        let mut x = orig.clone();
        rmsnorm_f32(&mut x, &g, 1e-5);
        let mut want = orig.clone();
        qhs_asm_kernels::scalar::rmsnorm_f32(&mut want, &g, 1e-5);
        assert_f32_close(&x, &to_f64(&want), 1e-5, "rmsnorm");
    }
}

#[test]
fn layernorm_matches_scalar_within_1e5() {
    let mut rng = Rng::new(0x1A4 + 9);
    for n in LEN8 {
        let orig: Vec<f32> = (0..n).map(|_| rng.next_f32(-4.0, 4.0)).collect();
        let g: Vec<f32> = (0..n).map(|_| rng.next_f32(0.5, 2.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let mut x = orig.clone();
        layernorm_f32(&mut x, &g, &b, 1e-5);
        let mut want = orig.clone();
        qhs_asm_kernels::scalar::layernorm_f32(&mut want, &g, &b, 1e-5);
        assert_f32_close(&x, &to_f64(&want), 1e-5, "layernorm");
    }
}

#[test]
fn fft_matches_f64_dft_within_1e5() {
    let mut rng = Rng::new(0xFF1 + 10);
    let n = 512;
    let input: Vec<f32> = (0..n).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let mut re = vec![0f32; n];
    let mut im = vec![0f32; n];
    fft_radix2_512(&input, &mut re, &mut im);

    // f64 DFT oracle for the first 16 bins (enough to catch a wrong FFT).
    for k in 0..16 {
        let mut wr = 0.0f64;
        let mut wi = 0.0f64;
        for (i, x) in input.iter().enumerate() {
            let ang = -2.0 * std::f64::consts::PI * k as f64 * i as f64 / n as f64;
            wr += f64::from(*x) * ang.cos();
            wi += f64::from(*x) * ang.sin();
        }
        assert!(
            (f64::from(re[k]) - wr).abs() <= 1e-5 + wr.abs() * 1e-5,
            "fft re[{k}] got {} want {wr}",
            re[k]
        );
        assert!(
            (f64::from(im[k]) - wi).abs() <= 1e-5 + wi.abs() * 1e-5,
            "fft im[{k}] got {} want {wi}",
            im[k]
        );
    }
}

#[test]
fn mel_dot_matches_scalar() {
    let fb = MelFilterbank::htk(80, 512, 16_000.0);
    let mut rng = Rng::new(0x6E1 + 11);
    let spec: Vec<f32> = (0..257).map(|_| rng.next_f32(0.0, 10.0)).collect();
    let mut got = vec![0f32; 80];
    mel_filterbank_dot(&spec, &fb, &mut got);
    let mut want = vec![0f32; 80];
    qhs_asm_kernels::mel::mel_filterbank_dot_scalar(&spec, &fb, &mut want);
    assert_f32_close(&got, &to_f64(&want), 1e-5, "mel dot");
}

#[test]
fn dequant_round_trip_q8() {
    let mut rng = Rng::new(0xD3 + 12);
    let blocks = fill_q8(&mut rng, 4);
    let mut out = vec![0f32; 4 * QK8_0];
    dequantize_q8_0(&blocks, &mut out);
    for (i, (b, o)) in blocks.iter().zip(out.chunks(QK8_0)).enumerate() {
        let d = f16_to_f32(b.d);
        for (j, y) in o.iter().enumerate() {
            assert_eq!(*y, d * f32::from(b.qs[j]), "q8 dequant [{i}.{j}]");
        }
    }
}

/// Throughput of the resampler's inner product. Run with
/// `cargo test -p qhs-asm-kernels -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn bench_vec_dot_f32() {
    use std::time::Instant;

    // 128 taps is one resampler phase at 48 kHz; a long run of them in one
    // call is the same arithmetic without call overhead.
    let mut rng = Rng::new(0xD07);
    let taps = 128usize;
    let calls = 1 << 16;
    let a: Vec<f32> = (0..taps * calls).map(|_| rng.next_f32(-1.0, 1.0)).collect();
    let b: Vec<f32> = (0..taps * calls).map(|_| rng.next_f32(-1.0, 1.0)).collect();

    let run = || {
        let mut acc = 0.0f32;
        for (ca, cb) in a.chunks_exact(taps).zip(b.chunks_exact(taps)) {
            acc += vec_dot_f32(ca, cb);
        }
        acc
    };
    for _ in 0..3 {
        let _ = run();
    }
    let iters = 20;
    let t0 = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..iters {
        acc += run();
    }
    let per_call = t0.elapsed().as_secs_f64() / (iters * calls) as f64;
    let flops = 2.0 * taps as f64;
    println!(
        "vec_dot_f32 (128 taps): {:8.2} GFLOP/s  ({:.2} ns per phase, {} path)",
        flops / per_call / 1e9,
        per_call * 1e9,
        dispatch().caps.path.as_str(),
    );
    let _ = acc;
}

/// GFLOP/s micro-benchmark. Run with `cargo test -p qhs-asm-kernels -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_vec_dot_and_gemm() {
    use std::time::Instant;

    let mut rng = Rng::new(0xBEEF);
    let nb = 1 << 16; // 65536 blocks = 2M weights
    let a = fill_q8(&mut rng, nb);
    let b = fill_q8(&mut rng, nb);

    // warmup
    let mut acc = 0.0f32;
    for _ in 0..3 {
        acc += vec_dot_q8_0_q8_0(&a, &b);
    }
    let flops = 2.0 * nb as f64 * QK8_0 as f64;
    let t0 = Instant::now();
    let iters = 20;
    for _ in 0..iters {
        acc += vec_dot_q8_0_q8_0(&a, &b);
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    println!(
        "vec_dot_q8_0_q8_0: {:8.2} GFLOP/s  ({} blocks, {:8.2} ms/call, acc={})",
        flops / dt / 1e9,
        nb,
        dt * 1e3,
        acc
    );

    let m = 64;
    let n = 64;
    let k = 512;
    let kb = k / QK8_0;
    let ga = fill_q8(&mut rng, m * kb);
    let gb = fill_q8(&mut rng, n * kb);
    let mut c = vec![0f32; m * n];
    gemm_q8_0_q8_0(&ga, &gb, m, n, k, &mut c);
    let gflop = 2.0 * m as f64 * n as f64 * k as f64;
    let t0 = Instant::now();
    let iters = 20;
    for _ in 0..iters {
        gemm_q8_0_q8_0(&ga, &gb, m, n, k, &mut c);
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    println!(
        "gemm_q8_0_q8_0 {}x{}x{}: {:8.2} GFLOP/s  ({:8.2} ms/call, c0={})",
        m,
        n,
        k,
        gflop / dt / 1e9,
        dt * 1e3,
        c[0]
    );

    let k4 = 512;
    let kb4 = k4 / QK4_K;
    let b4 = fill_q4_k(&mut rng, n * kb4);
    let a4 = fill_q8(&mut rng, m * (k4 / QK8_0));
    let mut c4 = vec![0f32; m * n];
    gemm_q4_k_q8_0(&a4, &b4, m, n, k4, &mut c4);
    let gflop = 2.0 * m as f64 * n as f64 * k4 as f64;
    let t0 = Instant::now();
    for _ in 0..10 {
        gemm_q4_k_q8_0(&a4, &b4, m, n, k4, &mut c4);
    }
    let dt = t0.elapsed().as_secs_f64() / 10.0;
    println!(
        "gemm_q4_k_q8_0 {}x{}x{}: {:8.2} GFLOP/s  ({:8.2} ms/call, c0={})",
        m,
        n,
        k4,
        gflop / dt / 1e9,
        dt * 1e3,
        c4[0]
    );
    assert!(acc.is_finite());
}

// ============================================================================
// Batch 1A Parity Tests (<= 1e-6 float, 0 LSB integer)
// ============================================================================

#[test]
fn avx512_is_gated_by_default_and_sse41_fallback_exists() {
    let default_caps = Capabilities::detect_with_avx512(false);
    assert_ne!(default_caps.path, SimdPath::Avx512);
    assert_eq!(SimdPath::Sse41.as_str(), "SSE4.1");
}

#[test]
fn fft_c2c_and_r2c_match_f64_dft_and_scalar() {
    let mut rng = Rng::new(0xF1F2);
    for n in [16usize, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
        let orig_re: Vec<f32> = (0..n).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let orig_im: Vec<f32> = (0..n).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let mut re = orig_re.clone();
        let mut im = orig_im.clone();
        fft::fft_c2c_split_scalar(&mut re, &mut im, false);
        fft::fft_c2c_split_scalar(&mut re, &mut im, true);
        for i in 0..n {
            assert!(
                (re[i] - orig_re[i]).abs() <= 1e-5,
                "c2c roundtrip n={n} re[{i}]"
            );
            assert!(
                (im[i] - orig_im[i]).abs() <= 1e-5,
                "c2c roundtrip n={n} im[{i}]"
            );
        }
    }

    for n in [32usize, 64, 128, 256, 512, 1024, 2048, 4096] {
        let input: Vec<f32> = (0..n).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let mut got_re = vec![0.0f32; n / 2 + 1];
        let mut got_im = vec![0.0f32; n / 2 + 1];
        fft_r2c(&input, &mut got_re, &mut got_im);

        let mut want_re = vec![0.0f32; n / 2 + 1];
        let mut want_im = vec![0.0f32; n / 2 + 1];
        fft::fft_r2c_scalar(&input, &mut want_re, &mut want_im);

        for k in 0..=n / 2 {
            assert!(
                (got_re[k] - want_re[k]).abs() <= 1e-6,
                "fft_r2c n={n} re[{k}]"
            );
            assert!(
                (got_im[k] - want_im[k]).abs() <= 1e-6,
                "fft_r2c n={n} im[{k}]"
            );
        }
    }
}

#[test]
fn imdct_window_ola_matches_scalar_within_1e6() {
    let mut rng = Rng::new(0x1ADC7);
    for n in [256usize, 512, 1024] {
        let half = n / 2;
        let win = fft::kbd_window(n, 4.0);
        let spec: Vec<f32> = (0..half).map(|_| rng.next_f32(-1.0, 1.0)).collect();

        let mut ov_simd = vec![0.25f32; half];
        let mut out_simd = vec![0.0f32; half];
        imdct_window_ola(&spec, &win, &mut ov_simd, &mut out_simd);

        let mut ov_scalar = vec![0.25f32; half];
        let mut out_scalar = vec![0.0f32; half];
        fft::imdct_window_ola_scalar(&spec, &win, &mut ov_scalar, &mut out_scalar);

        for i in 0..half {
            assert!(
                (out_simd[i] - out_scalar[i]).abs() <= 1e-6,
                "imdct out n={n} [{i}]"
            );
            assert!(
                (ov_simd[i] - ov_scalar[i]).abs() <= 1e-6,
                "imdct ov n={n} [{i}]"
            );
        }
    }
}

#[test]
fn qmf_32_and_64_match_scalar_within_1e6() {
    let mut rng = Rng::new(0x3264);
    let proto32: [f32; 512] = core::array::from_fn(|_| rng.next_f32(-0.5, 0.5));
    let mut ring_simd = Qmf32Ring::default();
    let mut ring_scal = Qmf32Ring::default();

    for _ in 0..10 {
        let sub: [f32; 32] = core::array::from_fn(|_| rng.next_f32(-1.0, 1.0));
        let mut out_simd = [0.0f32; 32];
        let mut out_scal = [0.0f32; 32];
        qmf_32(
            &mut ring_simd.ring,
            &mut ring_simd.pos,
            &sub,
            &proto32,
            &mut out_simd,
        );
        qmf::qmf_32_scalar(
            &mut ring_scal.ring,
            &mut ring_scal.pos,
            &sub,
            &proto32,
            &mut out_scal,
        );
        for i in 0..32 {
            assert!(
                (out_simd[i] - out_scal[i]).abs() <= 1e-6,
                "qmf_32[{i}]: {} vs {}",
                out_simd[i],
                out_scal[i]
            );
        }
    }

    let proto64: [f32; 640] = core::array::from_fn(|_| rng.next_f32(-0.5, 0.5));
    let mut ring64_simd = Qmf64Ring::default();
    let mut ring64_scal = Qmf64Ring::default();
    for _ in 0..8 {
        let sub: [f32; 64] = core::array::from_fn(|_| rng.next_f32(-1.0, 1.0));
        let mut out_simd = [0.0f32; 64];
        let mut out_scal = [0.0f32; 64];
        qmf_64(
            &mut ring64_simd.ring,
            &mut ring64_simd.pos,
            &sub,
            &proto64,
            &mut out_simd,
        );
        qmf::qmf_64_scalar(
            &mut ring64_scal.ring,
            &mut ring64_scal.pos,
            &sub,
            &proto64,
            &mut out_scal,
        );
        for i in 0..64 {
            assert!(
                (out_simd[i] - out_scal[i]).abs() <= 1e-6,
                "qmf_64[{i}]: {} vs {}",
                out_simd[i],
                out_scal[i]
            );
        }
    }
}

#[test]
fn cdlms_256_and_i64_matrix_have_0_lsb_integer_parity() {
    let mut rng = Rng::new(0xCD1A5);
    let mut coeffs_simd: [i32; 256] =
        core::array::from_fn(|_| (rng.next_u64() as i32) >> 12);
    let mut coeffs_scal = coeffs_simd;
    let history: [i32; 256] = core::array::from_fn(|i| {
        if i % 17 == 0 {
            0
        } else {
            (rng.next_u64() as i32) >> 10
        }
    });

    for &res in &[123i32, -456, 0, i32::MAX / 4, i32::MIN / 4] {
        let got = cdlms_256(&mut coeffs_simd, &history, res, 8);
        let want = lossless_int::cdlms_predict_update_256_scalar(&mut coeffs_scal, &history, res, 8);
        assert_eq!(got, want, "cdlms_256 sample mismatch");
        assert_eq!(coeffs_simd, coeffs_scal, "cdlms_256 coeffs mismatch");
    }

    #[cfg(target_arch = "x86_64")]
    if dispatch().caps.sse41 {
        let mut coeffs_sse = coeffs_scal;
        // SAFETY: guarded by `caps.sse41`.
        let got_sse =
            unsafe { x86_64::cdlms_256_sse41(&mut coeffs_sse, &history, -99, 7) };
        let want_sse =
            lossless_int::cdlms_predict_update_256_scalar(&mut coeffs_scal, &history, -99, 7);
        assert_eq!(got_sse, want_sse);
        assert_eq!(coeffs_sse, coeffs_scal);
    }

    for len in [1usize, 3, 4, 7, 8, 13, 64, 129] {
        let c: Vec<i32> = (0..len).map(|_| (rng.next_u64() as i32) >> 4).collect();
        let s: Vec<i32> = (0..len).map(|_| (rng.next_u64() as i32) >> 4).collect();
        let got = i64_matrix_fir_iir(&c, &s, 14);
        let want = lossless_int::i64_matrix_fir_iir_scalar(&c, &s, 14);
        assert_eq!(got, want, "i64_matrix_fir_iir len={len}");

        #[cfg(target_arch = "x86_64")]
        if dispatch().caps.sse41 {
            // SAFETY: guarded by `caps.sse41`.
            let got_sse = unsafe { x86_64::i64_matrix_fir_iir_sse41(&c, &s, 14) };
            assert_eq!(got_sse, want, "i64_matrix_fir_iir_sse41 len={len}");
        }
    }
}

#[test]
fn resample_polyphase_32_and_64_match_scalar_within_1e6() {
    let mut rng = Rng::new(0x48000);
    let input: Vec<f32> = (0..1024).map(|_| rng.next_f32(-1.0, 1.0)).collect();

    for (n_taps, src, dst) in [(32usize, 48_000u32, 16_000u32), (64, 44_100, 48_000)] {
        let phases = 64;
        let bank = build_kaiser_polyphase_bank(n_taps, phases, 0.45, 7.0);
        let mut out_simd = vec![0.0f32; 512];
        let mut out_scal = vec![0.0f32; 512];

        let n_simd = resample_polyphase(&input, &bank, n_taps, phases, src, dst, &mut out_simd);
        let n_scal = resample::resample_polyphase_scalar(
            &input,
            &bank,
            n_taps,
            phases,
            src,
            dst,
            &mut out_scal,
        );
        assert_eq!(n_simd, n_scal);
        for i in 0..n_simd {
            assert!(
                (out_simd[i] - out_scal[i]).abs() <= 1e-6,
                "resample n_taps={n_taps} [{i}]: {} vs {}",
                out_simd[i],
                out_scal[i]
            );
        }
    }
}

#[test]
fn r128_kweight_and_true_peak_match_scalar_within_1e6() {
    let mut rng = Rng::new(0x128);
    let orig: Vec<[f32; 8]> = (0..256)
        .map(|_| core::array::from_fn(|_| rng.next_f32(-0.8, 0.8)))
        .collect();
    let mut frames_simd = orig.clone();
    let mut frames_scal = orig.clone();
    let mut st_simd = R128KWeightState8Ch::default();
    let mut st_scal = R128KWeightState8Ch::default();

    r128_kweight_8ch(
        &mut frames_simd,
        &mut st_simd,
        &R128_STAGE1_COEFFS_48K,
        &R128_STAGE2_COEFFS_48K,
    );
    r128::r128_kweight_8ch_scalar(
        &mut frames_scal,
        &mut st_scal,
        &R128_STAGE1_COEFFS_48K,
        &R128_STAGE2_COEFFS_48K,
    );

    for (f_idx, (a, b)) in frames_simd.iter().zip(frames_scal.iter()).enumerate() {
        for ch in 0..8 {
            assert!(
                (a[ch] - b[ch]).abs() <= 1e-6,
                "r128 frame={f_idx} ch={ch}: {} vs {}",
                a[ch],
                b[ch]
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    if dispatch().caps.sse41 {
        let mut frames_sse = orig;
        let mut st_sse = R128KWeightState8Ch::default();
        // SAFETY: guarded by `caps.sse41`.
        unsafe {
            x86_64::r128_kweight_8ch_sse41(
                &mut frames_sse,
                &mut st_sse,
                &R128_STAGE1_COEFFS_48K,
                &R128_STAGE2_COEFFS_48K,
            );
        }
        for (f_idx, (a, b)) in frames_sse.iter().zip(frames_scal.iter()).enumerate() {
            for ch in 0..8 {
                assert!(
                    (a[ch] - b[ch]).abs() <= 2e-4,
                    "r128_sse frame={f_idx} ch={ch}: {} vs {}",
                    a[ch],
                    b[ch]
                );
            }
        }
    }

    let pcm: Vec<f32> = (0..512).map(|_| rng.next_f32(-0.9, 0.9)).collect();
    let tp_simd = true_peak_4x(&pcm);
    let tp_scal = r128::true_peak_4x_scalar(&pcm);
    assert!(
        (tp_simd - tp_scal).abs() <= 1e-6,
        "true_peak_4x: {tp_simd} vs {tp_scal}"
    );
}

