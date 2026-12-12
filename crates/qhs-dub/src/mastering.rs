//! EBU R128 integrated loudness (`-16.0 ± 1.0 LUFS`) and `4x` oversampled `5 ms` lookahead
//! true-peak limiter (`-1.0 dBTP` strict ceiling) (`plan/08`, §5).

use qhs_dsp_vad::{DUB_SAMPLE_RATE, flush_subnormals};

/// Target integrated loudness in LUFS (`plan/08`, §5).
pub const EBU_TARGET_LUFS: f32 = -16.0;
/// Allowed integrated loudness tolerance in LU (`±1.0 LU`).
pub const EBU_TOLERANCE_LU: f32 = 1.0;
/// Strict true-peak ceiling in dBTP (`-1.0 dBTP`).
pub const TRUE_PEAK_CEILING_DBTP: f32 = -1.0;
/// Linear amplitude corresponding to `-1.0 dBTP` (`10^(-1/20)`).
pub const TRUE_PEAK_CEILING_LINEAR: f32 = 0.891_250_9;
/// True-peak oversampling factor (`4x`).
pub const LIMITER_OVERSAMPLE_FACTOR: usize = 4;
/// Limiter lookahead in milliseconds (`5.0 ms` = `240` frames @ `48 kHz`).
pub const LIMITER_LOOKAHEAD_MS: f32 = 5.0;

/// Summary report from EBU R128 loudness normalization and true-peak limiting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MasteringReport {
    /// Measured input integrated loudness in LUFS.
    pub input_lufs: f32,
    /// Measured output integrated loudness in LUFS.
    pub output_lufs: f32,
    /// Measured output `4x`-oversampled true peak in dBTP (`<= -1.0`).
    pub true_peak_dbtp: f32,
    /// Linear gain applied before limiting (in dB).
    pub gain_applied_db: f32,
    /// Count of `4x`-oversampled points above `-1.0 dBTP` after limiting (must be `0`).
    pub peaks_above_ceiling: usize,
}

#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// ITU-R BS.1770-4 K-weighting Stage 1 (pre-filter shelf @ 48 kHz) & Stage 2 (RLB high-pass @ 48 kHz).
fn k_weighting_filters_48k() -> (Biquad, Biquad) {
    let stage1 = Biquad {
        b0: 1.535_124_859_586_97,
        b1: -2.691_696_189_406_38,
        b2: 1.198_392_810_852_85,
        a1: -1.690_659_293_182_41,
        a2: 0.732_480_774_215_85,
        z1: 0.0,
        z2: 0.0,
    };
    let stage2 = Biquad {
        b0: 1.0,
        b1: -2.0,
        b2: 1.0,
        a1: -1.990_047_454_833_98,
        a2: 0.990_072_250_366_21,
        z1: 0.0,
        z2: 0.0,
    };
    (stage1, stage2)
}

/// Measures EBU R128 / ITU-R BS.1770-4 gated integrated loudness in LUFS for interleaved `48 kHz` Stereo `f32`.
#[must_use]
pub fn measure_integrated_lufs_stereo(stereo_48k: &[f32]) -> f32 {
    let frames = stereo_48k.len() / 2;
    if frames == 0 {
        return -70.0;
    }

    let (mut l1, mut l2) = k_weighting_filters_48k();
    let (mut r1, mut r2) = k_weighting_filters_48k();

    let mut sq_l = Vec::with_capacity(frames);
    let mut sq_r = Vec::with_capacity(frames);
    for frame in stereo_48k.as_chunks::<2>().0 {
        let xl = if frame[0].is_finite() {
            f64::from(frame[0])
        } else {
            0.0
        };
        let xr = if frame[1].is_finite() {
            f64::from(frame[1])
        } else {
            0.0
        };
        let yl = l2.process(l1.process(xl));
        let yr = r2.process(r1.process(xr));
        sq_l.push(yl * yl);
        sq_r.push(yr * yr);
    }

    // 400 ms blocks (19,200 frames) with 75% overlap (100 ms = 4,800 frames).
    let block_len = (DUB_SAMPLE_RATE as usize * 400) / 1_000;
    let step_len = (DUB_SAMPLE_RATE as usize * 100) / 1_000;
    if frames < block_len {
        let ml = sq_l.iter().sum::<f64>() / frames as f64;
        let mr = sq_r.iter().sum::<f64>() / frames as f64;
        let sum = ml + mr;
        return if sum > 1e-12 {
            (-0.691 + 10.0 * sum.log10()) as f32
        } else {
            -70.0
        };
    }

    let mut block_powers = Vec::new();
    let mut start = 0;
    while start + block_len <= frames {
        let ml = sq_l[start..start + block_len].iter().sum::<f64>() / block_len as f64;
        let mr = sq_r[start..start + block_len].iter().sum::<f64>() / block_len as f64;
        let z_sum = ml + mr;
        if z_sum > 1e-12 {
            let lufs = -0.691 + 10.0 * z_sum.log10();
            if lufs > -70.0 {
                block_powers.push((z_sum, lufs));
            }
        }
        start += step_len;
    }

    if block_powers.is_empty() {
        return -70.0;
    }

    let abs_mean = block_powers.iter().map(|&(z, _)| z).sum::<f64>() / block_powers.len() as f64;
    let rel_threshold = -0.691 + 10.0 * abs_mean.log10() - 10.0;

    let gated: Vec<f64> = block_powers
        .into_iter()
        .filter(|&(_, lufs)| lufs >= rel_threshold)
        .map(|(z, _)| z)
        .collect();
    if gated.is_empty() {
        return -70.0;
    }
    let final_mean = gated.iter().sum::<f64>() / gated.len() as f64;
    (-0.691 + 10.0 * final_mean.log10()) as f32
}

/// Evaluates `4x` cubic Catmull-Rom interpolated sample between `p0, p1, p2, p3` at `t in [0, 1)`.
#[inline]
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

/// Computes the per-frame `4x` oversampled true-peak envelope (max across L/R and 4 sub-phases).
#[must_use]
fn frame_true_peak_4x(stereo_48k: &[f32], frame: usize) -> f32 {
    let frames = stereo_48k.len() / 2;
    let mut peak = 0.0f32;
    for ch in 0..2 {
        let get = |idx: isize| -> f32 {
            if idx < 0 || idx >= frames as isize {
                0.0
            } else {
                let s = stereo_48k[idx as usize * 2 + ch];
                if s.is_finite() { s } else { 0.0 }
            }
        };
        let i = frame as isize;
        let p0 = get(i - 1);
        let p1 = get(i);
        let p2 = get(i + 1);
        let p3 = get(i + 2);
        peak = peak.max(p1.abs());
        for sub in 1..LIMITER_OVERSAMPLE_FACTOR {
            let t = sub as f32 / LIMITER_OVERSAMPLE_FACTOR as f32;
            let interp = catmull_rom(p0, p1, p2, p3, t).abs();
            peak = peak.max(interp);
        }
    }
    peak
}

/// Measures the `4x` oversampled true peak of an interleaved stereo stream in `dBTP`,
/// plus the number of `4x` points exceeding `-1.0 dBTP`.
#[must_use]
pub fn measure_true_peak_dbtp_stereo(stereo_48k: &[f32]) -> (f32, usize) {
    let frames = stereo_48k.len() / 2;
    if frames == 0 {
        return (-120.0, 0);
    }
    let mut max_lin = 0.0f32;
    let mut above_ceiling = 0usize;
    for f in 0..frames {
        let p = frame_true_peak_4x(stereo_48k, f);
        max_lin = max_lin.max(p);
        if p > TRUE_PEAK_CEILING_LINEAR {
            above_ceiling += 1;
        }
    }
    let dbtp = if max_lin > 1e-12 {
        20.0 * max_lin.log10()
    } else {
        -120.0
    };
    (dbtp, above_ceiling)
}

/// Applies EBU R128 loudness normalization (`-16.0 LUFS ± 1.0 LU`) and a `4x` oversampled
/// `5 ms` lookahead true-peak limiter (`-1.0 dBTP` strict ceiling) in-place.
pub fn master_ebu_r128_stereo(stereo_48k: &mut [f32], sample_rate: u32) -> MasteringReport {
    let frames = stereo_48k.len() / 2;
    if frames == 0 {
        return MasteringReport {
            input_lufs: -70.0,
            output_lufs: -70.0,
            true_peak_dbtp: -120.0,
            gain_applied_db: 0.0,
            peaks_above_ceiling: 0,
        };
    }

    for s in stereo_48k.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
    }

    let input_lufs = measure_integrated_lufs_stereo(stereo_48k);
    let mut gain_db = if input_lufs > -65.0 {
        (EBU_TARGET_LUFS - input_lufs).clamp(-24.0, 24.0)
    } else {
        0.0
    };

    // Apply initial loudness gain and up to 1 makeup refinement if limiting pulls LUFS below target.
    for pass in 0..2 {
        let gain_lin = 10.0f32.powf(gain_db / 20.0);
        for s in stereo_48k.iter_mut() {
            *s *= gain_lin;
        }
        apply_lookahead_true_peak_limiter(stereo_48k, sample_rate);

        let cur_lufs = measure_integrated_lufs_stereo(stereo_48k);
        if pass == 0 && input_lufs > -65.0 && (cur_lufs - EBU_TARGET_LUFS).abs() > 0.5 {
            // Undo only if needed? No — apply small incremental trim/makeup and re-limit!
            gain_db = (EBU_TARGET_LUFS - cur_lufs).clamp(-6.0, 6.0);
        } else {
            break;
        }
    }

    flush_subnormals(stereo_48k);
    let output_lufs = measure_integrated_lufs_stereo(stereo_48k);
    let (true_peak_dbtp, peaks_above_ceiling) = measure_true_peak_dbtp_stereo(stereo_48k);
    let total_gain_db = if input_lufs > -65.0 {
        output_lufs - input_lufs
    } else {
        0.0
    };

    MasteringReport {
        input_lufs,
        output_lufs,
        true_peak_dbtp,
        gain_applied_db: total_gain_db,
        peaks_above_ceiling,
    }
}

/// `4x` oversampled `5 ms` lookahead true-peak limiter with strict `-1.0 dBTP` ceiling.
pub fn apply_lookahead_true_peak_limiter(stereo_48k: &mut [f32], sample_rate: u32) {
    let frames = stereo_48k.len() / 2;
    if frames == 0 {
        return;
    }
    let lookahead = ((f64::from(sample_rate) * f64::from(LIMITER_LOOKAHEAD_MS)) / 1_000.0)
        .round()
        .max(1.0) as usize;

    // 1. Compute 4x oversampled true-peak per frame.
    let mut raw_peaks = Vec::with_capacity(frames);
    for f in 0..frames {
        raw_peaks.push(frame_true_peak_4x(stereo_48k, f));
    }

    // 2. Compute required gain per frame, then propagate backwards over the 5 ms lookahead
    //    window + forward smooth release (~50 ms) so every inter-sample peak stays <= ceiling.
    let ceiling = TRUE_PEAK_CEILING_LINEAR * 0.998; // tiny safety margin below -1.0 dBTP
    let mut target_gain = vec![1.0f32; frames];
    for f in 0..frames {
        if raw_peaks[f] > ceiling {
            target_gain[f] = ceiling / raw_peaks[f];
        }
    }

    // Backward lookahead ramp: ensure gain reaches target_gain[k] before frame k arrives.
    let mut lookahead_gain = target_gain.clone();
    for f in (0..frames).rev() {
        let end = (f + lookahead).min(frames - 1);
        let mut min_g = lookahead_gain[f];
        for (offset, &g) in target_gain[f + 1..=end].iter().enumerate() {
            // Linearly ramp into the peak over the 5 ms lookahead window.
            let frac = (offset + 1) as f32 / lookahead as f32;
            let ramped = 1.0 - (1.0 - g) * (1.0 - frac * 0.5);
            min_g = min_g.min(g).min(ramped);
        }
        lookahead_gain[f] = min_g;
    }

    // Forward release smoothing (~50 ms).
    let release_coeff = (-1.0 / (0.050 * sample_rate as f32).max(1.0)).exp();
    let mut env_gain = 1.0f32;
    for f in 0..frames {
        let g = lookahead_gain[f];
        if g < env_gain {
            env_gain = g;
        } else {
            env_gain = release_coeff * env_gain + (1.0 - release_coeff) * g;
            env_gain = env_gain.min(g);
        }
        stereo_48k[f * 2] *= env_gain;
        stereo_48k[f * 2 + 1] *= env_gain;
    }

    // Final hard verification pass on 4x peaks: if any Catmull-Rom overshoot remains,
    // scale down the local 4-frame neighborhood so 0 points ever exceed -1.0 dBTP.
    for f in 0..frames {
        let p = frame_true_peak_4x(stereo_48k, f);
        if p > TRUE_PEAK_CEILING_LINEAR {
            let scale = (TRUE_PEAK_CEILING_LINEAR * 0.995) / p;
            let lo = f.saturating_sub(1);
            let hi = (f + 2).min(frames - 1);
            for k in lo..=hi {
                stereo_48k[k * 2] *= scale;
                stereo_48k[k * 2 + 1] *= scale;
            }
        }
    }
}
