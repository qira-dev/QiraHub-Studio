//! EBU R128 8-lane parallel K-weighting IIR and 4-phase polyphase 4x TruePeak oversampling.

/// Two-stage biquad state for 8 parallel audio channels (SoA `[ch0..ch7]`).
#[repr(C, align(64))]
#[derive(Clone, Debug, Default)]
pub struct R128KWeightState8Ch {
    /// Stage 1 (pre-filter high-shelf) delay z1 per channel.
    pub s1_z1: [f32; 8],
    /// Stage 1 delay z2 per channel.
    pub s1_z2: [f32; 8],
    /// Stage 2 (RLB high-pass) delay z1 per channel.
    pub s2_z1: [f32; 8],
    /// Stage 2 delay z2 per channel.
    pub s2_z2: [f32; 8],
}

/// EBU R128 Stage 1 (high-shelf) & Stage 2 (RLB high-pass) coefficients at 48 kHz.
pub const R128_STAGE1_COEFFS_48K: [f32; 5] = [
    1.535_124_9,
    -2.691_696_2,
    1.198_392_8,
    -1.690_659_3,
    0.732_480_8,
];
/// Stage 2 RLB high-pass coefficients `[b0, b1, b2, a1, a2]` at 48 kHz.
pub const R128_STAGE2_COEFFS_48K: [f32; 5] =
    [1.0, -2.0, 1.0, -1.990_047_5, 0.990_072_25];

/// Standard 48-tap (4 phases x 12 taps) ITU-R BS.1770-4 TruePeak 4x polyphase FIR coefficients.
pub const TRUE_PEAK_4X_TAPS: [[f32; 12]; 4] = [
    [
        0.001_708_984_4,
        -0.029_174_805,
        -0.018_920_898,
        -0.008_300_781,
        0.038_574_22,
        0.971_191_4,
        0.068_847_66,
        -0.027_587_89,
        0.011_474_609,
        -0.004_150_390_6,
        0.001_220_703_1,
        -0.000_244_140_62,
    ],
    [
        -0.000_244_140_62,
        0.001_708_984_4,
        -0.036_865_234,
        -0.010_009_766,
        0.132_080_08,
        0.875_488_3,
        0.167_724_61,
        -0.060_791_016,
        0.025_146_484,
        -0.009_033_203,
        0.002_685_546_9,
        -0.000_488_281_25,
    ],
    [
        -0.000_488_281_25,
        0.002_685_546_9,
        -0.009_033_203,
        0.025_146_484,
        -0.060_791_016,
        0.167_724_61,
        0.875_488_3,
        0.132_080_08,
        -0.010_009_766,
        -0.036_865_234,
        0.001_708_984_4,
        -0.000_244_140_62,
    ],
    [
        -0.000_244_140_62,
        0.001_220_703_1,
        -0.004_150_390_6,
        0.011_474_609,
        -0.027_587_89,
        0.068_847_66,
        0.971_191_4,
        0.038_574_22,
        -0.008_300_781,
        -0.018_920_898,
        -0.029_174_805,
        0.001_708_984_4,
    ],
];

/// 8-lane parallel EBU R128 K-weighting IIR (scalar oracle) over interleaved 8-ch frames.
pub fn r128_kweight_8ch_scalar(
    frames: &mut [[f32; 8]],
    state: &mut R128KWeightState8Ch,
    s1: &[f32; 5],
    s2: &[f32; 5],
) {
    let [b0_1, b1_1, b2_1, a1_1, a2_1] = *s1;
    let [b0_2, b1_2, b2_2, a1_2, a2_2] = *s2;
    for frame in frames.iter_mut() {
        for ch in 0..8 {
            let x = frame[ch];
            let y1 = b0_1.mul_add(x, state.s1_z1[ch]);
            let t1 = b1_1.mul_add(x, state.s1_z2[ch]);
            state.s1_z1[ch] = (-a1_1).mul_add(y1, t1);
            state.s1_z2[ch] = b2_1.mul_add(x, (-a2_1) * y1);

            let y2 = b0_2.mul_add(y1, state.s2_z1[ch]);
            let t2 = b1_2.mul_add(y1, state.s2_z2[ch]);
            state.s2_z1[ch] = (-a1_2).mul_add(y2, t2);
            state.s2_z2[ch] = b2_2.mul_add(y1, (-a2_2) * y2);
            frame[ch] = y2;
        }
    }
}

/// 4-phase polyphase 4x TruePeak oversampling (scalar oracle).
///
/// Returns the maximum absolute peak across all 4 oversampled phases.
#[must_use]
pub fn true_peak_4x_scalar(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut max_peak = 0.0f32;
    for &x in samples {
        let ax = x.abs();
        if ax > max_peak {
            max_peak = ax;
        }
    }
    if samples.len() < 12 {
        return max_peak;
    }
    for win in samples.windows(12) {
        for phase in &TRUE_PEAK_4X_TAPS {
            let mut acc = 0.0f32;
            for i in 0..12 {
                acc += win[i] * phase[i];
            }
            let a = acc.abs();
            if a > max_peak {
                max_peak = a;
            }
        }
    }
    max_peak
}
