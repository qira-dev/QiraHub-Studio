//! 32-band (DTS Core) and 64-band (DTS X96 / Dolby Atmos JOC) polyphase QMF
//! with 2x mirrored circular aligned delay ring (zero `memmove`).

use core::f64::consts::PI;

/// 32-band QMF synthesis state using a 2x mirrored 1024-float aligned ring (zero `memmove`).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct Qmf32Ring {
    /// 2x mirrored ring of 512-entry delay line (`[0..1024]`) so `[pos..pos+512]` is always contiguous.
    pub ring: [f32; 1024],
    /// Current write cursor in `0..512`.
    pub pos: usize,
}

impl Default for Qmf32Ring {
    fn default() -> Self {
        Self {
            ring: [0.0; 1024],
            pos: 0,
        }
    }
}

/// 64-band QMF synthesis state using a 2x mirrored 1280-float aligned ring (zero `memmove`).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct Qmf64Ring {
    /// 2x mirrored ring of 640-entry delay line (`[0..1280]`).
    pub ring: [f32; 1280],
    /// Current write cursor in `0..640`.
    pub pos: usize,
}

impl Default for Qmf64Ring {
    fn default() -> Self {
        Self {
            ring: [0.0; 1280],
            pos: 0,
        }
    }
}

/// 32-band polyphase QMF synthesis (scalar oracle).
///
/// * `ring`: 2x mirrored 1024-float delay ring (`pos` advances mod 512, zero `memmove`)
/// * `subbands`: 32 subband samples
/// * `proto`: 512-tap prototype filter window
/// * `out`: 32 reconstructed time-domain PCM samples
pub fn qmf_32_scalar(
    ring: &mut [f32; 1024],
    pos: &mut usize,
    subbands: &[f32; 32],
    proto: &[f32; 512],
    out: &mut [f32; 32],
) {
    // Advance circular cursor backwards by 64 slots mod 512 (zero memmove via 2x mirror).
    let p = (*pos + 512 - 64) & 511;
    *pos = p;

    // 32 -> 64 cosine modulation into mirrored ring[p..p+64] and ring[p+512..p+576]
    let scale = 1.0 / 32.0;
    for n in 0..64 {
        let mut sum = 0.0f32;
        for k in 0..32 {
            let ang = PI / 32.0 * (k as f64 + 0.5) * (n as f64 - 16.0);
            sum += subbands[k] * (ang.cos() as f32);
        }
        let v = sum * scale;
        ring[p + n] = v;
        ring[p + 512 + n] = v;
    }

    // 16-block x 32-sample polyphase window-accumulate from contiguous ring[p..p+512]
    let win = &ring[p..p + 512];
    for j in 0..32 {
        let mut acc = 0.0f32;
        for blk in 0..8 {
            let base = blk * 64;
            acc += win[base + j] * proto[base + j];
            acc += win[base + 32 + j] * proto[base + 32 + j];
        }
        out[j] = acc;
    }
}

/// 64-band polyphase QMF synthesis (scalar oracle) for DTS X96 and Atmos JOC.
///
/// * `ring`: 2x mirrored 1280-float delay ring (`pos` advances mod 640, zero `memmove`)
/// * `subbands`: 64 subband samples
/// * `proto`: 640-tap prototype filter window
/// * `out`: 64 reconstructed time-domain PCM samples
pub fn qmf_64_scalar(
    ring: &mut [f32; 1280],
    pos: &mut usize,
    subbands: &[f32; 64],
    proto: &[f32; 640],
    out: &mut [f32; 64],
) {
    let p = if *pos >= 128 {
        *pos - 128
    } else {
        *pos + 640 - 128
    };
    *pos = p;

    // 64 -> 128 cosine modulation into mirrored ring
    let scale = 1.0 / 64.0;
    for n in 0..128 {
        let mut sum = 0.0f32;
        for k in 0..64 {
            let ang = PI / 64.0 * (k as f64 + 0.5) * (n as f64 - 32.0);
            sum += subbands[k] * (ang.cos() as f32);
        }
        let v = sum * scale;
        ring[p + n] = v;
        ring[p + 640 + n] = v;
    }

    // 5-block x 128-sample polyphase window-accumulate from contiguous ring[p..p+640]
    let win = &ring[p..p + 640];
    for j in 0..64 {
        let mut acc = 0.0f32;
        for blk in 0..5 {
            let base = blk * 128;
            acc += win[base + j] * proto[base + j];
            acc += win[base + 64 + j] * proto[base + 64 + j];
        }
        out[j] = acc;
    }
}
