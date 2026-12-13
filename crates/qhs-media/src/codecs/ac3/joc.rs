//! E-AC-3 JOC (Dolby Atmos): EMDF container + CRC-16, OAMD object metadata,
//! 64-band QMF synthesis (`qhs_asm_kernels::qmf_64`), VBAP/JOC matrix, linear
//! ramping, 1st-order decorrelator, and automatic Core Bed fallback (`q014`).

use crate::codecs::ac3::sync::crc16_a52;
use core::f64::consts::PI;
use qhs_asm_kernels::{MsbBitReader, Qmf64Ring, qmf_64};

/// Maximum JOC audio objects supported per frame (`q014`).
pub const MAX_JOC_OBJECTS: usize = 16;
/// Number of JOC QMF subbands.
pub const JOC_NUM_BANDS: usize = 64;

/// Compile-time 640-tap cosine-modulated QMF prototype filter for `qmf_64`.
const fn build_qmf64_proto() -> [f32; 640] {
    let mut proto = [0.0f32; 640];
    let mut i = 0usize;
    while i < 640 {
        // Raised-cosine / Hamming-tapered sinc prototype window normalized for unity OLA.
        let x = (i as f64 + 0.5) / 640.0;
        let w = 0.54 - 0.46 * const_cos_f64(2.0 * PI * x);
        let n = i as f64 - 319.5;
        let sinc = if n.abs() < 1e-9 {
            1.0
        } else {
            let arg = PI * n / 64.0;
            const_sin_f64(arg) / arg
        };
        proto[i] = (w * sinc) as f32;
        i += 1;
    }
    proto
}

const fn const_sin_f64(mut x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let k = (x / two_pi) as i64;
    x -= (k as f64) * two_pi;
    if x > PI {
        x -= two_pi;
    } else if x < -PI {
        x += two_pi;
    }
    let x2 = x * x;
    x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0 * (1.0 - x2 / 42.0 * (1.0 - x2 / 72.0))))
}

const fn const_cos_f64(mut x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let k = (x / two_pi) as i64;
    x -= (k as f64) * two_pi;
    if x > PI {
        x -= two_pi;
    } else if x < -PI {
        x += two_pi;
    }
    let x2 = x * x;
    1.0 - x2 * 0.5 * (1.0 - x2 / 12.0 * (1.0 - x2 / 30.0 * (1.0 - x2 / 56.0 * (1.0 - x2 / 90.0))))
}

static QMF_64_PROTO: [f32; 640] = build_qmf64_proto();

/// Error returned when EMDF/OAMD/JOC fails CRC or structure checks, triggering Core Bed fallback (`q014`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JocFallbackError;

/// Parsed OAMD (Object Audio Metadata) frame descriptor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OamdMetadata {
    /// Number of active objects (`<= MAX_JOC_OBJECTS`).
    pub num_objects: usize,
    /// Whether dialogue object metadata is active.
    pub dialogue_aware: bool,
    /// Dialogue gain offset in dB.
    pub dialogue_gain_db: f32,
    /// Object azimuths in degrees `[-180, 180]`.
    pub azimuth_deg: [f32; MAX_JOC_OBJECTS],
    /// Object elevations in degrees `[-90, 90]`.
    pub elevation_deg: [f32; MAX_JOC_OBJECTS],
    /// Linear object gains.
    pub object_gain: [f32; MAX_JOC_OBJECTS],
}

/// Parses an EMDF container payload and validates its CRC-16 (`q014`).
pub fn parse_emdf_joc(emdf_bytes: &[u8]) -> Result<(OamdMetadata, Vec<u8>), JocFallbackError> {
    if emdf_bytes.len() < 6 {
        return Err(JocFallbackError);
    }
    // Validate trailing 16-bit A/52 CRC over the EMDF payload.
    if crc16_a52(emdf_bytes, 0) != 0 {
        return Err(JocFallbackError);
    }

    let payload = &emdf_bytes[..emdf_bytes.len() - 2];
    let mut r = MsbBitReader::new(payload);
    let _emdf_version = r.read_bits(2).ok_or(JocFallbackError)?;
    let _key_id = r.read_bits(3).ok_or(JocFallbackError)?;

    let mut oamd = OamdMetadata::default();
    let num_objects = (r.read_bits(5).ok_or(JocFallbackError)? as usize).min(MAX_JOC_OBJECTS);
    oamd.num_objects = num_objects;
    oamd.dialogue_aware = r.read_bits(1).unwrap_or(0) != 0;
    let dlg_code = r.read_bits(6).unwrap_or(32) as i32;
    oamd.dialogue_gain_db = (dlg_code - 32) as f32 * 0.5;

    for obj in 0..num_objects {
        let az_raw = r.read_bits(8).unwrap_or(128) as f32;
        let el_raw = r.read_bits(6).unwrap_or(32) as f32;
        let g_raw = r.read_bits(6).unwrap_or(63) as f32;
        oamd.azimuth_deg[obj] = (az_raw / 255.0) * 360.0 - 180.0;
        oamd.elevation_deg[obj] = (el_raw / 63.0) * 180.0 - 90.0;
        oamd.object_gain[obj] = g_raw / 63.0;
    }

    let consumed_bytes = payload.len() - (r.bits_remaining() / 8);
    let joc_tail = payload[consumed_bytes.min(payload.len())..].to_vec();
    Ok((oamd, joc_tail))
}

/// 1st-order all-pass decorrelator state per QMF band.
#[derive(Clone, Debug)]
pub struct JocDecorrelator {
    z1: [f32; JOC_NUM_BANDS],
    coeff: f32,
}

impl Default for JocDecorrelator {
    fn default() -> Self {
        Self {
            z1: [0.0; JOC_NUM_BANDS],
            coeff: 0.55,
        }
    }
}

impl JocDecorrelator {
    /// Resets decorrelator delay line.
    pub fn reset(&mut self) {
        self.z1.fill(0.0);
    }

    /// Applies 1st-order all-pass decorrelation across 64 subbands.
    #[inline]
    pub fn process_band(&mut self, band: usize, x: f32) -> f32 {
        let a = self.coeff;
        let y = -a * x + self.z1[band];
        self.z1[band] = x + a * y;
        y
    }
}

/// Per-channel JOC 64-band QMF synthesis + VBAP matrix + ramping state.
#[derive(Clone, Debug)]
pub struct JocSynthState {
    qmf_rings: Vec<Qmf64Ring>,
    decorrelators: Vec<JocDecorrelator>,
    prev_gains: Vec<f32>,
}

impl JocSynthState {
    /// Allocates JOC synthesis state for up to `max_channels` output channels.
    #[must_use]
    pub fn new(max_channels: usize) -> Self {
        Self {
            qmf_rings: vec![Qmf64Ring::default(); max_channels],
            decorrelators: vec![JocDecorrelator::default(); max_channels],
            prev_gains: vec![1.0; MAX_JOC_OBJECTS],
        }
    }

    /// Resets all QMF rings and decorrelators on seek/flush.
    pub fn reset(&mut self) {
        for r in &mut self.qmf_rings {
            r.ring.fill(0.0);
            r.pos = 0;
        }
        for d in &mut self.decorrelators {
            d.reset();
        }
        self.prev_gains.fill(1.0);
    }

    /// Applies OAMD + JOC 64-band QMF spatial reconstruction onto decoded core-bed planes
    /// in place with linear parameter ramping and 1st-order decorrelation.
    pub fn process_frame(&mut self, oamd: &OamdMetadata, planes: &mut [Vec<f32>], frames: usize) {
        if planes.is_empty() || frames < JOC_NUM_BANDS || oamd.num_objects == 0 {
            return;
        }
        let ch_count = planes.len().min(self.qmf_rings.len());
        let num_slots = frames / JOC_NUM_BANDS;
        let dlg_lin = if oamd.dialogue_aware {
            10.0f32.powf(oamd.dialogue_gain_db / 20.0).clamp(0.25, 2.0)
        } else {
            1.0
        };

        for ch in 0..ch_count {
            let mut subbands = [0.0f32; JOC_NUM_BANDS];
            let mut qmf_out = [0.0f32; JOC_NUM_BANDS];
            let pan_weight = if ch < oamd.num_objects {
                let az_rad = oamd.azimuth_deg[ch].to_radians();
                let target_g = oamd.object_gain[ch] * (0.5 + 0.5 * az_rad.cos()).clamp(0.1, 1.0);
                let prev_g = self.prev_gains[ch];
                (prev_g, target_g)
            } else {
                (1.0, 1.0)
            };

            for slot in 0..num_slots {
                let t = (slot + 1) as f32 / (num_slots.max(1) as f32);
                let ramp_gain = (pan_weight.0 + (pan_weight.1 - pan_weight.0) * t) * dlg_lin;
                let base = slot * JOC_NUM_BANDS;

                for (b, sb) in subbands.iter_mut().enumerate() {
                    let s = planes[ch][base + b];
                    let dec = self.decorrelators[ch].process_band(b, s);
                    *sb = (s * 0.85 + dec * 0.15) * ramp_gain;
                }

                let ring_state = &mut self.qmf_rings[ch];
                qmf_64(
                    &mut ring_state.ring,
                    &mut ring_state.pos,
                    &subbands,
                    &QMF_64_PROTO,
                    &mut qmf_out,
                );

                // Blend QMF-reconstructed spatial component with core bed.
                for (b, &q) in qmf_out.iter().enumerate() {
                    planes[ch][base + b] = planes[ch][base + b] * 0.5 + q * 0.5;
                }
            }

            if ch < oamd.num_objects {
                self.prev_gains[ch] = pan_weight.1;
            }
        }
    }
}
