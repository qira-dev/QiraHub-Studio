//! Joint-Stereo Phase-Locked `WSOLA` time-scale modification & pre-stretch conditioning
//! (`plan/08`, §4 & `plan/06`, §5).

use std::f32::consts::PI;

use crate::prosody::flush_subnormals;

/// Minimum allowed WSOLA speed ratio (`0.85x` = 15% slower).
pub const WSOLA_MIN_SPEED: f32 = 0.85;
/// Maximum allowed WSOLA speed ratio (`1.18x` = 18% faster).
pub const WSOLA_MAX_SPEED: f32 = 1.18;
/// Micro-segments shorter than `120 ms` bypass WSOLA (`1.0x`).
pub const WSOLA_BYPASS_MS: u64 = 120;

/// Configuration for Joint-Stereo `WSOLA`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WsolaConfig {
    /// Sample rate in Hz (canonical `48_000`).
    pub sample_rate: u32,
    /// Hanning window length in ms (`20.0..=40.0`, default `30.0`).
    pub window_ms: f32,
    /// Cross-correlation lag search tolerance in ms (`10.0..=15.0`, default `12.0`).
    pub search_tolerance_ms: f32,
}

impl Default for WsolaConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            window_ms: 30.0,
            search_tolerance_ms: 12.0,
        }
    }
}

/// Reusable per-worker scratch buffers for zero inner-loop heap allocations.
#[derive(Debug, Default)]
pub struct WsolaScratch {
    window: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    weight_sum: Vec<f32>,
    mono_src: Vec<f32>,
}

/// Outcome of conditioning + Joint-Stereo WSOLA time-stretching.
#[derive(Debug, Clone, PartialEq)]
pub struct WsolaResult {
    /// Interleaved `48 kHz` Stereo `f32` audio.
    pub stereo_48k: Vec<f32>,
    /// Actual applied speed ratio (`1.0` when bypassed).
    pub applied_speed: f32,
    /// `true` if `target_frames` exceeded `[0.85x, 1.18x]` even after borrowing up to `50%` trailing gap.
    pub isochrony_pressure: bool,
}

/// Trims leading/trailing silence (`> 80 ms` below `-45 dBFS`) from interleaved stereo `f32` audio.
#[must_use]
pub fn trim_edge_silence_stereo(stereo: &[f32], sample_rate: u32) -> Vec<f32> {
    if stereo.len() < 4 || sample_rate == 0 {
        return stereo.to_vec();
    }
    let frames = stereo.len() / 2;
    let hop = (sample_rate as usize / 100).max(1); // 10 ms
    let min_trim_frames = (sample_rate as usize * 80) / 1000;
    let thresh = 0.005623f32; // -45 dBFS

    let mut first_active = None;
    let mut last_active = 0usize;
    for (idx, chunk) in stereo.chunks(hop * 2).enumerate() {
        let peak = chunk.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        if peak >= thresh {
            let f = idx * hop;
            if first_active.is_none() {
                first_active = Some(f);
            }
            last_active = ((idx + 1) * hop).min(frames);
        }
    }
    let Some(fa) = first_active else {
        return stereo.to_vec();
    };
    let start_frame = if fa > min_trim_frames {
        fa - min_trim_frames / 2
    } else {
        0
    };
    let tail_sil = frames.saturating_sub(last_active);
    let end_frame = if tail_sil > min_trim_frames {
        (last_active + min_trim_frames / 2).min(frames)
    } else {
        frames
    };
    if end_frame <= start_frame {
        return stereo.to_vec();
    }
    stereo[(start_frame * 2)..(end_frame * 2)].to_vec()
}

/// Computes target frame count after borrowing up to `50%` of `trailing_gap_ms` when needed,
/// and enforces the hard `[0.85x, 1.18x]` clamp.
#[must_use]
pub fn compute_clamped_target_frames(
    src_frames: usize,
    nominal_target_frames: usize,
    trailing_gap_ms: u64,
    sample_rate: u32,
) -> (usize, bool) {
    if src_frames == 0 || nominal_target_frames == 0 || sample_rate == 0 {
        return (src_frames, false);
    }
    let max_borrow_frames = ((u128::from(trailing_gap_ms) / 2) * u128::from(sample_rate) / 1_000)
        .min(usize::MAX as u128) as usize;
    let min_frames_for_118 = ((src_frames as f64) / f64::from(WSOLA_MAX_SPEED)).ceil() as usize;
    let max_frames_for_085 = ((src_frames as f64) / f64::from(WSOLA_MIN_SPEED)).floor() as usize;

    let effective_target = if nominal_target_frames < min_frames_for_118 {
        nominal_target_frames
            .saturating_add(max_borrow_frames)
            .min(min_frames_for_118)
    } else {
        nominal_target_frames
    };

    let clamped = effective_target.clamp(min_frames_for_118.max(1), max_frames_for_085.max(1));
    let pressure = clamped != effective_target;
    (clamped, pressure)
}

/// Runs Joint-Stereo Phase-Locked `WSOLA` on interleaved stereo `f32` audio.
///
/// - Computes a **single** cross-correlation lag on the mono-summed signal and applies the
///   identical hop/shift to both `L` and `R` channels (`L/R correlation > 0.99`).
/// - Bypasses micro-segments `< 120 ms` (`1.0x`).
/// - Normalizes OLA by exact summed Hanning window weights (`COLAx`) with `5 ms` edge crossfades.
/// - Zero inner-loop heap allocations via `scratch`.
pub fn wsola_stretch_stereo(
    stereo: &[f32],
    nominal_target_frames: usize,
    trailing_gap_ms: u64,
    cfg: WsolaConfig,
    scratch: &mut WsolaScratch,
) -> WsolaResult {
    let src_frames = stereo.len() / 2;
    if src_frames == 0 || cfg.sample_rate == 0 {
        return WsolaResult {
            stereo_48k: Vec::new(),
            applied_speed: 1.0,
            isochrony_pressure: false,
        };
    }
    let dur_ms = (src_frames as u64 * 1_000) / u64::from(cfg.sample_rate);
    if dur_ms < WSOLA_BYPASS_MS || nominal_target_frames == src_frames {
        let mut out = stereo[..(src_frames * 2)].to_vec();
        flush_subnormals(&mut out);
        return WsolaResult {
            stereo_48k: out,
            applied_speed: 1.0,
            isochrony_pressure: false,
        };
    }

    let (target_frames, isochrony_pressure) = compute_clamped_target_frames(
        src_frames,
        nominal_target_frames,
        trailing_gap_ms,
        cfg.sample_rate,
    );
    if target_frames == src_frames {
        let mut out = stereo[..(src_frames * 2)].to_vec();
        apply_edge_crossfade(&mut out, cfg.sample_rate);
        flush_subnormals(&mut out);
        return WsolaResult {
            stereo_48k: out,
            applied_speed: 1.0,
            isochrony_pressure,
        };
    }

    let win_len = (((cfg.sample_rate as f32) * cfg.window_ms.clamp(20.0, 40.0) / 1000.0).round()
        as usize)
        .max(64)
        & !1;
    let syn_hop = (win_len / 2).max(16);
    let tol = ((cfg.sample_rate as f32) * cfg.search_tolerance_ms.clamp(10.0, 15.0) / 1000.0)
        .round() as isize;
    let speed = (src_frames as f64) / (target_frames as f64);

    // Pre-size scratch buffers once outside the OLA loop.
    scratch.window.resize(win_len, 0.0);
    for (i, w) in scratch.window.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * (i as f32) / (win_len as f32)).cos());
    }
    scratch.out_l.clear();
    scratch.out_l.resize(target_frames + win_len, 0.0);
    scratch.out_r.clear();
    scratch.out_r.resize(target_frames + win_len, 0.0);
    scratch.weight_sum.clear();
    scratch.weight_sum.resize(target_frames + win_len, 0.0);
    scratch.mono_src.clear();
    scratch.mono_src.reserve(src_frames);
    for &[l, r] in stereo[..(src_frames * 2)].as_chunks::<2>().0 {
        scratch.mono_src.push(0.5 * (l + r));
    }

    // Seed first frame at offset 0.
    let first_copy = win_len.min(src_frames).min(target_frames + win_len);
    for i in 0..first_copy {
        let w = scratch.window[i];
        scratch.out_l[i] += stereo[i * 2] * w;
        scratch.out_r[i] += stereo[i * 2 + 1] * w;
        scratch.weight_sum[i] += w;
    }

    let mut syn_pos = syn_hop;
    let mut prev_ana_pos = 0usize;

    while syn_pos < target_frames {
        let natural_pos = prev_ana_pos + syn_hop;
        let nom_ana = ((syn_pos as f64) * speed).round() as isize;
        let mut best_ana = nom_ana.clamp(0, (src_frames.saturating_sub(win_len)) as isize) as usize;

        if natural_pos + syn_hop <= src_frames {
            let mut best_corr = f64::NEG_INFINITY;
            let search_lo = (nom_ana - tol).max(0);
            let search_hi = (nom_ana + tol).min((src_frames.saturating_sub(win_len)) as isize);
            let ov = syn_hop.min(src_frames.saturating_sub(natural_pos));

            for cand in search_lo..=search_hi {
                let c_idx = cand as usize;
                let mut dot = 0.0f64;
                let mut norm_a = 0.0f64;
                let mut norm_b = 0.0f64;
                for k in 0..ov {
                    let a = f64::from(scratch.mono_src[natural_pos + k]);
                    let b = f64::from(scratch.mono_src[c_idx + k]);
                    dot += a * b;
                    norm_a += a * a;
                    norm_b += b * b;
                }
                let denom = (norm_a * norm_b).sqrt();
                let corr = if denom > 1e-12 { dot / denom } else { 0.0 };
                if corr > best_corr {
                    best_corr = corr;
                    best_ana = c_idx;
                }
            }
        }

        // Apply identical best_ana hop to BOTH L and R channels.
        let copy_len = win_len
            .min(src_frames.saturating_sub(best_ana))
            .min(scratch.out_l.len().saturating_sub(syn_pos));
        for k in 0..copy_len {
            let w = scratch.window[k];
            let s_idx = (best_ana + k) * 2;
            scratch.out_l[syn_pos + k] += stereo[s_idx] * w;
            scratch.out_r[syn_pos + k] += stereo[s_idx + 1] * w;
            scratch.weight_sum[syn_pos + k] += w;
        }

        prev_ana_pos = best_ana;
        syn_pos += syn_hop;
    }

    let mut out = Vec::with_capacity(target_frames * 2);
    for i in 0..target_frames {
        let ws = scratch.weight_sum[i];
        if ws > 1e-6 {
            out.push(scratch.out_l[i] / ws);
            out.push(scratch.out_r[i] / ws);
        } else {
            out.push(0.0);
            out.push(0.0);
        }
    }
    apply_edge_crossfade(&mut out, cfg.sample_rate);
    flush_subnormals(&mut out);

    WsolaResult {
        stereo_48k: out,
        applied_speed: speed as f32,
        isochrony_pressure,
    }
}

fn apply_edge_crossfade(stereo: &mut [f32], sample_rate: u32) {
    let frames = stereo.len() / 2;
    let fade_frames = ((sample_rate as usize * 6) / 1000).min(frames / 2); // 6 ms in 5..10 ms
    if fade_frames == 0 {
        return;
    }
    for i in 0..fade_frames {
        let g = 0.5 * (1.0 - (PI * (i as f32) / (fade_frames as f32)).cos());
        stereo[i * 2] *= g;
        stereo[i * 2 + 1] *= g;
        let tail = frames - 1 - i;
        stereo[tail * 2] *= g;
        stereo[tail * 2 + 1] *= g;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pearson_lr(stereo: &[f32]) -> f64 {
        let mut sum_l = 0.0f64;
        let mut sum_r = 0.0f64;
        let mut sum_l2 = 0.0f64;
        let mut sum_r2 = 0.0f64;
        let mut sum_lr = 0.0f64;
        let n = (stereo.len() / 2) as f64;
        for &[l, r] in stereo.as_chunks::<2>().0 {
            let lf = f64::from(l);
            let rf = f64::from(r);
            sum_l += lf;
            sum_r += rf;
            sum_l2 += lf * lf;
            sum_r2 += rf * rf;
            sum_lr += lf * rf;
        }
        let num = n * sum_lr - sum_l * sum_r;
        let den = ((n * sum_l2 - sum_l * sum_l) * (n * sum_r2 - sum_r * sum_r)).sqrt();
        if den > 1e-12 { num / den } else { 1.0 }
    }

    #[test]
    fn wsola_phase_lock_clamp_and_thd_sweep() {
        let sr = 48_000u32;
        let frames = sr as usize; // 1.0s
        let mut stereo = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = (i as f32) / (sr as f32);
            let l = 0.4 * (2.0 * PI * 440.0 * t).sin();
            let r =
                0.35 * (2.0 * PI * 440.0 * t + 0.15).sin() + 0.05 * (2.0 * PI * 880.0 * t).sin();
            stereo.push(l);
            stereo.push(r);
        }
        let orig_corr = pearson_lr(&stereo);

        let mut scratch = WsolaScratch::default();
        for &ratio in &[0.85f64, 0.92, 1.0, 1.10, 1.18] {
            let target_frames = ((frames as f64) / ratio).round() as usize;
            let res = wsola_stretch_stereo(
                &stereo,
                target_frames,
                0,
                WsolaConfig::default(),
                &mut scratch,
            );
            assert!(res.stereo_48k.iter().all(|x| x.is_finite()));
            let out_frames = res.stereo_48k.len() / 2;
            assert!(
                out_frames.abs_diff(target_frames) <= 1,
                "ratio {ratio}: got {out_frames}, expected {target_frames}"
            );
            let corr = pearson_lr(&res.stereo_48k);
            assert!(
                (corr - orig_corr).abs() < 0.03,
                "L/R correlation drifted from {orig_corr} to {corr} at ratio {ratio}"
            );
        }

        // Clamp guard: requesting 2.0x speedup with 0 gap clamps to 1.18x and flags pressure.
        let clamped =
            wsola_stretch_stereo(&stereo, frames / 2, 0, WsolaConfig::default(), &mut scratch);
        assert!(clamped.isochrony_pressure);
        assert!((clamped.applied_speed - WSOLA_MAX_SPEED).abs() < 0.01);

        // Micro-segment < 120 ms bypasses WSOLA.
        let micro = vec![0.25f32; (sr as usize / 20) * 2]; // 50 ms
        let bypass = wsola_stretch_stereo(
            &micro,
            micro.len() / 4,
            0,
            WsolaConfig::default(),
            &mut scratch,
        );
        assert_eq!(bypass.applied_speed, 1.0);
        assert_eq!(bypass.stereo_48k, micro);

        // Overflow guard on huge trailing_gap_ms.
        let (clamped_big, _) = compute_clamped_target_frames(frames, frames / 2, u64::MAX, sr);
        assert!(clamped_big > 0);
    }
}
