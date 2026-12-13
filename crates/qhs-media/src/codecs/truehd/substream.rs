//! TrueHD / MLP substream decoder (0/1: 2.0/5.1, 2: 7.1, 3: 16ch Atmos + OAMD)
//! and M2TS PID `0x83` AC-3 + TrueHD dual-stream splitter.

use crate::codecs::{
    DecoderMode,
    ac3::joc::{OamdMetadata, parse_emdf_joc},
    truehd::{
        filter::{MlpChannelFilter, MlpNoiseGen},
        huffman::decode_mlp_residual,
        sync::TrueHdMajorSync,
    },
};
use qhs_asm_kernels::MsbBitReader;

/// Maximum channels across all TrueHD substreams (16ch Atmos 9.1.6).
pub const TRUEHD_MAX_CHANNELS: usize = 16;

/// M2TS PID `0x83` dual-stream split result (AC-3 core + TrueHD extension).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct M2tsDualStreamSplit<'a> {
    /// Embedded AC-3 compatibility core frame slice, if present.
    pub ac3_core: Option<&'a [u8]>,
    /// TrueHD lossless access unit slice, if present.
    pub truehd_au: Option<&'a [u8]>,
}

/// Splits an M2TS PID `0x83` interleaved payload into AC-3 core (`0x0B77`) and TrueHD AU.
#[must_use]
pub fn split_m2ts_0x83_dual_stream(pkt: &[u8]) -> M2tsDualStreamSplit<'_> {
    if pkt.len() < 8 {
        return M2tsDualStreamSplit::default();
    }
    let sync16 = u16::from_be_bytes([pkt[0], pkt[1]]);
    if sync16 == 0x0B77 {
        // Scan for TrueHD Major Sync (0xF8726FBA) after AC-3 core frame.
        let thd_pos = pkt
            .windows(4)
            .position(|w| w == [0xF8, 0x72, 0x6F, 0xBA])
            .map(|p| p.saturating_sub(4));
        match thd_pos {
            Some(pos) if pos >= 8 => M2tsDualStreamSplit {
                ac3_core: Some(&pkt[..pos]),
                truehd_au: Some(&pkt[pos..]),
            },
            _ => M2tsDualStreamSplit {
                ac3_core: Some(pkt),
                truehd_au: None,
            },
        }
    } else {
        M2tsDualStreamSplit {
            ac3_core: None,
            truehd_au: Some(pkt),
        }
    }
}

/// Decodes active TrueHD/MLP substreams into `i32` planar buffers (`0 LSB` bit-exact).
pub fn decode_substreams_i32(
    r: &mut MsbBitReader<'_>,
    hdr: &TrueHdMajorSync,
    mode: DecoderMode,
    filters: &mut [MlpChannelFilter],
    _noise: &mut MlpNoiseGen,
    out_i32: &mut [Vec<i32>],
) -> (u8, Option<OamdMetadata>) {
    let active_channels = match (mode, hdr.num_substreams) {
        (DecoderMode::CoreBedOnly, _) => hdr.channels.min(8),
        (DecoderMode::FullAtmosJoc, 4) => 16,
        (DecoderMode::FullAtmosJoc, _) => hdr.channels,
    };
    let ch_usize = usize::from(active_channels).min(out_i32.len());
    for plane in out_i32.iter_mut().take(ch_usize) {
        plane.resize(hdr.block_size, 0);
        plane.fill(0);
    }

    let mut oamd = None;
    let active_ss = if mode == DecoderMode::CoreBedOnly {
        hdr.num_substreams.min(3)
    } else {
        hdr.num_substreams
    };

    for ss in 0..active_ss {
        if r.bits_remaining() < 8 {
            break;
        }
        let table_id = (r.read_bits(2).unwrap_or(1) as u8).clamp(1, 3);
        let lsb_bits = (r.read_bits(4).unwrap_or(0) as u8).min(16);
        let ch_start = match ss {
            0 => 0,
            1 => 2,
            2 => 6,
            _ => 8,
        };
        let ch_end = match ss {
            0 => 2,
            1 => 6,
            2 => 8,
            _ => 16,
        }
        .min(ch_usize);

        #[allow(clippy::needless_range_loop)]
        for s in 0..hdr.block_size {
            for ch in ch_start..ch_end {
                if r.bits_remaining() < 2 {
                    break;
                }
                let res = decode_mlp_residual(r, table_id, lsb_bits, 0);
                let sample = filters[ch].step(res, &[], &[], 14);
                out_i32[ch][s] = sample;
            }
        }

        // Substream 3 carries optional EMDF/OAMD Atmos object metadata.
        if ss == 3 && mode == DecoderMode::FullAtmosJoc && r.bits_remaining() >= 48 {
            let rem_bytes = r.bits_remaining() / 8;
            let mut emdf_buf = Vec::with_capacity(rem_bytes);
            for _ in 0..rem_bytes {
                if let Some(b) = r.read_bits(8) {
                    emdf_buf.push(b as u8);
                }
            }
            if let Ok((parsed_oamd, _)) = parse_emdf_joc(&emdf_buf) {
                oamd = Some(parsed_oamd);
            }
        }
    }

    (active_channels, oamd)
}
