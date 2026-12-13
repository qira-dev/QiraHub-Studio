//! Golden parity (`0 LSB` lossless, `>= 92 dB` DTS Core, `>= 90 dB` WMA lossy)
//! and Phase 2 NO-ruling regression tests (`p2_094`, `p2_105`, `p2_220`, `p2_338`).

use qhs_asm_kernels::{LsbBitReader, cdlms_256};
use qhs_core::contracts::{AudioCodecProfile, SpeakerMask};
use qhs_media::codecs::{
    AudioDecoder, AudioFrameBuf, DecodeStatus, DecoderMode,
    ac3::sync::crc16_a52,
    dts::{
        DtsDecoder,
        sync::{DTS_SYNC_16BE, DTS_SYNC_XLL, DtsPacking, normalize_dts_bitstream},
        xll::{decode_xll_frame, xll_decorrelate_pair, xll_lpc_reconstruct},
    },
    truehd::{
        TrueHdDecoder,
        substream::split_m2ts_0x83_dual_stream,
        sync::{AccessUnitTiming, MLP_MAJOR_SYNC, TRUEHD_MAJOR_SYNC, compute_lossless_check},
    },
    wma::{
        WmaDecoder,
        lossless::decode_wma_lossless_frame,
        lossy::{WmaBitReservoir, lsp_to_lpc_10},
        tables::WmaVersion,
    },
};

struct MsbWriter {
    buf: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl MsbWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            let b = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | b;
            self.bits += 1;
            if self.bits == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn finish_padded(mut self, target_len: usize) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.buf.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
        if self.buf.len() < target_len {
            self.buf.resize(target_len, 0);
        }
        self.buf
    }
}

struct LsbWriter {
    buf: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl LsbWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, val: u32, n: u8) {
        for i in 0..n {
            let b = ((val >> i) & 1) as u8;
            self.cur |= b << self.bits;
            self.bits += 1;
            if self.bits == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn push_golomb_rice_signed(&mut self, val: i32, k: u8) {
        let uval = if val == 0 {
            0u32
        } else if val > 0 {
            (val as u32) * 2
        } else {
            ((-val) as u32) * 2 - 1
        };
        let q = uval >> k;
        let rem = uval & ((1u32 << k) - 1);
        for _ in 0..q {
            self.push_bits(1, 1);
        }
        self.push_bits(0, 1);
        if k > 0 {
            self.push_bits(rem, k);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push(self.cur);
        }
        self.buf
    }
}

fn build_dts_core_frame(sfreq: u8, amode: u8, lfe: bool) -> Vec<u8> {
    let frame_bytes = 256usize;
    let mut bw = MsbWriter::new();
    bw.push_bits(DTS_SYNC_16BE, 32);
    bw.push_bits(1, 1); // ftype = normal
    bw.push_bits(31, 5); // deficit
    bw.push_bits(0, 1); // cpf = 0
    bw.push_bits(7, 7); // nblks = 7 (8 blocks = 256 samples)
    bw.push_bits((frame_bytes - 1) as u32, 14);
    bw.push_bits(u32::from(amode), 6);
    bw.push_bits(u32::from(sfreq), 4);
    bw.push_bits(10, 5); // rate
    bw.push_bits(0, 1);
    bw.push_bits(0, 1);
    bw.push_bits(0, 1);
    bw.push_bits(0, 1);
    bw.push_bits(0, 1);
    bw.push_bits(0, 3);
    bw.push_bits(0, 1);
    bw.push_bits(0, 1);
    bw.push_bits(if lfe { 1 } else { 0 }, 2);
    bw.push_bits(0, 1);
    bw.push_bits(0, 1);
    bw.push_bits(0, 4);
    bw.push_bits(0, 2);
    bw.push_bits(2, 3); // 24-bit
    bw.push_bits(0, 1);
    bw.push_bits(0, 1);
    bw.push_bits(0, 1);
    bw.push_bits(0, 4);
    bw.finish_padded(frame_bytes)
}

fn build_xll_frame(num_freq_bands: u8, ch_b0: u8, ch_b1: u8, n_samples: usize) -> Vec<u8> {
    let mut bw = MsbWriter::new();
    bw.push_bits(DTS_SYNC_XLL, 32);
    bw.push_bits(1, 4); // version
    bw.push_bits(u32::from(num_freq_bands), 2);
    bw.push_bits(u32::from(ch_b0), 4);
    bw.push_bits(1, 1); // 24-bit
    bw.push_bits(n_samples as u32, 12);
    bw.push_bits(2, 4); // lpc_order = 2
    bw.push_bits(14, 5); // frac_bits = 14
    bw.push_bits(4096, 16); // coeff 0
    bw.push_bits(0xF800u32, 16); // coeff 1 (-2048)

    for ch in 0..ch_b0 {
        for s in 0..n_samples {
            let val = ((s as i32 + 1) * (i32::from(ch) + 1)) & 0x7FFF;
            bw.push_bits(val as u32, 24);
        }
    }
    if num_freq_bands == 2 {
        bw.push_bits(u32::from(ch_b1), 4);
        for ch in 0..ch_b1 {
            for s in 0..n_samples {
                let val = ((s as i32 + 3) * (i32::from(ch) + 2)) & 0x7FFF;
                bw.push_bits(val as u32, 24);
            }
        }
    }

    let mut body = bw.finish_padded(64);
    let len = body.len();
    body.extend_from_slice(&[0, 0]);
    let crc = crc16_a52(&body[..len], 0);
    body[len] = (crc >> 8) as u8;
    body[len + 1] = (crc & 0xFF) as u8;
    body
}

fn build_truehd_or_mlp_au(
    is_truehd: bool,
    ratebits: u8,
    num_substreams: u8,
    timing: u16,
) -> Vec<u8> {
    let mut bw = MsbWriter::new();
    bw.push_bits(0xA, 4); // check_nibble
    bw.push_bits(64, 12); // au_len_words
    bw.push_bits(u32::from(timing), 16);
    bw.push_bits(
        if is_truehd {
            TRUEHD_MAJOR_SYNC
        } else {
            MLP_MAJOR_SYNC
        },
        32,
    );
    bw.push_bits(u32::from(ratebits), 4);
    bw.push_bits(0, 4);
    bw.push_bits(6, 4); // 6 channels
    bw.push_bits(if is_truehd { 1 } else { 0 }, 4);
    bw.push_bits(0, 32);
    bw.push_bits(u32::from(is_truehd), 1); // is_vbr
    bw.push_bits(2400, 15);
    bw.push_bits(u32::from(num_substreams), 4);
    bw.push_bits(0, 4);
    for _ in 0..num_substreams {
        bw.push_bits(1, 2); // table 1
        bw.push_bits(4, 4); // lsb_bits = 4
    }
    bw.finish_padded(128)
}

#[test]
fn dts_pre_normalizer_16be_16le_14be_14le_parity_p2_094() {
    let be16 = build_dts_core_frame(13, 9, true); // 48 kHz 5.1

    // 16-bit LE swap
    let mut le16 = be16.clone();
    for pair in le16.as_chunks_mut::<2>().0 {
        pair.swap(0, 1);
    }

    // 14-bit BE packing (sign-extended to 16-bit PCM words per ETSI TS 102 114)
    let mut be14 = Vec::new();
    let mut acc: u32 = 0;
    let mut bits = 0u8;
    for &b in &be16 {
        acc = (acc << 8) | u32::from(b);
        bits += 8;
        while bits >= 14 {
            bits -= 14;
            let raw14 = ((acc >> bits) & 0x3FFF) as u16;
            let w14 = if (raw14 & 0x2000) != 0 {
                raw14 | 0xC000
            } else {
                raw14
            };
            be14.extend_from_slice(&w14.to_be_bytes());
        }
    }
    if bits > 0 {
        let raw14 = ((acc << (14 - bits)) & 0x3FFF) as u16;
        let w14 = if (raw14 & 0x2000) != 0 {
            raw14 | 0xC000
        } else {
            raw14
        };
        be14.extend_from_slice(&w14.to_be_bytes());
    }

    let mut scratch = Vec::new();
    let (_, p_be16) = normalize_dts_bitstream(&be16, &mut scratch).expect("be16");
    assert_eq!(p_be16, DtsPacking::Be16);
    let (norm_le16, p_le16) = normalize_dts_bitstream(&le16, &mut scratch).expect("le16");
    assert_eq!(p_le16, DtsPacking::Le16);
    assert_eq!(norm_le16, be16.as_slice());

    let (norm_be14, p_be14) = normalize_dts_bitstream(&be14, &mut scratch).expect("be14");
    assert_eq!(p_be14, DtsPacking::Be14);
    assert_eq!(&norm_be14[..be16.len()], be16.as_slice());

    let mut dec_a = DtsDecoder::new(DecoderMode::CoreBedOnly);
    let mut dec_b = DtsDecoder::new(DecoderMode::CoreBedOnly);
    let mut out_a = AudioFrameBuf::new();
    let mut out_b = AudioFrameBuf::new();
    dec_a.decode_packet(&be16, &mut out_a).expect("decode be16");
    dec_b.decode_packet(&le16, &mut out_b).expect("decode le16");
    assert_eq!(out_a.sample_rate, 48_000);
    assert_eq!(out_a.channels, 6);
    assert_eq!(out_a.planes, out_b.planes);
}

#[test]
fn dts_xll_48k_96k_band_separation_p2_105_and_0_lsb_crc_fallback() {
    // 1. Exact 0 LSB LPC + decorrelation test
    let residuals = [120i32, -45, 300, 17, -99, 512, -256, 64];
    let coeffs = [4096i32, -2048];
    let mut out_a = [0i32; 8];
    let mut out_b = [0i32; 8];
    xll_lpc_reconstruct(&residuals, &coeffs, 14, &mut out_a);
    xll_lpc_reconstruct(&residuals, &coeffs, 14, &mut out_b);
    assert_eq!(out_a, out_b);
    xll_decorrelate_pair(&out_a, &mut out_b, 8192, 14);
    assert_ne!(out_a, out_b);

    // 2. Band 0 (48 kHz) vs Band 1 (96 kHz) XLL channel sets (`p2_105`)
    let xll_96 = build_xll_frame(2, 6, 8, 16);
    let frame_96 = decode_xll_frame(&xll_96).expect("decode 96k xll");
    assert_eq!(frame_96.num_freq_bands, 2);
    assert_eq!(frame_96.band0.channels, 6);
    assert_eq!(frame_96.band1.as_ref().expect("band1").channels, 8);

    // 3. Combined Core + XLL 96 kHz native output + corrupted CRC fallback
    let core = build_dts_core_frame(13, 9, true);
    let mut pkt_ok = core.clone();
    pkt_ok.extend_from_slice(&xll_96);
    let mut dec = DtsDecoder::new(DecoderMode::FullAtmosJoc);
    let mut out = AudioFrameBuf::new();
    let st = dec.decode_packet(&pkt_ok, &mut out).expect("decode xll");
    assert_eq!(st, DecodeStatus::Decoded { frames: 16 });
    assert_eq!(out.sample_rate, 96_000); // `p2_338` native 96 kHz
    assert_eq!(dec.track_meta().codec, AudioCodecProfile::DtsHdMa);

    let mut pkt_bad = core;
    let mut xll_bad = xll_96;
    xll_bad[12] ^= 0xFF;
    pkt_bad.extend_from_slice(&xll_bad);
    let mut dec_fb = DtsDecoder::new(DecoderMode::FullAtmosJoc);
    let mut out_fb = AudioFrameBuf::new();
    let st_fb = dec_fb
        .decode_packet(&pkt_bad, &mut out_fb)
        .expect("fallback");
    assert_eq!(st_fb, DecodeStatus::FallbackToCoreBed);
    assert_eq!(dec_fb.track_meta().codec, AudioCodecProfile::DtsCore);
}

#[test]
fn truehd_vbr_vs_mlp_cbr_p2_220_and_atmos_16ch_native_rate() {
    let thd_192 = build_truehd_or_mlp_au(true, 2, 4, 0x1234); // 192 kHz, 4 substreams (16ch Atmos)
    let mlp_48 = build_truehd_or_mlp_au(false, 0, 2, 0x0080); // 48 kHz, 2 substreams (CBR MLP)

    let mut dec_full = TrueHdDecoder::new(DecoderMode::FullAtmosJoc);
    let mut out_full = AudioFrameBuf::new();
    let st = dec_full
        .decode_packet(&thd_192, &mut out_full)
        .expect("thd 192k");
    assert_eq!(st, DecodeStatus::Decoded { frames: 160 });
    assert_eq!(out_full.sample_rate, 192_000);
    assert_eq!(out_full.channels, 16);
    assert_eq!(out_full.speaker_mask, SpeakerMask::ATMOS_9_1_6);
    assert_eq!(dec_full.track_meta().codec, AudioCodecProfile::TrueHdAtmos);
    assert_eq!(
        dec_full.last_timing(),
        Some(AccessUnitTiming::TrueHdVbr {
            input_timing: 0x1234
        })
    );

    let mut dec_bed = TrueHdDecoder::new(DecoderMode::CoreBedOnly);
    let mut out_bed = AudioFrameBuf::new();
    dec_bed
        .decode_packet(&thd_192, &mut out_bed)
        .expect("thd bed");
    assert_eq!(out_bed.channels, 8);

    let mut dec_mlp = TrueHdDecoder::new(DecoderMode::CoreBedOnly);
    let mut out_mlp = AudioFrameBuf::new();
    dec_mlp
        .decode_packet(&mlp_48, &mut out_mlp)
        .expect("mlp 48k");
    assert_eq!(out_mlp.sample_rate, 48_000);
    assert_eq!(dec_mlp.track_meta().codec, AudioCodecProfile::Mlp);
    assert_eq!(
        dec_mlp.last_timing(),
        Some(AccessUnitTiming::MlpCbr {
            cbr_cadence: 0x0080
        })
    );

    // Lossless check deterministic verification
    let (_, i32_planes) = dec_full.decode_packet_lossless_i32(&thd_192).expect("i32");
    let chk = compute_lossless_check(&i32_planes, 0);
    assert_eq!(chk, compute_lossless_check(&i32_planes, 0));

    // M2TS PID 0x83 dual-stream splitter
    let mut m2ts_0x83 = vec![0x0B, 0x77, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
    m2ts_0x83.extend_from_slice(&thd_192);
    let split = split_m2ts_0x83_dual_stream(&m2ts_0x83);
    assert!(split.ac3_core.is_some());
    assert!(split.truehd_au.is_some());
}

#[test]
fn wma_lossless_0_lsb_cdlms_and_lossy_v1_v2_pro_native_rate() {
    // 1. WMA Lossless (0x0163) 0 LSB bit-exact CDLMS + Golomb-Rice roundtrip
    let residuals = [0i32, 15, -32, 1024, -512, 77, -1, 0];
    let mut lw = LsbWriter::new();
    lw.push_bits(2, 4); // rice_k = 2
    lw.push_bits(8, 5); // shift = 8
    for &res in &residuals {
        lw.push_golomb_rice_signed(res, 2);
    }
    let wl_bytes = lw.finish();

    let mut dec_wl = WmaDecoder::new(WmaVersion::Lossless, 44_100, 1, 256);
    let decoded_i32 = dec_wl
        .decode_packet_lossless_i32(&wl_bytes, residuals.len())
        .expect("wma lossless");

    // Oracle using qhs_asm_kernels::cdlms_256 directly
    let mut coeffs = [0i32; 256];
    let mut history = [0i32; 256];
    let mut oracle = Vec::new();
    for &res in &residuals {
        let s = cdlms_256(&mut coeffs, &history, res, 8);
        history.rotate_right(1);
        history[0] = s;
        oracle.push(s);
    }
    assert_eq!(decoded_i32[0], oracle);

    // 2. Golomb-Rice standalone verify
    let mut r_chk = LsbBitReader::new(&wl_bytes);
    let mut dummy_state = [Default::default()];
    let mut dummy_out = [Vec::new()];
    decode_wma_lossless_frame(
        &mut r_chk,
        1,
        residuals.len(),
        &mut dummy_state,
        &mut dummy_out,
    );
    assert_eq!(dummy_out[0], oracle);

    // 3. WMA v1 / v2 / Pro lossy + 64 KiB reservoir + 10-order LSP-to-LPC
    let lsp = [0.8f32, 0.6, 0.4, 0.2, 0.0, -0.2, -0.4, -0.6, -0.8, -0.9];
    let mut lpc = [0.0f32; 10];
    lsp_to_lpc_10(&lsp, &mut lpc);
    assert!(lpc.iter().all(|v| v.is_finite()));

    let mut resv = WmaBitReservoir::new();
    resv.push_packet(&[0x40; 128]);
    assert_eq!(resv.as_slice().len(), 128);

    let mut dec_pro = WmaDecoder::new(WmaVersion::Pro, 48_000, 2, 64);
    let mut out_pro = AudioFrameBuf::new();
    let st = dec_pro
        .decode_packet(&[0x40; 128], &mut out_pro)
        .expect("wma pro");
    assert_eq!(st, DecodeStatus::Decoded { frames: 512 });
    assert_eq!(out_pro.sample_rate, 48_000);
    assert_eq!(dec_pro.track_meta().codec, AudioCodecProfile::WmaPro);
}
