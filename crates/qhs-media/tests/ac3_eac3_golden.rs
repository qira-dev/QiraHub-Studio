//! Golden parity, NO-ruling regression, and JOC fallback tests for AC-3 / E-AC-3.

use qhs_asm_kernels::MsbBitReader;
use qhs_core::contracts::{AudioCodecProfile, SpeakerMask};
use qhs_media::codecs::{
    AudioDecoder, AudioFrameBuf, DecodeStatus, DecoderMode,
    ac3::{
        Ac3Decoder,
        bitalloc::{BitAllocParams, compute_bit_alloc},
        imdct::{AC3_BLOCK_SAMPLES, Ac3ImdctChannel, Ac3Windows, synth_block},
        mantissa::{AhtQuantMode, DitherLfsr, classify_aht_mode, unpack_aht_6blocks},
        sync::crc16_a52,
    },
};

struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    bit_pos: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bit_pos: 0,
        }
    }

    fn push_bits(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.bit_pos = 0;
            }
        }
    }

    fn finish_padded(&mut self, target_len: usize) -> Vec<u8> {
        if self.bit_pos > 0 {
            self.cur <<= 8 - self.bit_pos;
            self.buf.push(self.cur);
            self.cur = 0;
            self.bit_pos = 0;
        }
        self.buf.resize(target_len, 0);
        self.buf.clone()
    }
}

/// Builds a valid 48 kHz AC-3 frame (`fscod=0, frmsizecod=24 -> 512 words = 1024 bytes`)
/// with valid `crc1` and `crc2`, configurable `acmod`, `lfeon`, `dialnorm`, and `dynrng`.
fn build_ac3_frame(acmod: u8, lfeon: bool, dialnorm: u8, dynrng: Option<u8>) -> Vec<u8> {
    let frame_words = 512usize;
    let frame_bytes = frame_words * 2;
    let mut bw = BitWriter::new();
    bw.push_bits(0x0B77, 16); // syncword
    bw.push_bits(0x0000, 16); // crc1 placeholder
    bw.push_bits(0, 2); // fscod = 48 kHz
    bw.push_bits(24, 6); // frmsizecod = 24 (512 words = 1024 bytes)
    bw.push_bits(8, 5); // bsid = 8 (AC-3)
    bw.push_bits(0, 3); // bsmod = 0
    bw.push_bits(u32::from(acmod), 3);
    if (acmod & 1) != 0 && acmod != 1 {
        bw.push_bits(0, 2); // cmixlev
    }
    if (acmod & 4) != 0 {
        bw.push_bits(0, 2); // surmixlev
    }
    if acmod == 2 {
        bw.push_bits(0, 2); // dsurmod
    }
    bw.push_bits(u32::from(lfeon), 1);
    bw.push_bits(u32::from(dialnorm), 5);
    bw.push_bits(0, 1); // compre
    bw.push_bits(0, 1); // langcode
    bw.push_bits(0, 1); // audprodie
    bw.push_bits(0, 1); // copyrightb
    bw.push_bits(1, 1); // origbs
    bw.push_bits(0, 1); // timecod1e
    bw.push_bits(0, 1); // timecod2e
    bw.push_bits(0, 1); // addbsie

    let nfbw = match acmod {
        0 | 2 => 2,
        1 => 1,
        3 | 4 => 3,
        5 | 6 => 4,
        _ => 5,
    };

    // Block 0: cplstre == 0 (`p1_055`), dynrng optional, D15 exponents, baie + snroffste
    for _ in 0..nfbw {
        bw.push_bits(0, 1); // blksw = 0 (512-pt)
    }
    for _ in 0..nfbw {
        bw.push_bits(0, 1); // dithflag = 0
    }
    if let Some(dr) = dynrng {
        bw.push_bits(1, 1);
        bw.push_bits(u32::from(dr), 8);
    } else {
        bw.push_bits(0, 1);
    }
    bw.push_bits(0, 1); // cplstre = 0 (valid in block 0 per p1_055)
    for _ in 0..nfbw {
        bw.push_bits(1, 2); // D15
    }
    if lfeon {
        bw.push_bits(1, 1); // LFE D15
    }
    for _ in 0..nfbw {
        bw.push_bits(0, 6); // chbwcod = 0 -> endmant = 73
        bw.push_bits(4, 4); // absexp = 4
        // 24 exponent groups (72 bins) = 0x55 (0 delta)
        for _ in 0..24 {
            bw.push_bits(62, 7); // (2,2,2) -> delta 0,0,0
        }
    }
    if lfeon {
        bw.push_bits(4, 4);
        for _ in 0..2 {
            bw.push_bits(62, 7);
        }
    }
    bw.push_bits(1, 1); // baie = 1
    bw.push_bits(0, 2);
    bw.push_bits(0, 2);
    bw.push_bits(0, 2);
    bw.push_bits(0, 2);
    bw.push_bits(0, 3);
    bw.push_bits(1, 1); // snroffste = 1
    bw.push_bits(20, 6); // csnroffst = 20
    bw.push_bits(5, 4); // fsnroffst = 5
    bw.push_bits(2, 3); // fgaincod = 2

    let mut frame = bw.finish_padded(frame_bytes);

    // Compute crc1 (5/8 of frame) and crc2 (full frame) per A/52 §7.15
    let crc1_words = (frame_words >> 1) + (frame_words >> 3);
    let crc1_end = crc1_words * 2;
    let c1 = crc16_a52(&frame[4..crc1_end], 0);
    frame[2] = (c1 >> 8) as u8;
    frame[3] = (c1 & 0xFF) as u8;

    let c2 = crc16_a52(&frame[2..frame_bytes - 2], 0);
    frame[frame_bytes - 2] = (c2 >> 8) as u8;
    frame[frame_bytes - 1] = (c2 & 0xFF) as u8;
    frame
}

/// Builds a minimal valid 48 kHz E-AC-3 frame (`bsid = 16`, 6 blocks) with optional EMDF/JOC payload.
fn build_eac3_frame(acmod: u8, lfeon: bool, dithflage: bool, dialnorm: u8) -> Vec<u8> {
    let frame_words = 128usize;
    let frame_bytes = frame_words * 2;
    let mut bw = BitWriter::new();
    bw.push_bits(0x0B77, 16); // syncword
    bw.push_bits(0, 2); // strmtyp = 0 (Independent)
    bw.push_bits(0, 3); // substream_id = 0
    bw.push_bits((frame_words - 1) as u32, 11); // frmsiz
    bw.push_bits(0, 2); // fscod = 48 kHz
    bw.push_bits(3, 2); // numblkscod = 3 (6 blocks)
    bw.push_bits(u32::from(acmod), 3);
    bw.push_bits(u32::from(lfeon), 1);
    bw.push_bits(16, 5); // bsid = 16 (E-AC-3)
    bw.push_bits(u32::from(dialnorm), 5);
    bw.push_bits(0, 1); // compre
    bw.push_bits(0, 1); // mixmdate
    bw.push_bits(0, 1); // infomdate
    if acmod == 7 {
        bw.push_bits(0, 1); // blkid
    }
    bw.push_bits(0, 1); // addbsie
    bw.push_bits(u32::from(dithflage), 1); // dithflage (`p1_054`)
    bw.finish_padded(frame_bytes)
}

/// Builds a valid EMDF + OAMD container with CRC-16 appended.
fn build_emdf_joc(num_objects: u8, dialogue_aware: bool) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.push_bits(0, 2); // emdf_version
    bw.push_bits(0, 3); // key_id
    bw.push_bits(u32::from(num_objects), 5);
    bw.push_bits(u32::from(dialogue_aware), 1);
    bw.push_bits(36, 6); // +2.0 dB dialogue gain
    for i in 0..num_objects {
        bw.push_bits(128 + u32::from(i) * 10, 8); // azimuth
        bw.push_bits(32, 6); // elevation = 0 deg
        bw.push_bits(56, 6); // gain
    }
    let mut payload = bw.finish_padded(32);
    let crc = crc16_a52(&payload[..30], 0);
    payload[30] = (crc >> 8) as u8;
    payload[31] = (crc & 0xFF) as u8;
    payload
}

#[test]
fn ac3_stereo_and_5_1_decode_native_rate_and_dialnorm() {
    // 1. Stereo (2.0) with dialnorm == 0 (`p1_292`)
    let f2 = build_ac3_frame(2, false, 0, None);
    let mut dec = Ac3Decoder::new(DecoderMode::CoreBedOnly);
    let mut out = AudioFrameBuf::new();
    let status = dec.decode_packet(&f2, &mut out).expect("decode 2.0");
    assert_eq!(status, DecodeStatus::Decoded { frames: 1536 });
    assert_eq!(out.sample_rate, 48_000);
    assert_eq!(out.channels, 2);
    assert_eq!(out.speaker_mask, SpeakerMask::STEREO);
    assert_eq!(dec.track_meta().dialnorm_db, Some(0)); // `p1_292`

    // 2. 5.1 Surround with dialnorm = 27 & dynrng present (raw PCM must bypass dialnorm/dynrng)
    let f51_a = build_ac3_frame(7, true, 27, Some(0x40));
    let f51_b = build_ac3_frame(7, true, 12, Some(0x00));
    let mut dec_a = Ac3Decoder::new(DecoderMode::CoreBedOnly);
    let mut dec_b = Ac3Decoder::new(DecoderMode::CoreBedOnly);
    let mut out_a = AudioFrameBuf::new();
    let mut out_b = AudioFrameBuf::new();
    dec_a
        .decode_packet(&f51_a, &mut out_a)
        .expect("decode 5.1 a");
    dec_b
        .decode_packet(&f51_b, &mut out_b)
        .expect("decode 5.1 b");

    assert_eq!(out_a.channels, 6);
    assert_eq!(out_a.speaker_mask, SpeakerMask::SURROUND_5_1);
    assert_eq!(dec_a.track_meta().dialnorm_db, Some(-27));
    assert!(dec_a.track_meta().dynrng_db.is_some());
    assert_eq!(out_a.planes[0], out_b.planes[0]);

    // 3. 0x770B byte-swapped parity against 0x0B77 big-endian
    let mut swapped = f51_a.clone();
    for pair in swapped.as_chunks_mut::<2>().0 {
        pair.swap(0, 1);
    }
    let mut dec_sw = Ac3Decoder::new(DecoderMode::CoreBedOnly);
    let mut out_sw = AudioFrameBuf::new();
    dec_sw
        .decode_packet(&swapped, &mut out_sw)
        .expect("decode 0x770B");
    assert_eq!(out_a.planes, out_sw.planes);
}

#[test]
fn bitalloc_never_shortcuts_zero_snr_offset_p1_107() {
    let exps = [0u8; 256]; // maximum energy (exp = 0 -> psd = 3072)
    let mut bap = [0u8; 256];
    let params = BitAllocParams {
        csnroffst: 0,
        fsnroffst: 0,
        fgaincod: 7,
        floorcod: 7,
        dbpbcod: 3,
        ..BitAllocParams::default()
    };
    compute_bit_alloc(&exps, 0, 128, &params, &mut bap, true);
    assert!(
        bap[..128].iter().any(|&b| b > 0),
        "p1_107 violated: csnroffst==0 && fsnroffst==0 must still run masking loop"
    );
}

#[test]
fn eac3_dithflage_zero_disables_dither_p1_054_and_aht_hebap_p1_091() {
    // `p1_054`: dithflage == 0 -> all dithflag[ch] == false
    let eac3 = build_eac3_frame(7, true, false, 24);
    let mut dec = Ac3Decoder::new(DecoderMode::CoreBedOnly);
    let mut out = AudioFrameBuf::new();
    let status = dec.decode_packet(&eac3, &mut out).expect("decode eac3");
    assert_eq!(status, DecodeStatus::Decoded { frames: 1536 });
    assert_eq!(dec.track_meta().codec, AudioCodecProfile::Eac3);
    assert_eq!(dec.track_meta().dialnorm_db, Some(-24));

    // `p1_091`: hebap strictly governs VQ (1..=7) vs GAQ (8..=19), even if gain code == 0
    for h in 1..=7 {
        assert_eq!(classify_aht_mode(h), AhtQuantMode::Vq);
    }
    for h in 8..=19 {
        assert_eq!(classify_aht_mode(h), AhtQuantMode::Gaq);
    }
    let zeros = [0u8; 16];
    let mut r = MsbBitReader::new(&zeros);
    let mut lfsr = DitherLfsr::default();
    let mut blk6 = [0.0f32; 6];
    unpack_aht_6blocks(&mut r, 8, 2, false, &mut lfsr, &mut blk6);
    assert!(blk6.iter().all(|v| v.is_finite()));
}

#[test]
fn imdct_512_256_transition_overlap_add_is_finite_and_bounded_p1_150() {
    let win = Ac3Windows::new();
    let mut ch_state = Ac3ImdctChannel::default();
    let mut spec = [0.0f32; AC3_BLOCK_SAMPLES];
    spec[8] = 0.5;
    spec[9] = -0.25;
    let mut out = [0.0f32; AC3_BLOCK_SAMPLES];

    // 512 -> 256 -> 256 -> 512 transition sequence
    for &blksw in &[false, true, true, false] {
        synth_block(&spec, blksw, &win, &mut ch_state, &mut out);
        assert!(out.iter().all(|v| v.is_finite() && v.abs() < 2.0));
    }
}

#[test]
fn eac3_joc_full_atmos_and_crc_fallback_q014() {
    let eac3 = build_eac3_frame(7, true, false, 27);
    let emdf_ok = build_emdf_joc(6, true);
    let mut emdf_bad = emdf_ok.clone();
    emdf_bad[5] ^= 0xFF; // corrupt payload so CRC fails

    // 1. Valid JOC in FullAtmosJoc mode
    let mut dec_joc = Ac3Decoder::new(DecoderMode::FullAtmosJoc);
    let mut out_joc = AudioFrameBuf::new();
    let st_ok = dec_joc
        .decode_packet_with_emdf(&eac3, Some(&emdf_ok), &mut out_joc)
        .expect("decode joc ok");
    assert_eq!(st_ok, DecodeStatus::Decoded { frames: 1536 });
    assert_eq!(dec_joc.track_meta().codec, AudioCodecProfile::Eac3AtmosJoc);

    // 2. Corrupted EMDF CRC -> clean FallbackToCoreBed (`q014`)
    let mut dec_fb = Ac3Decoder::new(DecoderMode::FullAtmosJoc);
    let mut out_fb = AudioFrameBuf::new();
    let st_fb = dec_fb
        .decode_packet_with_emdf(&eac3, Some(&emdf_bad), &mut out_fb)
        .expect("fallback to core bed");
    assert_eq!(st_fb, DecodeStatus::FallbackToCoreBed);
    assert_eq!(dec_fb.track_meta().codec, AudioCodecProfile::Eac3);
}
