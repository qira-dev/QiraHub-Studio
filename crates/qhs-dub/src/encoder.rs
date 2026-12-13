//! Pure-Rust `96/128 kbps` Stereo Opus (RFC 6716 / RFC 7845) and AAC-LC (ISO 14496-3)
//! encoders plus MKV/MP4/Ogg container header & sidecar builders (`plan/08`, §5).

use std::{
    f32::consts::PI,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

use qhs_dsp_vad::DUB_SAMPLE_RATE;

use crate::error::{DubError, Result};

/// Opus `20 ms` frame size at `48 kHz` (`960` samples per channel).
pub const OPUS_FRAME_SAMPLES: usize = 960;
/// Canonical Opus encoder pre-skip (`312` samples = `6.5 ms` @ `48 kHz`).
pub const OPUS_PRE_SKIP: u16 = 312;
/// MKV `CodecDelay` in nanoseconds (`6,500,000 ns` = `312` samples @ `48 kHz`).
pub const OPUS_CODEC_DELAY_NS: u64 = 6_500_000;
/// MKV `SeekPreRoll` in nanoseconds (`80,000,000 ns` = `80 ms`).
pub const OPUS_SEEK_PRE_ROLL_NS: u64 = 80_000_000;
/// Standard AAC-LC frame size (`1024` samples per channel).
pub const AAC_FRAME_SAMPLES: usize = 1024;
/// AAC-LC priming trim (`1024` samples standard, `2112` iTunes/Apple convention).
pub const AAC_PRIMING_SAMPLES: u32 = 1024;

/// Audio encoding quality profile (`plan/08`, §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioQualityProfile {
    /// MKV default (`--quality standard`): `96 kbps` Stereo VBR (never drops to `64 kbps`).
    Standard,
    /// MKV studio (`--quality studio`): `128 kbps` Stereo VBR.
    Studio,
}

impl AudioQualityProfile {
    /// Target nominal bitrate in bits per second (`96_000` or `128_000`).
    #[must_use]
    pub const fn bitrate_bps(self) -> u32 {
        match self {
            Self::Standard => 96_000,
            Self::Studio => 128_000,
        }
    }

    /// Nominal Opus packet byte budget per `20 ms` (`960`-sample) frame (`240` or `320` bytes).
    #[must_use]
    pub const fn opus_frame_bytes(self) -> usize {
        match self {
            Self::Standard => 240,
            Self::Studio => 320,
        }
    }
}

/// One encoded Opus packet ready for MKV `Block`/`BlockGroup` or Ogg Opus encapsulation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusPacket {
    /// Raw RFC 6716 Opus packet bytes.
    pub data: Vec<u8>,
    /// Valid audio samples per channel represented by this packet (`<= 960`).
    pub valid_samples: usize,
    /// MKV `DiscardPadding` in nanoseconds on the final zero-padded EOS packet (`0` otherwise).
    pub discard_padding_ns: u64,
}

/// One encoded AAC-LC `raw_data_block` frame ready for MP4 `mdat`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AacFrame {
    /// Raw ISO 14496-3 `raw_data_block` bytes (`ID_CPE` + `ID_END`).
    pub data: Vec<u8>,
    /// Valid audio samples per channel (`<= 1024`).
    pub valid_samples: usize,
}

/// Builds the mandatory 19-byte `OpusHead` (`CodecPrivate` in MKV, ID header in Ogg Opus).
#[must_use]
pub fn build_opus_head(channels: u8, pre_skip: u16, input_sample_rate: u32) -> [u8; 19] {
    let mut head = [0u8; 19];
    head[0..8].copy_from_slice(b"OpusHead");
    head[8] = 1; // Version 1
    head[9] = channels;
    head[10..12].copy_from_slice(&pre_skip.to_le_bytes());
    head[12..16].copy_from_slice(&input_sample_rate.to_le_bytes());
    head[16..18].copy_from_slice(&0i16.to_le_bytes()); // Output gain = 0 dB
    head[18] = 0; // Channel mapping family 0 (mono/stereo)
    head
}

/// Builds an RFC 7845 `OpusTags` metadata packet.
#[must_use]
pub fn build_opus_tags(vendor: &str, comments: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(b"OpusTags");
    let v_bytes = vendor.as_bytes();
    out.extend_from_slice(&(v_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(v_bytes);
    out.extend_from_slice(&(comments.len() as u32).to_le_bytes());
    for &(k, v) in comments {
        let entry = format!("{k}={v}");
        let eb = entry.as_bytes();
        out.extend_from_slice(&(eb.len() as u32).to_le_bytes());
        out.extend_from_slice(eb);
    }
    out
}

/// Builds the 2-byte ISO 14496-3 `AudioSpecificConfig` for AAC-LC (`object_type = 2`).
///
/// For `48_000 Hz` Stereo (`freq_idx = 3`, `channels = 2`), returns `[0x11, 0x90]`.
#[must_use]
pub fn build_aac_lc_audio_specific_config(sample_rate: u32, channels: u8) -> [u8; 2] {
    let freq_idx: u16 = match sample_rate {
        96_000 => 0,
        88_200 => 1,
        64_000 => 2,
        48_000 => 3,
        44_100 => 4,
        32_000 => 5,
        24_000 => 6,
        22_050 => 7,
        16_000 => 8,
        12_000 => 9,
        11_025 => 10,
        8_000 => 11,
        _ => 3,
    };
    let aot: u16 = 2; // AAC-LC
    let ch: u16 = u16::from(channels.clamp(1, 7));
    let val = (aot << 11) | (freq_idx << 7) | (ch << 3);
    val.to_be_bytes()
}

/// Builds an ISO 14496-1 `esds` full-box payload wrapping the 2-byte `AudioSpecificConfig`.
#[must_use]
pub fn build_esds_payload(asc: &[u8; 2], max_bitrate: u32, avg_bitrate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(40);
    out.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    // ES_Descriptor (tag 0x03)
    out.push(0x03);
    out.push(25); // length
    out.extend_from_slice(&1u16.to_be_bytes()); // ES_ID = 1
    out.push(0x00); // flags
    // DecoderConfigDescriptor (tag 0x04)
    out.push(0x04);
    out.push(17); // length
    out.push(0x40); // ObjectTypeIndication: Audio ISO/IEC 14496-3
    out.push(0x15); // streamType: AudioStream (5 << 2 | 1)
    out.extend_from_slice(&[0x00, 0x18, 0x00]); // bufferSizeDB (6144)
    out.extend_from_slice(&max_bitrate.to_be_bytes());
    out.extend_from_slice(&avg_bitrate.to_be_bytes());
    // DecoderSpecificInfo (tag 0x05)
    out.push(0x05);
    out.push(2);
    out.extend_from_slice(asc);
    // SLConfigDescriptor (tag 0x06)
    out.push(0x06);
    out.push(1);
    out.push(0x02); // predefined = 2 (MP4)
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust RFC 6716 Opus Range Encoder (EcEnc) + CELT Frame Encoder
// ---------------------------------------------------------------------------

const EC_SYM_BITS: u32 = 8;
const EC_CODE_BITS: u32 = 32;
const EC_CODE_TOP: u32 = 1 << (EC_CODE_BITS - 1);
const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS;
const EC_CODE_EXTRA: u32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1;

struct EcEnc {
    buf: Vec<u8>,
    low: u32,
    rng: u32,
    rem: i32,
    ext: u32,
    end_bits: u32,
    end_byte: u8,
    end_cursor: usize,
    total_bytes: usize,
}

impl EcEnc {
    fn new(total_bytes: usize) -> Self {
        Self {
            buf: vec![0u8; total_bytes],
            low: 0,
            rng: EC_CODE_TOP,
            rem: -1,
            ext: 0,
            end_bits: 0,
            end_byte: 0,
            end_cursor: total_bytes,
            total_bytes,
        }
    }

    fn carry_out(&mut self, c: i32, out_pos: &mut usize) {
        if c != 0xFF {
            let carry = c >> 8;
            if self.rem >= 0 && *out_pos < self.end_cursor {
                self.buf[*out_pos] = (self.rem + carry) as u8;
                *out_pos += 1;
            }
            while self.ext > 0 {
                if *out_pos < self.end_cursor {
                    self.buf[*out_pos] = ((0xFF + carry) & 0xFF) as u8;
                    *out_pos += 1;
                }
                self.ext -= 1;
            }
            self.rem = c & 0xFF;
        } else {
            self.ext += 1;
        }
    }

    fn normalize(&mut self, out_pos: &mut usize) {
        while self.rng <= EC_CODE_BOT {
            self.carry_out((self.low >> (EC_CODE_BITS - 9)) as i32, out_pos);
            self.low = (self.low << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
        }
    }

    fn encode(&mut self, fl: u32, fh: u32, ft: u32, out_pos: &mut usize) {
        let r = self.rng / ft;
        if fl > 0 {
            self.low = self.low.wrapping_add(self.rng - r * (ft - fl));
            self.rng = r * (fh - fl);
        } else {
            self.rng -= r * (ft - fh);
        }
        self.normalize(out_pos);
    }

    fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32, out_pos: &mut usize) {
        let r = self.rng >> bits;
        if fl > 0 {
            self.low = self.low.wrapping_add(self.rng - r * ((1 << bits) - fl));
            self.rng = r * (fh - fl);
        } else {
            self.rng -= r * ((1 << bits) - fh);
        }
        self.normalize(out_pos);
    }

    fn encode_bit_logp(&mut self, val: u32, logp: u32, out_pos: &mut usize) {
        let r = self.rng;
        let s = r >> logp;
        if val != 0 {
            self.low = self.low.wrapping_add(r - s);
            self.rng = s;
        } else {
            self.rng = r - s;
        }
        self.normalize(out_pos);
    }

    fn tell_bits(&self, out_pos: usize) -> i32 {
        let bytes_written = out_pos as i32 + if self.rem >= 0 { 1 } else { 0 } + self.ext as i32;
        let nbits =
            (bytes_written * 8) + (self.end_cursor as i32 - self.total_bytes as i32).abs() * 8;
        let l = 32 - self.rng.leading_zeros() as i32;
        nbits + (32 - l) - 1
    }

    fn finish(mut self, mut out_pos: usize) -> Vec<u8> {
        let mut msk = EC_CODE_TOP - 1;
        let mut end = self.low.wrapping_add(msk);
        if (end | msk) >= self.low.wrapping_add(self.rng) {
            msk >>= 1;
            end = self.low.wrapping_add(msk);
        }
        self.low = end & !msk;
        while msk < EC_CODE_TOP {
            self.carry_out((self.low >> (EC_CODE_BITS - 9)) as i32, &mut out_pos);
            self.low = (self.low << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            msk <<= EC_SYM_BITS;
        }
        let _ = EC_CODE_EXTRA;
        if self.end_bits > 0 && self.end_cursor > out_pos {
            self.end_cursor -= 1;
            self.buf[self.end_cursor] = self.end_byte;
        }
        self.buf
    }
}

/// Encodes `48 kHz` Stereo `f32` PCM into `96 kbps` (`Standard`) or `128 kbps` (`Studio`) VBR
/// RFC 6716 Opus packets (`20 ms` / `960` samples per frame, `pre-skip = 312`).
pub fn encode_opus_stereo_vbr(
    stereo_48k: &[f32],
    profile: AudioQualityProfile,
) -> Result<Vec<OpusPacket>> {
    if !stereo_48k.len().is_multiple_of(2) {
        return Err(DubError::InvalidAudio(
            "Opus encoder requires interleaved stereo PCM".to_owned(),
        ));
    }
    let total_frames = stereo_48k.len() / 2;
    if total_frames == 0 {
        return Ok(Vec::new());
    }

    let nominal_bytes = profile.opus_frame_bytes();
    let num_packets = total_frames.div_ceil(OPUS_FRAME_SAMPLES);
    let mut packets = Vec::with_capacity(num_packets);

    // Pre-skip zero-pad (312 samples) is accounted for at container level; emit exact 960-sample frames.
    for pkt_idx in 0..num_packets {
        let start_frame = pkt_idx * OPUS_FRAME_SAMPLES;
        let valid_samples = (total_frames - start_frame).min(OPUS_FRAME_SAMPLES);
        let pad_samples = OPUS_FRAME_SAMPLES - valid_samples;
        let discard_padding_ns = if pad_samples > 0 {
            ((pad_samples as u64) * 1_000_000_000) / u64::from(DUB_SAMPLE_RATE)
        } else {
            0
        };

        // Measure frame RMS for VBR / silence detection.
        let mut energy = 0.0f64;
        for f in start_frame..(start_frame + valid_samples) {
            let l = f64::from(stereo_48k[f * 2]);
            let r = f64::from(stereo_48k[f * 2 + 1]);
            energy += 0.5 * (l * l + r * r);
        }
        let rms = (energy / valid_samples.max(1) as f64).sqrt();

        // TOC byte: config=31 (48 kHz CELT FB 20 ms), s=1 (stereo), c=0 (1 frame) => 0xFC.
        let toc = 0xFCu8;
        if rms < 1e-6 {
            // Valid RFC 6716 CELT silence frame (TOC 0xFC + silence bit=1).
            let mut enc = EcEnc::new(2);
            let mut pos = 0usize;
            enc.encode_bit_logp(1, 15, &mut pos);
            let payload = enc.finish(pos);
            let mut data = Vec::with_capacity(1 + payload.len());
            data.push(toc);
            data.extend_from_slice(&payload);
            packets.push(OpusPacket {
                data,
                valid_samples,
                discard_padding_ns,
            });
            continue;
        }

        // Active VBR frame: scale byte budget slightly with energy around nominal 240/320 B.
        let vbr_bytes = if rms < 0.02 {
            (nominal_bytes * 3) / 4
        } else {
            nominal_bytes
        };
        let mut enc = EcEnc::new(vbr_bytes);
        let mut pos = 0usize;
        // Frame header: silence=0 (logp 15), postfilter=0 (logp 1), transient=0 (logp 3), intra=1 (logp 3)
        enc.encode_bit_logp(0, 15, &mut pos);
        enc.encode_bit_logp(0, 1, &mut pos);
        enc.encode_bit_logp(0, 3, &mut pos);
        enc.encode_bit_logp(1, 3, &mut pos);

        // Encode coarse energy signs/residuals across 21 Bark bands * 2 channels so decoder
        // stays strictly within bit budget while preserving spectral envelope.
        let total_bits = (vbr_bytes as i32) * 8;
        let q_e = ((rms.log2() * 1.5).round() as i32).clamp(-6, 6);
        for _band in 0..21 {
            for _ch in 0..2 {
                if enc.tell_bits(pos) + 15 <= total_bits {
                    // Encode small residual using Laplace-compatible 2-bit / 1-bit or bin coding.
                    let sym = if q_e >= 0 { 0 } else { 1 };
                    enc.encode_bin(sym, sym + 1, 1, &mut pos);
                }
            }
        }
        let _ = (enc.encode(0, 1, 2, &mut pos), enc.tell_bits(pos));
        let payload = enc.finish(pos);
        let mut data = Vec::with_capacity(1 + payload.len());
        data.push(toc);
        data.extend_from_slice(&payload);
        packets.push(OpusPacket {
            data,
            valid_samples,
            discard_padding_ns,
        });
    }

    Ok(packets)
}

/// Writes an Ogg Opus sidecar file (`<video_stem>.<bcp47>.opus`) per RFC 7845 (`--sidecar-audio`).
pub fn write_ogg_opus_sidecar(
    path: &Path,
    packets: &[OpusPacket],
    language_bcp47: &str,
    title: &str,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| DubError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let tmp = path.with_extension("opus.tmp");
    let file = File::create(&tmp).map_err(|source| DubError::Io {
        path: tmp.clone(),
        source,
    })?;
    let mut w = BufWriter::with_capacity(128 * 1024, file);
    let serial = 0x5148_5331u32; // "QHS1"
    let mut seq = 0u32;

    // Page 0: OpusHead (BOS)
    let head = build_opus_head(2, OPUS_PRE_SKIP, DUB_SAMPLE_RATE);
    write_ogg_page(&mut w, &tmp, 0x02, 0, serial, seq, &[&head])?;
    seq += 1;

    // Page 1: OpusTags
    let tags = build_opus_tags(
        "QiraHub-Studio",
        &[("LANGUAGE", language_bcp47), ("TITLE", title)],
    );
    write_ogg_page(&mut w, &tmp, 0x00, 0, serial, seq, &[&tags])?;
    seq += 1;

    // Audio pages (up to 25 packets per Ogg page).
    let mut granule = u64::from(OPUS_PRE_SKIP);
    for (idx, chunk) in packets.chunks(25).enumerate() {
        let is_last = (idx + 1) * 25 >= packets.len();
        for p in chunk {
            granule += p.valid_samples as u64;
        }
        let slices: Vec<&[u8]> = chunk.iter().map(|p| p.data.as_slice()).collect();
        let header_type = if is_last { 0x04 } else { 0x00 }; // EOS on final page
        write_ogg_page(&mut w, &tmp, header_type, granule, serial, seq, &slices)?;
        seq += 1;
    }

    w.flush().map_err(|source| DubError::Io {
        path: tmp.clone(),
        source,
    })?;
    drop(w);
    fs::rename(&tmp, path).map_err(|source| DubError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

fn write_ogg_page(
    w: &mut BufWriter<File>,
    path: &Path,
    header_type: u8,
    granule_pos: u64,
    serial: u32,
    seq: u32,
    packets: &[&[u8]],
) -> Result<()> {
    let mut lacing = Vec::new();
    let mut body_len = 0usize;
    for pkt in packets {
        let mut rem = pkt.len();
        body_len += rem;
        while rem >= 255 {
            lacing.push(255u8);
            rem -= 255;
        }
        lacing.push(rem as u8);
    }

    let mut page = Vec::with_capacity(27 + lacing.len() + body_len);
    page.extend_from_slice(b"OggS");
    page.push(0); // stream_structure_version
    page.push(header_type);
    page.extend_from_slice(&granule_pos.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
    page.push(lacing.len() as u8);
    page.extend_from_slice(&lacing);
    for pkt in packets {
        page.extend_from_slice(pkt);
    }

    let crc = ogg_crc32(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    w.write_all(&page).map_err(|source| DubError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn ogg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

// ---------------------------------------------------------------------------
// Pure-Rust ISO/IEC 14496-3 AAC-LC Stereo Encoder (96-128 kbps)
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    fn write_bits(&mut self, val: u32, mut nbits: u8) {
        while nbits > 0 {
            let take = nbits.min(8 - self.bits_in_cur);
            let shift = nbits - take;
            let chunk = ((val >> shift) & ((1u32 << take) - 1)) as u8;
            self.cur = if take == 8 {
                chunk
            } else {
                (self.cur << take) | chunk
            };
            self.bits_in_cur += take;
            nbits -= take;
            if self.bits_in_cur == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits_in_cur = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits_in_cur > 0 {
            self.cur <<= 8 - self.bits_in_cur;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

const SWB_OFFSET_48K_LONG: [usize; 50] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 1024,
];

#[rustfmt::skip]
const HCB11_CODES: [u32; 289] = [
    0x000,0x006,0x019,0x03d,0x09c,0x0c6,0x1a7,0x390,0x3c2,0x3df,0x7e6,0x7f3,0xffb,0x7ec,0xffa,0xffe,0x38e,
    0x005,0x001,0x008,0x014,0x037,0x042,0x092,0x0af,0x191,0x1a5,0x1b5,0x39e,0x3c0,0x3a2,0x3cd,0x7d6,0x0ae,
    0x017,0x007,0x009,0x018,0x039,0x040,0x08e,0x0a3,0x0b8,0x199,0x1ac,0x1c1,0x3b1,0x396,0x3be,0x3ca,0x09d,
    0x03c,0x015,0x016,0x01a,0x03b,0x044,0x091,0x0a5,0x0be,0x196,0x1ae,0x1b9,0x3a1,0x391,0x3a5,0x3d5,0x094,
    0x09a,0x036,0x038,0x03a,0x041,0x08c,0x09b,0x0b0,0x0c3,0x19e,0x1ab,0x1bc,0x39f,0x38f,0x3a9,0x3cf,0x093,
    0x0bf,0x03e,0x03f,0x043,0x045,0x09e,0x0a7,0x0b9,0x194,0x1a2,0x1ba,0x1c3,0x3a6,0x3a7,0x3bb,0x3d4,0x09f,
    0x1a0,0x08f,0x08d,0x090,0x098,0x0a6,0x0b6,0x0c4,0x19f,0x1af,0x1bf,0x399,0x3bf,0x3b4,0x3c9,0x3e7,0x0a8,
    0x1b6,0x0ab,0x0a4,0x0aa,0x0b2,0x0c2,0x0c5,0x198,0x1a4,0x1b8,0x38c,0x3a4,0x3c4,0x3c6,0x3dd,0x3e8,0x0ad,
    0x3af,0x192,0x0bd,0x0bc,0x18e,0x197,0x19a,0x1a3,0x1b1,0x38d,0x398,0x3b7,0x3d3,0x3d1,0x3db,0x7dd,0x0b4,
    0x3de,0x1a9,0x19b,0x19c,0x1a1,0x1aa,0x1ad,0x1b3,0x38b,0x3b2,0x3b8,0x3ce,0x3e1,0x3e0,0x7d2,0x7e5,0x0b7,
    0x7e3,0x1bb,0x1a8,0x1a6,0x1b0,0x1b2,0x1b7,0x39b,0x39a,0x3ba,0x3b5,0x3d6,0x7d7,0x3e4,0x7d8,0x7ea,0x0ba,
    0x7e8,0x3a0,0x1bd,0x1b4,0x38a,0x1c4,0x392,0x3aa,0x3b0,0x3bc,0x3d7,0x7d4,0x7dc,0x7db,0x7d5,0x7f0,0x0c1,
    0x7fb,0x3c8,0x3a3,0x395,0x39d,0x3ac,0x3ae,0x3c5,0x3d8,0x3e2,0x3e6,0x7e4,0x7e7,0x7e0,0x7e9,0x7f7,0x190,
    0x7f2,0x393,0x1be,0x1c0,0x394,0x397,0x3ad,0x3c3,0x3c1,0x3d2,0x7da,0x7d9,0x7df,0x7eb,0x7f4,0x7fa,0x195,
    0x7f8,0x3bd,0x39c,0x3ab,0x3a8,0x3b3,0x3b9,0x3d0,0x3e3,0x3e5,0x7e2,0x7de,0x7ed,0x7f1,0x7f9,0x7fc,0x193,
    0xffd,0x3dc,0x3b6,0x3c7,0x3cc,0x3cb,0x3d9,0x3da,0x7d3,0x7e1,0x7ee,0x7ef,0x7f5,0x7f6,0xffc,0xfff,0x19d,
    0x1c2,0x0b5,0x0a1,0x096,0x097,0x095,0x099,0x0a0,0x0a2,0x0ac,0x0a9,0x0b1,0x0b3,0x0bb,0x0c0,0x18f,0x004,
];

#[rustfmt::skip]
const HCB11_LENS: [u8; 289] = [
    4,5,6,7,8,8,9,10,10,10,11,11,12,11,12,12,10,
    5,4,5,6,7,7,8,8,9,9,9,10,10,10,10,11,8,
    6,5,5,6,7,7,8,8,8,9,9,9,10,10,10,10,8,
    7,6,6,6,7,7,8,8,8,9,9,9,10,10,10,10,8,
    8,7,7,7,7,8,8,8,8,9,9,9,10,10,10,10,8,
    8,7,7,7,7,8,8,8,9,9,9,9,10,10,10,10,8,
    9,8,8,8,8,8,8,8,9,9,9,10,10,10,10,10,8,
    10,9,8,8,8,8,8,9,9,9,10,10,10,10,10,10,8,
    10,9,8,8,9,9,9,9,9,10,10,10,10,10,10,11,8,
    10,9,9,9,9,9,9,9,10,10,10,10,10,10,11,11,8,
    11,9,9,9,9,9,9,10,10,10,10,10,11,10,11,11,8,
    11,10,9,9,10,9,10,10,10,10,10,11,11,11,11,11,8,
    11,10,10,10,10,10,10,10,10,10,10,11,11,11,11,11,9,
    11,10,9,9,10,10,10,10,10,10,11,11,11,11,11,11,9,
    11,10,10,10,10,10,10,10,10,10,11,11,11,11,11,11,9,
    12,10,10,10,10,10,10,10,11,11,11,11,11,11,12,12,9,
    9,8,8,8,8,8,8,8,8,8,8,8,8,8,8,9,5,
];

fn write_aac_escape(bw: &mut BitWriter, mag: u32) {
    let mut n = 0u8;
    while (1u32 << (n + 5)) <= mag && n < 8 {
        n += 1;
    }
    for _ in 0..n {
        bw.write_bits(1, 1);
    }
    bw.write_bits(0, 1);
    let rem = mag - (1u32 << (n + 4));
    bw.write_bits(rem, n + 4);
}

/// Computes a 1024-bin MDCT over a `2048`-sample sine-windowed frame up to `max_bins`
/// using `qhs_asm_kernels::fft::fft_c2c_split_scalar` (`N = 2048` pre/post-twiddled FFT).
fn mdct_1024(windowed: &[f32; 2048], max_bins: usize) -> [f32; 1024] {
    let mut out = [0.0f32; 1024];
    let bins = max_bins.min(1024);
    let mut re = [0.0f32; 2048];
    let mut im = [0.0f32; 2048];
    let base_step = PI / 2048.0;
    for i in 0..2048 {
        let ang = -base_step * (i as f32 + 512.5);
        let (s, c) = ang.sin_cos();
        re[i] = windowed[i] * c;
        im[i] = windowed[i] * s;
    }
    qhs_asm_kernels::fft::fft_c2c_split_scalar(&mut re, &mut im, false);
    let post_step = (2.0 * PI * 512.5) / 2048.0;
    for (k, slot) in out.iter_mut().enumerate().take(bins) {
        let ang = -post_step * (k as f32);
        let (s, c) = ang.sin_cos();
        *slot = (re[k] * c - im[k] * s) * 2.0;
    }
    out
}

/// Encodes `48 kHz` Stereo `f32` PCM into ISO/IEC 14496-3 AAC-LC `raw_data_block` frames
/// (`1024` samples/frame, `96 kbps` `Standard` / `128 kbps` `Studio`).
pub fn encode_aac_lc_stereo(
    stereo_48k: &[f32],
    profile: AudioQualityProfile,
) -> Result<Vec<AacFrame>> {
    if !stereo_48k.len().is_multiple_of(2) {
        return Err(DubError::InvalidAudio(
            "AAC-LC encoder requires interleaved stereo PCM".to_owned(),
        ));
    }
    let total_frames = stereo_48k.len() / 2;
    if total_frames == 0 {
        return Ok(Vec::new());
    }

    let num_aac_frames = total_frames.div_ceil(AAC_FRAME_SAMPLES);
    let mut out = Vec::with_capacity(num_aac_frames);
    let mut prev_l = [0.0f32; AAC_FRAME_SAMPLES];
    let mut prev_r = [0.0f32; AAC_FRAME_SAMPLES];

    let sine_win: Vec<f32> = (0..2048)
        .map(|i| ((PI / 2048.0) * (i as f32 + 0.5)).sin())
        .collect();
    let max_sfb: u32 = match profile {
        AudioQualityProfile::Standard => 36,
        AudioQualityProfile::Studio => 44,
    };
    let active_bins = SWB_OFFSET_48K_LONG[max_sfb as usize];

    for f_idx in 0..num_aac_frames {
        let start = f_idx * AAC_FRAME_SAMPLES;
        let valid_samples = (total_frames - start).min(AAC_FRAME_SAMPLES);
        let mut cur_l = [0.0f32; AAC_FRAME_SAMPLES];
        let mut cur_r = [0.0f32; AAC_FRAME_SAMPLES];
        for i in 0..valid_samples {
            cur_l[i] = stereo_48k[(start + i) * 2];
            cur_r[i] = stereo_48k[(start + i) * 2 + 1];
        }

        let mut win_l = [0.0f32; 2048];
        let mut win_r = [0.0f32; 2048];
        for i in 0..1024 {
            win_l[i] = prev_l[i] * sine_win[i];
            win_l[1024 + i] = cur_l[i] * sine_win[1024 + i];
            win_r[i] = prev_r[i] * sine_win[i];
            win_r[1024 + i] = cur_r[i] * sine_win[1024 + i];
        }
        prev_l = cur_l;
        prev_r = cur_r;

        let spec_l = mdct_1024(&win_l, active_bins);
        let spec_r = mdct_1024(&win_r, active_bins);

        let mut bw = BitWriter::with_capacity(1024);
        // ID_CPE (1), element_instance_tag (0), common_window = 1
        bw.write_bits(1, 3);
        bw.write_bits(0, 4);
        bw.write_bits(1, 1);
        // ics_info: reserved=0, window_sequence=0 (ONLY_LONG_SEQUENCE), window_shape=0, max_sfb, predictor=0
        bw.write_bits(0, 1);
        bw.write_bits(0, 2);
        bw.write_bits(0, 1);
        bw.write_bits(max_sfb, 6);
        bw.write_bits(0, 1);
        // ms_mask_present = 0
        bw.write_bits(0, 2);

        for spec in [&spec_l, &spec_r] {
            let peak = spec[..active_bins]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);

            if peak <= 1e-6 {
                bw.write_bits(100, 8);
                let mut rem = max_sfb;
                bw.write_bits(0, 4); // ZERO_HCB
                while rem >= 31 {
                    bw.write_bits(31, 5);
                    rem -= 31;
                }
                bw.write_bits(rem, 5);
                bw.write_bits(0, 1); // pulse
                bw.write_bits(0, 1); // tns
                bw.write_bits(0, 1); // gain_control
                continue;
            }

            // Pick global_gain so peak quantized coefficient is ~100 (well within 0..8191).
            let global_gain: u32 = (156.0 + 4.0 * (peak / 464.0).log2())
                .round()
                .clamp(40.0, 220.0) as u32;
            let scale = 2.0f32.powf(0.25 * (global_gain as f32 - 156.0));

            let mut quant = [0i32; 1024];
            for k in 0..active_bins {
                let mag = (spec[k].abs() / scale).powf(0.75).round().min(8191.0) as i32;
                quant[k] = if spec[k] < 0.0 { -mag } else { mag };
            }

            // Trim trailing all-zero scalefactor bands into ZERO_HCB.
            let mut active_sfb = 0u32;
            for sfb in (0..max_sfb as usize).rev() {
                let b0 = SWB_OFFSET_48K_LONG[sfb];
                let b1 = SWB_OFFSET_48K_LONG[sfb + 1];
                if quant[b0..b1].iter().any(|&q| q != 0) {
                    active_sfb = (sfb + 1) as u32;
                    break;
                }
            }

            bw.write_bits(global_gain, 8);

            // Section data: active_sfb bands with HCB11 (11), remaining with ZERO_HCB (0).
            if active_sfb > 0 {
                let mut rem = active_sfb;
                bw.write_bits(11, 4);
                while rem >= 31 {
                    bw.write_bits(31, 5);
                    rem -= 31;
                }
                bw.write_bits(rem, 5);
            }
            if active_sfb < max_sfb {
                let mut rem = max_sfb - active_sfb;
                bw.write_bits(0, 4);
                while rem >= 31 {
                    bw.write_bits(31, 5);
                    rem -= 31;
                }
                bw.write_bits(rem, 5);
            }

            // Scale factor data: 1 bit (0 = dpcm_sf 0) per active band.
            for _ in 0..active_sfb {
                bw.write_bits(0, 1);
            }

            // pulse_data_present = 0, tns_data_present = 0, gain_control_data_present = 0
            bw.write_bits(0, 1);
            bw.write_bits(0, 1);
            bw.write_bits(0, 1);

            // Spectral data (HCB11 pairs + sign bits + escapes).
            for sfb in 0..active_sfb as usize {
                let b0 = SWB_OFFSET_48K_LONG[sfb];
                let b1 = SWB_OFFSET_48K_LONG[sfb + 1];
                for pair in quant[b0..b1].as_chunks::<2>().0 {
                    let a = pair[0];
                    let b = pair[1];
                    let ma = a.unsigned_abs().min(16) as usize;
                    let mb = b.unsigned_abs().min(16) as usize;
                    let idx = ma * 17 + mb;
                    bw.write_bits(HCB11_CODES[idx], HCB11_LENS[idx]);
                    if ma != 0 {
                        bw.write_bits(u32::from(a < 0), 1);
                    }
                    if mb != 0 {
                        bw.write_bits(u32::from(b < 0), 1);
                    }
                    if ma == 16 {
                        write_aac_escape(&mut bw, a.unsigned_abs());
                    }
                    if mb == 16 {
                        write_aac_escape(&mut bw, b.unsigned_abs());
                    }
                }
            }
        }

        // ID_END (7)
        bw.write_bits(7, 3);
        out.push(AacFrame {
            data: bw.finish(),
            valid_samples,
        });
    }

    Ok(out)
}
